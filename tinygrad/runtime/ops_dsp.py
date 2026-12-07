from __future__ import annotations
import ctypes, os, itertools, mmap, math, tempfile, pathlib, array, threading, contextlib, sys, subprocess, struct, re
assert sys.platform != 'win32'
from tinygrad.device import BufferSpec, Compiled, Allocator, Compiler, Program, TinyELF, CompileError
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops, UOp, GroupOp, AxisType
from tinygrad.helpers import getenv, round_up, mv_address, to_mv, cpu_objdump, system, DEBUG, suppress_finalizing, Target, unwrap, prod, ContextVar
from tinygrad.renderer.cstyle import ClangRenderer, wmma_args, _wmma_name
from tinygrad.codegen.opt import tc
from tinygrad.runtime.autogen import libc, qcom_dsp
if getenv("IOCTL"): import extra.dsp.run # noqa: F401 # pylint: disable=unused-import

from tinygrad.uop.ops import PatternMatcher, UPat, graph_rewrite

HVX_PREFETCH = getenv("HVX_PREFETCH", 2048)
HVX_PREFETCH_HALF = getenv("HVX_PREFETCH_HALF", 128)
# a load whose address moves by more than 256 bytes per iteration of its innermost loop (a reduction down the rows of a
# row-major matrix) prefetches HVX_PREFETCH_STRIDES iterations ahead instead of HVX_PREFETCH bytes (one iteration, for
# a 2 KB row): the MCC LayerNorm statistics read 1 MB at ~1.2 GB/s
HVX_PREFETCH_STRIDES = getenv("HVX_PREFETCH_STRIDES", 4)
# HVX ISA the DSP code is compiled for. v65 (the default) has no HVX float at all. From v68 on, float32 vector math is
# qfloat (qf32): v68/v69 HVX has no IEEE fp32 (the Snapdragon 8+ Gen 1 test phone is v69), and LLVM lowers plain float
# vector arithmetic to qf32 on its own. Note vector int<->float conversion only exists from v73 (vconv_sf_w/w_sf).
HVX_ARCH = getenv("HVX_ARCH", "v65")
HVX_QFLOAT = int(getenv("HVX_QFLOAT", int(int(HVX_ARCH.lstrip("v")) >= 68)))  # HVX_QFLOAT=0 forces IEEE-style float code on any arch
# HMX_RQ_FAST=1: the int8 requant keeps only the fast fixed-point path and drops the exact redo of flagged tiles (|acc| > 2^24,
# where the fast path is not ORT-exact). Approximate, like the hand/QNN requant; faster on layers whose accumulators are large.
HMX_RQ_FAST = int(getenv("HMX_RQ_FAST", 0))
DSP_THREADS = getenv("DSP_THREADS", 0)
# DSP_V65_HW=1 targets real v65 hardware (the SDM845 cDSP): HVX there is integer-only, so no float vectors, upcasts of at
# most one 128-byte register, and half emulated in float32 (see supported_dtypes). Opt-in: the default v65 render keeps the
# v68-style float vector forms the render tests check
DSP_V65_HW = ContextVar("DSP_V65_HW", 0)
def _v65_hw() -> bool: return not HVX_QFLOAT and bool(DSP_V65_HW.value)

# ***** qfloat lowering (v68+) *****
# V69 HVX float is qf32. The rules the renderer relies on, from hexagon-clang 19's output and checked on the phone (hexagon-sim
# models some of qf32, not all of it):
# - IEEE sf wherever a use needs it, converted by LLVM: a compare (vcmp.gt on sf), max / min, a bitcast (integer tricks on the
#   bits) and a store all take `Vd.sf = Vu.qf32` of a computed value first -- vector compares / selects / bit tricks are sound.
# - add / sub stay qf32 and are accurate, except that a subtract of nearly equal sf operands is not exact where the IEEE one is
#   (Sterbenz): the error is up to an ulp of the larger operand. So no magic-number int <-> float tricks on vectors (bits(1.5 *
#   2^23 + e) - 1.5 * 2^23 gave e = -4 -> -3), and a difference of near-equal values (log2's m - 1) comes from the integer bits.
# - a multiply of two computed values, or of a widened half, is renormalized through IEEE sf first (__hvx_mulsf, below).
# - a rounding trick, (x + 1.5 * 2^23) - 1.5 * 2^23, needs an asm barrier forcing the sum to sf.
# - vector int <-> float conversion, __builtin_convertvector, is exact vector code (integer ops around vcl0, 40 / 26
#   instructions); trunc / floor are 32 libcalls, hence __hvx_trunc. A computed float converted to int sees its sf rounding.
# - scalar float code is IEEE; a scalar half -> float cast is a libcall (__extendhfsf2), hence __tg_h2f.
# LLVM's qfloat lowering is fast and accurate for adds/subs and for multiplies with an IEEE sf operand (a load or a
# constant): measured bit-identical to converting after every op. The case it gets badly wrong is a multiply of two
# *computed* values: it keeps both in qf32 and emits qf32 x qf32 without renormalizing (21% worst-case relative error
# on ((a-b)*(c-d))*((a+b)*(c+d)) on hardware, vs 4.2% renormalized). For exactly those multiplies, each operand is
# forced to IEEE sf with an empty asm barrier (the NMS kernel's recipe) before the multiply.
def _computed(u:UOp) -> bool:
  # a value LLVM may be holding as qf32 (an ALU result), as opposed to IEEE sf straight from memory or a constant
  while u.op in (Ops.STACK, Ops.CAST, Ops.BITCAST) and len(u.src) >= 1 and all(s is u.src[0] for s in u.src): u = u.src[0]
  return u.op in GroupOp.ALU

def _hvx_chunkable(n:int) -> bool: return n % 32 == 0 or 16 <= n <= 128
def _hvx_chunked(n:int, call, args:list[str]) -> str:
  """call(*chunks) applied per 32-lane HVX register of n-lane vectors args -> an n-lane expression, all in registers. n not a
  multiple of 32 (an odd-width upcast like 100 lanes, see heuristic HVX_UPCAST_ODD) is widened to 64 or 128 lanes by repeating
  valid lanes, and the result shuffled back down to n."""
  m = n if n % 32 == 0 else 32 if n <= 32 else 64 if n <= 64 else 128
  def chunk(a:str, i:int) -> str:
    if m == n == 32: return a
    return f"__builtin_shufflevector({a}, {a}, {','.join(str(j if j < n else j % n) for j in range(32*i, 32*i+32))})"
  parts = [call(*[chunk(a, i) for a in args]) for i in range(m // 32)]
  while len(parts) > 1:  # concatenate registers pairwise back up to m lanes
    w = 32 * (m // 32 // len(parts))
    parts = [f"__builtin_shufflevector({parts[j]}, {parts[j+1]}, {','.join(map(str, range(2*w)))})" for j in range(0, len(parts), 2)]
  # narrowed back to n lanes through a temporary: naming parts[0] twice in the shuffle would evaluate it twice
  return parts[0] if m == n else f"({{ __auto_type _w = {parts[0]}; __builtin_shufflevector(_w, _w, {','.join(map(str, range(n)))}); }})"

def _hf_widened(u:UOp) -> bool:
  # half widened to float: LLVM converts hf to qf32 and keeps it there, so a multiply by even a constant is qf32 x sf, never
  # renormalized (MatMul -> Mul by a scalar -> head transpose, the scale fused into the fp16 product's cast back: cos 0.007 on
  # the V69 phone, exact in hexagon-sim)
  while u.op is Ops.STACK and len(u.src) >= 1 and all(s is u.src[0] for s in u.src): u = u.src[0]
  return u.op is Ops.CAST and u.dtype == dtypes.float32 and u.src[0].dtype == dtypes.half

def _qf_vec(x:UOp) -> bool:
  return HVX_QFLOAT and x.op is Ops.MUL and x.dtype == dtypes.float32 and x._shape is not None and \
    (n:=x.max_numel()) >= 16 and _hvx_chunkable(n) and (all(_computed(s) for s in x.src) or any(_hf_widened(s) for s in x.src))

# HVX_QF_BAR_VOR=1: the barrier that forces a computed value to IEEE sf is an integer identity on its bits (vor x, x) instead of an
# empty asm statement. Hexagon's scheduler and packetizer treat inline asm as a boundary, so with asm every multiply and exp2
# step fenced the code: the 4 independent chains of a 128-lane exp ran one after another, one instruction per packet (Qwen3's
# SwiGLU, 461 -> 345 packets per loop). The bitcast needs the IEEE bits just as the asm operand did; the vor is one ALU slot
HVX_QF_BAR_VOR = getenv("HVX_QF_BAR_VOR", 1)
def _qf_bar(x:str) -> str: return f"{x} = __hvx_bar({x});" if HVX_QF_BAR_VOR else f'__asm__("" : "+v"({x}));'
def _qf_mulsf() -> list[str]:
  bar = (["typedef int __hvx_i __attribute__((ext_vector_type(32)));",
          "static inline __hvx_f __hvx_bar(__hvx_f a) {"
          " __hvx_i b = __builtin_bit_cast(__hvx_i, a); return __builtin_bit_cast(__hvx_f, (__hvx_i)__builtin_HEXAGON_V6_vor_128B(b, b)); }"]
         if HVX_QF_BAR_VOR else [])
  return [*bar, f"static inline __hvx_f __hvx_mulsf(__hvx_f a, __hvx_f b) {{ {_qf_bar('a')} {_qf_bar('b')} return a*b; }}"]

def _qf_helpers(uops:list[UOp], vec_type) -> list[str]:
  widths = sorted({x.max_numel() for x in uops if _qf_vec(x)})
  if not widths: return []
  # everything stays in registers: wider vectors are split into / rebuilt from whole HVX registers with shufflevector
  # (going through `((__hvx_v*)&a)[i]` instead forces a stack round trip per register -- measured 10x slower)
  out = ["typedef float __hvx_f __attribute__((ext_vector_type(32)));", *_qf_mulsf()]
  for n in widths:
    t = vec_type(n)
    out.append(f"static inline {t} __hvx_mul_f{n}({t} a, {t} b) {{ return ({t}){_hvx_chunked(n, lambda a, b: f'__hvx_mulsf({a}, {b})', ['a', 'b'])}; }}")
  return out

# ***** qfloat exp2 / reciprocal (v68+) *****
# tinygrad's own EXP2 decomposition rounds with a float->int conversion and builds 2^q with int->float, and vector int<->float
# conversions only exist from v73 (vconv_sf_w / w_sf), so on v68/v69 every transcendental kernel falls back to scalar code.
# These helpers need no conversion: exp2 rounds with the 1.5*2^23 magic add (n = bits - 0x4B400000, an int subtract on the
# reinterpreted bits; the qf32->sf rounding may be one off, so f = x - (r - magic) stays exact and the polynomial covers
# [-1, 1]), a degree-6 polynomial for 2^f and adds n to the exponent field; the reciprocal is the 0x7EF311C7 bit estimate +
# 3 Newton steps. Every computed x computed multiply goes through IEEE sf first (the "+v" barrier, as _qf_helpers).
# Domain: exp2 input clamped to [-126, 126] (so -inf -> 2^-126, not 0), reciprocal for normal x != 0.
QF_MATH = HVX_QFLOAT and bool(getenv("HVX_QF_MATH", 1))
_QF_EXP2_C = [1.53592089e-4, 1.33926270e-3, 9.61838476e-3, 5.55034727e-2, 2.40226448e-1, 6.93147182e-1, 1.0]

def _hf_exp2_helpers(uops:list[UOp], vtype) -> list[str]:
  widths = sorted({u.max_numel() for u in uops if _hf_exp2_src(u) is not None})
  if not widths: return []
  out = [_HF_EXP2_QF16 if HVX_HF_EXP2 == 1 else _HF_EXP2]
  for n in widths:
    t, k = vtype(dtypes.half, n), n // 64
    lanes = [",".join(str(i) for i in range(64*j, 64*j+64)) for j in range(k)]
    parts = [f"__tg_exp2_h({'x' if k == 1 else f'__builtin_shufflevector(x, x, {lanes[j]})'})" for j in range(k)]
    while len(parts) > 1:
      w = 64 * (k // len(parts))
      parts = [f"__builtin_shufflevector({parts[j]}, {parts[j+1]}, {','.join(str(i) for i in range(2*w))})" for j in range(0, len(parts), 2)]
    out.append(f"static inline {t} __tg_exp2_h{n}({t} x) {{ return ({t}){parts[0]}; }}")
  return out

def _gathered(bidx:UOp) -> bool:
  # an address computed from a loaded value (a gather): a prefetch a fixed distance past it fetches an unrelated line (MSDA's
  # tap rows, 128 bytes each, scattered over the value maps: twice the DDR traffic)
  return any(u.op is Ops.LOAD for s in bidx.src[1:] for u in s.backward_slice)

# log2 as a helper (tinygrad's xlog2 rebuilds 2^-e by float -> int -> float and guards every special case with a compare, so
# every Log ran scalar, ~10 compare barriers per value): x = 2^e m with m in [0.75, 1.5) by integer ops on the bits, log2(m) by
# xlog2's own atanh series in s = (m-1)/(m+1) (|s| <= 0.2, 1 ulp). e to float by the int -> float vector conversion (hexagon-clang
# lowers it to integer ops, vcl0 + shifts: exact), not by the magic-number trick bits(2^23 + 2^22 + e) - (2^23 + 2^22): a qf32
# subtract of two sf operands is not exact even where the IEEE one is (Sterbenz) -- its error is up to an ulp of the larger
# operand, so e = -4 came out -3 (hexagon-sim models it too). For the same reason m - 1 comes from the bits (the mantissa
# difference times 2^-23 or 2^-24): as a qf32 subtract it was 1.7e-4 off relative at x = 1.0004 (now 6e-7 worst). Positive
# subnormals are scaled by 2^64 first. Special cases by the bits, as xlog2: +-0 -> -inf, negative and -nan -> nan, +inf / +nan ->
# themselves. The vector form selects with int masks; its computed x computed products go through IEEE sf (__hvx_mulsf)
HVX_QF_LOG2 = getenv("HVX_QF_LOG2", 1)
_QF_LOG2_V = ("static inline __hvx_f __tg_log2_v(__hvx_f x) {"
  " __hvx_i b = __builtin_bit_cast(__hvx_i, x), d = (b > 0) & (b < 0x00800000);"
  " __hvx_i bs = (d & __builtin_bit_cast(__hvx_i, x * 1.8446744073709552e19f)) | (~d & b), e = (bs - 0x3f400000) >> 23;"
  " __hvx_i d1 = bs - (e << 23) - 0x3f800000; __hvx_f ef = __builtin_convertvector(e + (d & -64), __hvx_f);"
  " __hvx_f m1 = __builtin_convertvector(d1, __hvx_f) * __builtin_bit_cast(__hvx_f, 0x34000000 - ((d1 >> 31) & 0x800000));"
  " __hvx_f s = __hvx_mulsf(m1, __tg_recip_v(m1 + 2.0f)), s2 = __hvx_mulsf(s, s);"
  " __hvx_f t = __hvx_mulsf(0.4374550283f * s2 + 0.5764790177f, s2) + 0.9618012905120f;"
  " __hvx_f r = __hvx_mulsf(t, __hvx_mulsf(s, s2)) + ef + s * 2.8853900432586669922f + s * 3.2734474483568488616e-08f;"
  " __hvx_i ri = __builtin_bit_cast(__hvx_i, r), z = (b & 0x7fffffff) == 0, neg = (b < 0) & ~z, big = b >= 0x7f800000;"
  " ri = (z & (__hvx_i)0xff800000) | (neg & (__hvx_i)0x7fc00000) | (big & b) | (~(z | neg | big) & ri);"
  " return __builtin_bit_cast(__hvx_f, ri); }")
_QF_LOG2_S = ("static inline float __tg_log2_s(float x) {"
  " int b; __builtin_memcpy(&b, &x, 4); if ((b & 0x7fffffff) == 0) return -__builtin_inff(); if (b < 0) return __builtin_nanf(\"\");"
  " if (b >= 0x7f800000) return x; int d = b < 0x00800000; if (d) { x *= 1.8446744073709552e19f; __builtin_memcpy(&b, &x, 4); }"
  " int e = (b - 0x3f400000) >> 23, mb = b - (e << 23); float m; __builtin_memcpy(&m, &mb, 4);"
  " float s = (m - 1.0f) * __tg_recip_s(m + 1.0f), s2 = s * s, t = (0.4374550283f * s2 + 0.5764790177f) * s2 + 0.9618012905120f;"
  " return t * (s * s2) + (float)(e - 64 * d) + s * 2.8853900432586669922f + s * 3.2734474483568488616e-08f; }")

def _qf_math_helpers(uops:list[UOp], vtype) -> list[str]:
  if not QF_MATH: return []
  uses = {(Ops.RECIPROCAL if u.op is Ops.FDIV else u.op, u.max_numel()) for u in uops
          if u.op in (Ops.EXP2, Ops.RECIPROCAL, Ops.FDIV, Ops.SQRT, Ops.LOG2) and u.dtype == dtypes.float32 or _hf_div(u)}
  if not uses: return []
  poly = "".join(f" p = __hvx_mulsf(p, f) + {c}f;" for c in _QF_EXP2_C[1:])
  out = ["typedef float __hvx_f __attribute__((ext_vector_type(32)));",
         "typedef int __hvx_i __attribute__((ext_vector_type(32)));", *_qf_mulsf(),
         "static inline __hvx_f __tg_exp2_v(__hvx_f x) {"
         " x = __builtin_elementwise_min(__builtin_elementwise_max(x, (__hvx_f)(-126.0f)), (__hvx_f)(126.0f));"
         f" __hvx_f r = x + 12582912.0f; {_qf_bar('r')}"
         " __hvx_i n = __builtin_bit_cast(__hvx_i, r) - 0x4B400000; __hvx_f f = x - (r - 12582912.0f);"
         f" __hvx_f p = {_QF_EXP2_C[0]}f * f + {_QF_EXP2_C[1]}f;" + poly.split(";", 1)[1] +
         f" {_qf_bar('p')} return __builtin_bit_cast(__hvx_f, __builtin_bit_cast(__hvx_i, p) + (n << 23)); }}",
         "static inline __hvx_f __tg_recip_v(__hvx_f x) {"
         " __hvx_f y = __builtin_bit_cast(__hvx_f, 0x7EF311C7 - __builtin_bit_cast(__hvx_i, x));"
         " for (int k = 0; k < 3; k++) y = __hvx_mulsf(y, 2.0f - __hvx_mulsf(x, y)); return y; }",
         "static inline float __tg_exp2_s(float x) {"
         " x = x < -126.0f ? -126.0f : (x > 126.0f ? 126.0f : x); float r = x + 12582912.0f; int n; __builtin_memcpy(&n, &r, 4);"
         f" n -= 0x4B400000; float f = x - (r - 12582912.0f), p = {_QF_EXP2_C[0]}f;" +
         "".join(f" p = p * f + {c}f;" for c in _QF_EXP2_C[1:]) +
         " int b; __builtin_memcpy(&b, &p, 4); b += n << 23; __builtin_memcpy(&p, &b, 4); return p; }",
         "static inline float __tg_recip_s(float x) {"
         " int b; __builtin_memcpy(&b, &x, 4); b = 0x7EF311C7 - b; float y; __builtin_memcpy(&y, &b, 4);"
         " for (int k = 0; k < 3; k++) y = y * (2.0f - x * y); return y; }",
         # sqrt(x) = x / sqrt(x): the rsqrt bit estimate + 3 Newton steps (0 -> 0; tinygrad decomposes SQRT into a scalar loop)
         "static inline __hvx_f __tg_sqrt_v(__hvx_f x) {"
         " __hvx_f y = __builtin_bit_cast(__hvx_f, 0x5F3759DF - (__builtin_bit_cast(__hvx_i, x) >> 1)), h = __hvx_mulsf(x, (__hvx_f)(0.5f));"
         " for (int k = 0; k < 3; k++) y = __hvx_mulsf(y, 1.5f - __hvx_mulsf(h, __hvx_mulsf(y, y))); return __hvx_mulsf(x, y); }",
         "static inline float __tg_sqrt_s(float x) {"
         " int b; __builtin_memcpy(&b, &x, 4); b = 0x5F3759DF - (b >> 1); float y; __builtin_memcpy(&y, &b, 4);"
         " for (int k = 0; k < 3; k++) y = y * (1.5f - 0.5f * x * y * y); return x * y; }",
         _QF_LOG2_V, _QF_LOG2_S]
  for name, op in (("exp2", Ops.EXP2), ("recip", Ops.RECIPROCAL), ("sqrt", Ops.SQRT), ("log2", Ops.LOG2)):
    widths = sorted({n for o, n in uses if o is op})
    if not widths: continue
    assoc = []
    for n in widths:
      if n == 1:
        assoc.append(f"float: __tg_{name}_s")
        continue
      t = vtype(dtypes.float32, n)
      if _hvx_chunkable(n):  # whole HVX registers (an odd width padded to 64 / 128 lanes), split / rebuilt in registers
        out.append(f"static inline {t} __tg_{name}_f{n}({t} x) {{ return ({t}){_hvx_chunked(n, lambda c: f'__tg_{name}_v({c})', ['x'])}; }}")
      else:  # other widths: per lane (scalar helper)
        out.append(f"static inline {t} __tg_{name}_f{n}({t} x) {{ {t} y; for (int i = 0; i < {n}; i++) y[i] = __tg_{name}_s(x[i]); return y; }}")
      assoc.append(f"{t}: __tg_{name}_f{n}")
    # the renderer only knows the scalar dtype; the C type picks the width (a function designator, then the call). Variadic:
    # an operand may be a lane constructor, (float128){a, b, ...}, whose commas would split a plain macro argument
    out.append(f"#define __TG_{name.upper()}(...) _Generic((__VA_ARGS__), {', '.join(assoc)})(__VA_ARGS__)")
  return out

# half EXP2 is rewritten to float (_qf_math_half); a 64-lane-multiple vector of that, CAST(half, EXP2(CAST(float, x))), renders as
# an hf helper instead (the hand-written MCC kernel's: 1536.0 magic-number round, degree-4 polynomial in qf16 converted back to
# hf after every op, exponent add; 0 below 2^-14, inf from 2^16): 64 lanes per HVX register instead of 32, and no hf<->sf
# conversions. Relative error ~5e-4 near 0, up to 7e-3 for |x| > 8 (qf16 rounding of n - x), vs ~5e-4 through float
HVX_HF_EXP2 = getenv("HVX_HF_EXP2", 1)
def _splat_const(u:UOp) -> float|None:
  # a constant, possibly cast, possibly splat across a STACK
  if u.op is Ops.STACK and all(s is u.src[0] for s in u.src): u = u.src[0]
  while u.op is Ops.CAST: u = u.src[0]
  return float(u.arg) if u.op is Ops.CONST else None

def _hf_exp2_src(u:UOp) -> tuple[UOp, float|None]|None:
  # CAST(half, EXP2(y)): (x, c) for y = CAST(float, x) * c (exp: times log2(e)) or CAST(float, x) with x half, else (y, None) --
  # a float exponent is rounded to hf first (<= 2^-8 absolute for |y| < 16, so < 0.3% relative; the result is half anyway)
  if not (HVX_HF_EXP2 and QF_MATH) or u.op is not Ops.CAST or u.dtype != dtypes.half or u.max_numel() % 64 != 0: return None
  if (e:=u.src[0]).op is not Ops.EXP2 or e.dtype != dtypes.float32: return None
  a = e.src[0]
  if a.op is Ops.MUL and (i:=next((i for i in (0, 1) if _splat_const(a.src[1-i]) is not None), None)) is not None:
    if a.src[i].op is Ops.CAST and a.src[i].src[0].dtype == dtypes.half: return a.src[i].src[0], _splat_const(a.src[1-i])
  return (a.src[0], None) if a.op is Ops.CAST and a.src[0].dtype == dtypes.half else (a, None)

_HF_EXP2 = r"""typedef __fp16 __hvx_h __attribute__((ext_vector_type(64)));
typedef short __hvx_hs __attribute__((ext_vector_type(64)));
static inline __hvx_h __hvx_hfb(__hvx_h a) { __asm__("" : "+v"(a)); return a; }
static inline __hvx_h __tg_exp2_h(__hvx_h x) {
  const __hvx_h magic = (__hvx_h)(__fp16)1536.0f;
  __hvx_h xc = __builtin_elementwise_min(__builtin_elementwise_max(x, (__hvx_h)(__fp16)-14.0f), (__hvx_h)(__fp16)15.99f);
  __hvx_h r = __hvx_hfb(xc + magic);
  __hvx_hs n = __builtin_bit_cast(__hvx_hs, r) - (__hvx_hs)(short)0x6600;
  __hvx_h g = __hvx_hfb(__hvx_hfb(r - magic) - xc);
  __hvx_h p = __hvx_hfb(__hvx_hfb(g * (__fp16)0.00961813f) + (__fp16)-0.0555041f);
  p = __hvx_hfb(__hvx_hfb(p * g) + (__fp16)0.2402265f);
  p = __hvx_hfb(__hvx_hfb(p * g) + (__fp16)-0.6931472f);
  p = __hvx_hfb(__hvx_hfb(p * g) + (__fp16)1.0f);
  __hvx_hs b = __builtin_bit_cast(__hvx_hs, p) + (n << 10);
  b = x < (__hvx_h)(__fp16)-14.0f ? (__hvx_hs)(short)0 : b;
  b = x >= (__hvx_h)(__fp16)16.0f ? (__hvx_hs)(short)0x7C00 : b;
  return __builtin_bit_cast(__hvx_h, b);
}"""

# the same exp2 with the polynomial kept in qf16 (HVX_HF_EXP2=1; 2: the helper above): each step a qf16 multiply-add on a qf16
# operand, converted to hf once at the end, and the clamp folded into the range masks -- the hand attention softmax's form
# (test/external/dsp/hand/attn/attn_softmax.h). Converted to hf after every op it took twice the instructions: BEVFormer's
# per-head exp over 960 x 960 fp16 scores, 0.29 ms on the V69
_HF_EXP2_QF16 = r"""#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef __fp16 __hvx_h __attribute__((ext_vector_type(64)));
static inline HVX_Vector __tg_hsplat(float f) { union { __fp16 h; short s; } u; u.h = (__fp16)f; return Q6_Vh_vsplat_R(u.s); }
static inline __hvx_h __tg_exp2_h(__hvx_h xh) {
  const HVX_Vector x = __builtin_bit_cast(HVX_Vector, xh), lo = __tg_hsplat(-14.f), hi = __tg_hsplat(15.99f), sixteen = __tg_hsplat(16.f),
                   magic = Q6_Vh_vsplat_R(0x6600), inf = Q6_Vh_vsplat_R(0x7C00), zero = Q6_V_vzero();
  HVX_Vector xc = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(x, lo), hi);
  HVX_Vector r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(xc, magic));
  HVX_Vector n = Q6_Vh_vsub_VhVh(r, magic);
  HVX_Vector g = Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(r, magic), xc);
  HVX_Vector p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(g, __tg_hsplat(0.00961813f)), __tg_hsplat(-0.0555041f));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p, g), __tg_hsplat(0.2402265f));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p, g), __tg_hsplat(-0.6931472f));
  p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(p, g), __tg_hsplat(1.f));
  HVX_Vector e = Q6_Vh_vadd_VhVh(Q6_Vhf_equals_Vqf16(p), Q6_Vh_vasl_VhR(n, 10));
  e = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(lo, x), zero, e);
  e = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(sixteen, x), e, inf);
  return __builtin_bit_cast(__hvx_h, e);
}"""

def _hf_div(u:UOp) -> bool:
  # a vector half division (QF_MATH): a * (1 / b), the reciprocal through the float helper -- clang scalarizes a vector hf
  # division (GELU's x / (1 + 2^t): 190 ms instead of ~4). At render time: as a rewrite, the late decompositions turn it back
  return bool(QF_MATH) and u.op is Ops.FDIV and u.dtype == dtypes.half and u.max_numel() > 1

def _hf_div_render(ctx, x:UOp) -> str|None:
  if not _hf_div(x): return None
  ft, ht = ctx._render_dtype(dtypes.float32, x.max_numel(), AddrSpace.REG), ctx.render_type(x)
  return f"({ctx[x.src[0]]}*__builtin_convertvector(__TG_RECIP(__builtin_convertvector({ctx[x.src[1]]}, {ft})), {ht}))"

def _hf_exp2_render(ctx, x:UOp) -> str|None:
  if (m:=_hf_exp2_src(x)) is None: return None
  arg = ctx[m[0]] if m[0].dtype == dtypes.half else f"__builtin_convertvector({ctx[m[0]]}, {ctx.render_type(x)})"
  if m[1] is not None: arg = f"({arg}*(({ctx.render_type(x)})((__fp16){m[1]!r}f)))"
  return f"__tg_exp2_h{x.max_numel()}({arg})"

def _qf_math_half(x:UOp) -> UOp|None:
  # half EXP2 / RECIPROCAL go through float32 (the helpers are float32; scalar __fp16 can't be a function argument)
  if x.dtype != dtypes.half: return None
  return x.src[0].cast(dtypes.float32).alu(x.op).cast(dtypes.half)

def _lane_slice(x:UOp) -> tuple[UOp, list[int]]|None:
  # STACK(v[k], v[k+1], ..., v[k+n-1]) of one vector v -> (v, [k..k+n-1])
  if len(x.src) < 2 or any(s.op is not Ops.INDEX or len(s.src) != 2 or s.src[0] is not x.src[0].src[0] for s in x.src): return None
  v = x.src[0].src[0]
  if v._shape is None or len(v._shape) != 1: return None
  lanes = [s.src[1].src[0].arg if s.src[1].op is Ops.CAST else s.src[1].arg for s in x.src]
  if not all(isinstance(l, int) for l in lanes) or lanes != list(range(lanes[0], lanes[0]+len(lanes))): return None
  return v, lanes

def _lane_gather(srcs:tuple[UOp, ...]) -> tuple[list[UOp], list[int]]|None:
  # STACK of constant lanes of up to 8 equal-width vectors (a per-group value repeated over the group's lanes, lane i -> i // 4;
  # element k of 32 groups of 4 loaded as four 32-lane vectors) -> (the vectors, lanes into their concatenation): rendered as
  # __builtin_shufflevector (pairs concatenated first), which clang lowers to HVX permutes, instead of a lane constructor
  if len(srcs) < 2 or any(s.op is not Ops.INDEX or len(s.src) != 2 for s in srcs): return None
  # (one lane repeated is a splat: _splat_of_loaded_lane reloads it as a scalar for one vsplat)
  if all(s is srcs[0] for s in srcs): return None
  vs: list[UOp] = []
  for s in srcs:
    if s.src[0] not in vs: vs.append(s.src[0])
  w = vs[0]._shape
  if len(vs) > 8 or w is None or len(w) != 1 or any(v._shape != w for v in vs): return None
  lanes = [_lane(s.src[1]) for s in srcs]
  if not all(isinstance(l, int) for l in lanes): return None
  return vs, [vs.index(s.src[0]) * w[0] + l for s, l in zip(srcs, lanes)]

HVX_TRANSPOSE_NET = getenv("HVX_TRANSPOSE_NET", 1)
def _transpose_col(x:UOp) -> tuple[list[UOp], int]|None:
  # STACK(v_0[i], v_1[i], ..., v_{n-1}[i]) of n distinct n-lane vectors (n a power of two, >= 8): column i of the n x n block
  # whose rows are the v_j -- what a transposing copy's stores are once both its axes are upcast (heuristic HVX_TRANSPOSE)
  n = len(x.src)
  if n < 8 or n & (n - 1) or any(s.op is not Ops.INDEX or len(s.src) != 2 for s in x.src): return None
  vs = [s.src[0] for s in x.src]
  lanes = {_lane(s.src[1]) for s in x.src}
  if len(lanes) != 1 or None in lanes or len(set(vs)) != n or any(v._shape != (n,) for v in vs): return None
  return vs, lanes.pop()

def _transpose_helper(t:str, n:int) -> str:
  # the n x n transpose of rows r0..r{n-1} into o[0..n-1]: log2(n) butterfly stages of two shuffles per row pair (rows r, r+b:
  # swap r's columns with bit b set and r+b's with it clear). A barrier per stage: without it LLVM folds each output's chain of
  # shuffles back into one wide multi-source shuffle. Called once per block (_transpose_groups), its columns read from o
  lines = [f"static inline void __tr{n}_{_c_ident(t)}({t}* o, {', '.join(f'{t} r{j}' for j in range(n))}) {{"]
  b = n // 2
  while b:
    lo = ",".join(str(c if not c & b else n + c - b) for c in range(n))
    hi = ",".join(str(c + b if not c & b else n + c) for c in range(n))
    for r in range(n):
      if r & b: continue
      lines.append(f"  {{ {t} a = r{r}, c = r{r + b}; r{r} = __builtin_shufflevector(a, c, {lo}); r{r + b} = __builtin_shufflevector(a, c, {hi}); }}")
    lines.append("  " + " ".join(f'__asm__("" : "+v"(r{j}));' for j in range(n)))
    b //= 2
  lines.append("  " + " ".join(f"o[{j}] = r{j};" for j in range(n)))
  return "\n".join(lines + ["}"])

def _c_ident(t:str) -> str: return re.sub(r"\W", "_", t)

def _transpose_groups(ren, uops:list[UOp]) -> list[UOp]:
  """the column STACKs of each block (_transpose_col, whole 128-byte rows): one statement computing the block's transpose into a
  local array, inserted before its first column, and every column rendered as an element of it (ren._tr_cols)"""
  ren._tr_cols, ren._tr_types = {}, set()
  if not HVX_TRANSPOSE_NET: return uops
  groups: dict[tuple, list[tuple[int, UOp, int]]] = {}
  for p, u in enumerate(uops):
    if u.op is Ops.STACK and (g := _transpose_col(u)) is not None and len(g[0]) * u.dtype.itemsize == 128:
      groups.setdefault(tuple(g[0]), []).append((p, u, g[1]))
  inserts: dict[int, UOp] = {}
  for gid, (vs, cols) in enumerate(groups.items()):
    if len(cols) < 2: continue
    n, t = len(vs), ren._render_dtype(cols[0][1].dtype, len(vs), AddrSpace.REG)
    ren._tr_types.add((t, n))
    inserts[min(p for p, _, _ in cols)] = UOp(Ops.CUSTOM, dtypes.void, tuple(vs),
      f"{t} _tr{gid}[{n}]; __tr{n}_{_c_ident(t)}(_tr{gid}, " + ", ".join(f"{{{j}}}" for j in range(n)) + ");")
    for _, u, i in cols: ren._tr_cols[u] = f"_tr{gid}[{i}]"
  return [x for p, u in enumerate(uops) for x in ((inserts[p], u) if p in inserts else (u,))]

def _render_transpose_col(ctx, x:UOp) -> str|None: return getattr(ctx, "_tr_cols", {}).get(x)

# HVX_GATHER_MATH's strided gathers (a STACK of scalar float loads at constant offsets from one address, stride 2 / 3 / 10 in the
# reference-point update): whole-vector loads over the span and a shuffle tree that drops each lane into place, instead of one
# scalar load + vinsert + valign per lane (and the scalar registers they hold, spilled). The span's vector loads stay inside it
# (the last one ends at the last element), so nothing past the buffer is read
def _strided_gather(ctx, x:UOp) -> str|None:
  n = len(x.src)
  if not getattr(ctx, "_gm_kernel", False) or n < 16 or not _hvx_chunkable(n) or x.dtype != dtypes.float32: return None
  s0 = x.src[0]
  if any(s.op is not Ops.LOAD or s._shape != () or s.src[0].op is not Ops.INDEX or len(s.src[0].src) != 2 or len(s.src) != len(s0.src) or
         s.src[0].src[0] is not s0.src[0].src[0] or s.src[1:] != s0.src[1:] for s in x.src): return None
  offs = []
  for s in x.src:
    d = (s.src[0].src[1] - s0.src[0].src[1]).simplify()
    if d.op is Ops.CAST: d = d.src[0]
    if d.op is not Ops.CONST or not isinstance(d.arg, int): return None
    offs.append(d.arg)
  lo = min(offs)
  rel, span = tuple(o - lo for o in offs), max(offs) - lo + 1
  if span < 32 or span > 16 * 32: return None
  name = f"__tg_gather{n}_{len(ctx._gathers)}" if (n, rel) not in ctx._gathers else ctx._gathers[(n, rel)][0]
  ctx._gathers.setdefault((n, rel), (name, ctx.render_type(x), span))
  call = f"{name}({ctx[x.src[offs.index(lo)].src[0]]})"
  return call if len(s0.src) == 1 else f"(({ctx[s0.src[2]]})?{call}:(({ctx.render_type(x)})({ctx[s0.src[1]]})))"

def _gather_helper(n:int, rel:tuple, name:str, t:str, span:int) -> str:
  nv = -(-span // 32)
  vo = [min(32 * j, span - 32) for j in range(nv)]
  out = [f"static inline {t} {name}(const float* p) {{"] + [f" __tg_gv v{j} = *(const __tg_gvu*)(p+{o});" for j, o in enumerate(vo)]
  chunks = []
  for c in range(-(-n // 32)):
    parts = []
    for j in range(nv):
      lanes = {i - 32 * c: rel[i] - vo[j] for i in range(32 * c, min(n, 32 * c + 32)) if min(rel[i] // 32, nv - 1) == j}
      if lanes: parts.append((f"__builtin_shufflevector(v{j}, v{j}, {','.join(str(lanes.get(i, -1)) for i in range(32))})", set(lanes)))
    while len(parts) > 1:
      nxt = [(f"__builtin_shufflevector({a}, {b}, {','.join(str(i if i in la else 32 + i if i in lb else -1) for i in range(32))})", la | lb)
             for (a, la), (b, lb) in zip(parts[0::2], parts[1::2])]
      parts = nxt + ([parts[-1]] if len(parts) % 2 else [])
    chunks.append(parts[0][0])
  w = 32
  while len(chunks) > 1:  # concatenated pairwise (an odd one out paired with itself: its copy is past n, dropped below)
    if len(chunks) % 2: chunks.append(chunks[-1])
    chunks, w = [f"__builtin_shufflevector({a}, {b}, {','.join(map(str, range(2 * w)))})" for a, b in zip(chunks[0::2], chunks[1::2])], 2 * w
  tail = f"__builtin_shufflevector(r, r, {','.join(map(str, range(n)))}); }}" if n % 32 else "r; }"
  out.append(f" __auto_type r = {chunks[0]}; return ({t}){tail}")
  return "\n".join(out)

def _render_lane_gather(ctx, x:UOp) -> str|None:
  if not HVX_LANE_GATHER or (g:=_lane_gather(x.src)) is None: return None
  vs, lanes = g
  w = vs[0]._shape[0]
  def cat(a:str, b:str, n:int) -> str: return f"__builtin_shufflevector({a}, {b}, {','.join(map(str, range(2 * n)))})"
  # concatenate pairwise (an odd one out paired with itself) down to the two operands of the final shuffle
  srcs = [ctx[v] for v in vs]
  while len(srcs) > 2:
    srcs = [cat(srcs[i], srcs[i + 1] if i + 1 < len(srcs) else srcs[i], w) for i in range(0, len(srcs), 2)]
    w *= 2
  a, b = (srcs[0], srcs[0]) if len(srcs) == 1 else srcs
  return f"(({ctx.render_type(x)})__builtin_shufflevector({a}, {b}, {','.join(map(str, lanes))}))"

def _lane_concat(x:UOp) -> list[UOp]|None:
  # STACK(a[0..n-1], b[0..n-1], ...) of whole equal-width vectors one after another (memory_coalescing loads a 128-lane int32 row as
  # two 64-lane vectors) -> [a, b, ...]
  n = len(x.src)
  if n < 4 or any(s.op is not Ops.INDEX or len(s.src) != 2 for s in x.src): return None
  vs, w = [], x.src[0].src[0]._shape
  if w is None or len(w) != 1 or n % w[0] != 0 or (n // w[0]) & (n // w[0] - 1) or n // w[0] < 2: return None
  for i in range(n // w[0]):
    chunk = x.src[i*w[0]:(i+1)*w[0]]
    if any(s.src[0] is not chunk[0].src[0] for s in chunk) or chunk[0].src[0]._shape != w: return None
    if [_lane(s.src[1]) for s in chunk] != list(range(w[0])): return None
    vs.append(chunk[0].src[0])
  return vs

def _render_lane_concat(ctx, x:UOp) -> str|None:
  if (vs:=_lane_concat(x)) is None: return None
  parts, w = [ctx[v] for v in vs], vs[0]._shape[0]
  while len(parts) > 1:  # pairwise: shufflevector takes two vectors of the same width
    parts = [f"__builtin_shufflevector({parts[i]}, {parts[i+1]}, {','.join(str(l) for l in range(2*w))})" for i in range(0, len(parts), 2)]
    w *= 2
  return f"(({ctx.render_type(x)}){parts[0]})"

# NOTE: this just increases readability of the generated code
def _lane_window(ctx, x:UOp) -> str|None:
  # a window of a loaded vector (an HMX epilogue's 32-lane rows of the 128-lane accumulator-array vectors): read it again from
  # memory. As a __builtin_shufflevector at a lane offset that isn't a register boundary, clang v19 builds it lane by lane
  # (vinsert, ~6x the packets); a vector load of the window is one vmem(u). Only if nothing stores to that buffer in between
  if (sl:=_lane_slice(x)) is None or not _loaded_unchanged(ctx, v:=sl[0], x): return None
  return f"(*(({ctx.render_type(x)}*)(({ctx.render_dtype(x.src[0].dtype)}*){ctx[v.src[0]]}+{sl[1][0]})))"

def _lane_join(ctx, x:UOp) -> str|None:
  # STACK of consecutive elements of memory that came in as several narrower loads of one buffer (a 128-lane u16 load split into two
  # 64-lane halves, say), each element a lane of one of them: as a per-lane constructor of scalar reloads, clang builds the wide
  # vector one word at a time (vinsert; 256 scalar loads for 128 u16 lanes). One unaligned wide load of the same memory instead
  # (only if nothing stores to that buffer in between). DSP_V65_LANE_JOIN=0 turns it off
  if not _v65_hw() or not getenv("DSP_V65_LANE_JOIN", 1) or len(x.src) < 2: return None
  if not all(s.op is Ops.INDEX and len(s.src) == 2 and s.src[0].op is Ops.LOAD and len(s.src[0].src) == 1 for s in x.src): return None
  loads = list(dict.fromkeys(s.src[0] for s in x.src))
  # each load's address is SHRINK(buffer, start, size): the same buffer, starts a constant apart
  if len(loads) < 2 or any(v.src[0].op is not Ops.SHRINK or len(v.src[0].src) != 3 or v.src[0].src[0] is not loads[0].src[0].src[0]
                           for v in loads): return None
  offs = {}
  for v in loads:
    d = (v.src[0].src[1] - loads[0].src[0].src[1]).simplify()
    if d.op is not Ops.CONST: return None
    offs[v] = int(d.arg)
  lanes = [_lane(s.src[1]) for s in x.src]
  if any(l is None for l in lanes): return None
  pos = [offs[s.src[0]] + l for s, l in zip(x.src, lanes)]
  if pos != list(range(pos[0], pos[0] + len(pos))) or not all(_loaded_unchanged(ctx, v, x) for v in loads): return None
  first = x.src[0].src[0]
  return f"(*(({ctx.render_type(x)}_u*)(({ctx.render_dtype(x.src[0].dtype)}*){ctx[first.src[0]]}+{lanes[0]})))"

def _inline_vector_load(ctx, u:UOp) -> bool:
  # a vector load used once, later in the same loop body, with no store to its buffer in between: render it at the use. Loads
  # come out of the linearizer early (an HMX epilogue loads all 32 residual rows before the first store), and clang then
  # keeps them all live -- 32 x 64 bytes against 32 HVX registers -- and spills them, rebuilding each lane by lane (vinsert)
  if u.max_numel() == 1 or len(users:=getattr(ctx, "_users", {}).get(u, [])) != 1: return False
  x, pos = users[0], ctx._pos
  return x in pos and not any(pos[u] < i < pos[x] for i in ctx._scopes) and _loaded_unchanged(ctx, u, x)

def _loaded_unchanged(ctx, v:UOp, x:UOp) -> bool:
  # v is a plain load and nothing stores to its buffer between v and its use x (so the memory can be read again at x)
  pos, stores = getattr(ctx, "_pos", {}), getattr(ctx, "_stores", [])
  if v.op is not Ops.LOAD or len(v.src) != 1 or v not in pos or x not in pos: return False
  return not any(pos[v] < i < pos[x] and p is _hmx_param(v.src[0]) for i, p in stores)

def _splat_of_loaded_lane(ctx, x:UOp) -> str|None:
  if len(x.src) < 2 or any(s is not x.src[0] for s in x.src): return None
  s = x.src[0]
  if s.op is not Ops.INDEX or len(s.src) != 2 or s._shape != () or (lane:=_lane(s.src[1])) is None: return None
  if not _loaded_unchanged(ctx, v:=s.src[0], x): return None
  return f"(({ctx.render_type(x)})((({ctx.render_dtype(s.dtype)}*){ctx[v.src[0]]})[{lane}]))"

def _splat_scalar(ctx, x:UOp) -> str|None:
  # the scalar a float32 vector splat repeats (a loaded vector's lane reloaded from memory, as _splat_of_loaded_lane does), or None
  if x.op is not Ops.STACK or len(x.src) < 2 or any(s is not x.src[0] for s in x.src) or (s:=x.src[0])._shape != () or s.dtype != dtypes.float32:
    return None
  if s.op is Ops.INDEX and len(s.src) == 2 and (lane:=_lane(s.src[1])) is not None and _loaded_unchanged(ctx, v:=s.src[0], x):
    return f"(((float*){ctx[v.src[0]]})[{lane}])"
  return ctx[s]

# a reciprocal of a splat of lane k of a vector v is a splat of lane k of v's reciprocal (one vector helper, which clang computes
# once for every lane: it is pure), else a splat of one scalar reciprocal: the vector helper per splat did the same work n times.
# The attention's softmax normalization divides each column of a 32x32 transposed tile by its row sum: 32 vector reciprocals per
# tile were 72% of E_30_2_4_32_32 (hexagon-sim 195K cycles per slice; 59K with one, 90K with 32 scalar divides). HVX_SPLAT_RECIP=0
def _splat_recip_on() -> bool: return bool(getenv("HVX_SPLAT_RECIP", 1))
def _recip_of_splat(ctx, x:UOp, st:UOp) -> str|None:
  if not (HVX_QFLOAT and _splat_recip_on() and x.dtype == dtypes.float32 and (sc:=_splat_scalar(ctx, st)) is not None): return None
  return f"(({ctx.render_type(x)})(1.0f/{sc}))"

def _hoist_splat_recip(uops:list[UOp]) -> list[UOp]:
  # RECIPROCAL(splat(v[k])) -> splat(R[k]), a / splat(v[k]) -> a * splat(R[k]), with R = RECIPROCAL(v) once, right after v (v: a
  # float32 vector as wide as the splat)
  if not (HVX_QFLOAT and QF_MATH and _splat_recip_on()): return uops
  recips: dict[UOp, UOp] = {}
  sub: dict[UOp, list[UOp]] = {}
  for u in uops:
    if u.dtype != dtypes.float32 or not ((u.op is Ops.RECIPROCAL and len(u.src) == 1) or (u.op is Ops.FDIV and len(u.src) == 2)): continue
    st = u.src[-1]
    if not (st.op is Ops.STACK and len(st.src) > 1 and all(x is st.src[0] for x in st.src) and (s:=st.src[0]).op is Ops.INDEX and
            len(s.src) == 2 and _lane(s.src[1]) is not None and (v:=s.src[0]).dtype == dtypes.float32 and v.max_numel() == u.max_numel()):
      continue
    r = recips.setdefault(v, UOp(Ops.RECIPROCAL, v.dtype, (v,)))
    lane = UOp(Ops.INDEX, s.dtype, (r, s.src[1]))
    splat = UOp(Ops.STACK, st.dtype, (lane,) * len(st.src))
    sub[u] = [lane, splat] if u.op is Ops.RECIPROCAL else [lane, splat, UOp(Ops.MUL, u.dtype, (u.src[0], splat))]
  if not sub: return uops
  out: list[UOp] = []
  done: dict[UOp, UOp] = {}
  for u in uops:
    if u in sub:
      chain = sub[u]
      if u.op is Ops.FDIV: chain[-1] = chain[-1].replace(src=(done.get(u.src[0], u.src[0]), chain[1]))
      out.extend(chain)
      done[u] = chain[-1]
    else:
      done[u] = n = u.replace(src=tuple(done.get(x, x) for x in u.src))
      out.append(n)
      if u in recips: out.append(recips[u].replace(src=(n,)))
  return out

def _lane_of_loaded(ctx, x:UOp) -> str|None:
  # v65 (DSP_V65_HW): one scalar lane of a loaded vector, used on its own (a table index, say), is a scalar reload from memory:
  # extracting lanes of an HVX register one by one costs far more than the scalar loads it saves
  if not _v65_hw() or len(x.src) != 2 or x._shape != () or x.src[0].max_numel() <= 1 or (lane:=_lane(x.src[1])) is None: return None
  if not _loaded_unchanged(ctx, v:=x.src[0], x): return None
  return f"((({ctx.render_dtype(x.dtype)}*){ctx[v.src[0]]})[{lane}])"

def _prefetch_distance(ctx, bidx:UOp, itemsize:int) -> int:
  if HVX_PREFETCH_STRIDES <= 0 or len(bidx.src) < 2 or not (pos:=getattr(ctx, "_pos", None)): return HVX_PREFETCH
  idx = bidx.src[1]
  rngs = [r for r in idx.toposort() if r.op is Ops.RANGE and r in pos]
  if not rngs: return HVX_PREFETCH
  inner = max(rngs, key=lambda r: pos[r])
  zero = {r:r.const_like(0) for r in rngs}
  d = (idx.substitute({**zero, inner:inner.const_like(1)}).simplify() - idx.substitute(zero).simplify()).simplify()
  if d.op is not Ops.CONST: return HVX_PREFETCH
  step = int(d.arg) * itemsize
  return HVX_PREFETCH_STRIDES * step if step > 256 else HVX_PREFETCH

# a sub-line load (scalar float code on v65: a float4 of 4 pixels) that walks a reduction at a large stride (a 1x1 conv over
# NCHW channels) misses on every step, and the vector-load prefetch above skips it for being under a line. One dcfetch
# HVX_PREFETCH_STRIDES steps ahead per load hides that. Read through a function: pattern functions snapshot module globals
def _subline_prefetch_on() -> bool: return bool(getenv("HVX_PREFETCH_SUBLINE", 1))
def _subline_prefetch(ctx, bidx:UOp, x:UOp) -> str|None:
  nbytes = x.max_numel()*x.dtype.itemsize
  if not _subline_prefetch_on() or HVX_PREFETCH_STRIDES <= 0 or nbytes >= 64 or bidx.addrspace is not AddrSpace.GLOBAL: return None
  if _l2_streamed(ctx, bidx): return None
  if (dist:=_prefetch_distance(ctx, bidx, x.dtype.itemsize)) == HVX_PREFETCH: return None  # not a strided reduction walk
  return f"(__builtin_HEXAGON_Y2_dcfetch((char*){ctx[bidx]}+{dist}), {ctx.render_access(bidx)})"

# ***** L2 stream prefetch (v68+) *****
# A kernel's DDR input streams, per thread slice, as l2fetch boxes. The loads of one buffer are a stream. At the top of a loop
# L whose K iterations cover about HVX_L2STREAM_KB of it, every K-th iteration fetches the box of iterations [i, i+2K): this
# chunk (in L2 already, but for the first) and the next. A second l2fetch replaces one in flight, so one stream per loop.
# The box is the exact footprint of those iterations (an l2fetch past a buffer can fault the PD): a stream qualifies when the
# inner loops' footprint is one 2-D box that loop L moves by whole rows (form "rows") or by its width (form "cols").
HVX_L2STREAM_KB = getenv("HVX_L2STREAM_KB", 16)  # 0: off
def _l2stream_kb() -> int: return HVX_L2STREAM_KB if HVX_QFLOAT else 0  # measured on the V69 only
def _l2stream_dcfetch() -> bool: return bool(getenv("HVX_L2STREAM_DC", 0))  # also keep the per-load dcfetches of a planned stream

def _l2_eval(u:UOp, env:dict, memo:dict):
  if (r:=memo.get(u, memo)) is not memo: return r
  if u in env: r = env[u]
  elif u.op is Ops.CONST: r = u.arg if isinstance(u.arg, int) else None
  elif u.op is Ops.CAST: r = _l2_eval(u.src[0], env, memo)
  elif u.op in _HMX_EVAL and len(u.src) == 2:
    a, b = _l2_eval(u.src[0], env, memo), _l2_eval(u.src[1], env, memo)
    r = None if a is None or b is None or (u.op in (Ops.CDIV, Ops.CMOD) and b == 0) else _HMX_EVAL[u.op](a, b)
  else: r = None
  memo[u] = r
  return r

_L2_C = {Ops.ADD: "+", Ops.SUB: "-", Ops.MUL: "*", Ops.SHL: "<<", Ops.SHR: ">>", Ops.AND: "&", Ops.OR: "|", Ops.XOR: "^", Ops.CDIV: "/",
         Ops.CMOD: "%"}
def _l2_cexpr(ctx, u:UOp, sub:dict) -> str|None:
  # an int index expression in C, the ranges in sub replaced (outer ranges and scalar params by their names)
  if u in sub: return sub[u]
  if u.op is Ops.CONST: return str(u.arg) if isinstance(u.arg, int) else None
  if u.op is Ops.CAST: return _l2_cexpr(ctx, u.src[0], sub)
  if u.op in (Ops.RANGE, Ops.PARAM): return ctx.r.get(u)
  if u.op in _L2_C and len(u.src) == 2:
    a, b = _l2_cexpr(ctx, u.src[0], sub), _l2_cexpr(ctx, u.src[1], sub)
    return None if a is None or b is None else f"({a}{_L2_C[u.op]}{b})"
  return None

def _l2_box(iv:list[tuple[int, int]]) -> tuple[int, int, int, int]|None:
  # byte intervals [a, b) -> (origin, width, stride, height) when their union is `height` rows of `width` bytes at `stride`
  rows: list[list[int]] = []
  for a, b in sorted(iv):
    if rows and a <= rows[-1][1]: rows[-1][1] = max(rows[-1][1], b)
    else: rows.append([a, b])
  w = rows[0][1] - rows[0][0]
  if any(b - a != w for a, b in rows): return None
  s = rows[1][0] - rows[0][0] if len(rows) > 1 else w
  if any(rows[k+1][0] - rows[k][0] != s for k in range(len(rows) - 1)): return None
  return rows[0][0], w, s, len(rows)

def _l2_plan(uops:list[UOp]) -> dict[UOp, list[tuple]]:
  # RANGE -> the streams prefetched at the top of its body (see _l2_stream)
  if _l2stream_kb() <= 0: return {}
  # HMX / hand-kernel helpers move their own data (and l2fetch it): leave those kernels alone. A register transpose is fine
  if any(u.op is Ops.WMMA or (u.op in (Ops.CUSTOM, Ops.CUSTOMI) and re.search(r"__(hmx|msda|dw_|rowcopy|softmax|attn)", str(u.arg)))
         for u in uops): return {}
  enclosing: dict[UOp, list[UOp]] = {}
  groups: dict[UOp, list[UOp]] = {}
  open_: list[UOp] = []
  ifs = 0
  for u in uops:
    if u.op is Ops.RANGE: open_.append(u)
    elif u.op is Ops.END and len(u.src) > 1 and u.src[1] in open_: open_.remove(u.src[1])
    elif u.op is Ops.IF: ifs += 1
    elif u.op is Ops.ENDIF: ifs -= 1
    elif ((u.op is Ops.LOAD and len(u.src) == 1) or (u.op is Ops.STORE and getenv("HVX_L2STREAM_ST", 0))) and \
         (b:=u.src[0]).addrspace is AddrSpace.GLOBAL and ((b.op is Ops.INDEX and len(b.src) == 2) or (b.op is Ops.SHRINK and len(b.src) == 3)):
      # an ungated scalar / vector load. HVX_L2STREAM_ST=1: stores too (a box of the output lines before they are written: slower,
      # enc3's E_625_2_4_128 63 -> 90 us per call on the V69, enc3 38.3 -> 39.4 ms)
      v = u if u.op is Ops.LOAD else u.src[1]
      if ifs or _gathered(b) or b.src[0].op is not Ops.PARAM or v.max_numel() * v.dtype.itemsize < getenv("HVX_L2STREAM_MINB", 1): continue
      enclosing[u] = list(open_)
      groups.setdefault(b.src[0], []).append(u)
  # one box in flight per thread (a second l2fetch replaces it): the stream that reads the most bytes, if that is 4 KB or more
  # (a bias row re-read per output row stays in L2 anyway)
  tgt = _l2stream_kb() * 1024
  st = [x for p, loads in groups.items() if (x:=_l2_stream(p, loads, enclosing, tgt)) is not None and x[1][-1] >= 4096]
  return {(b:=max(st, key=lambda x: x[1][-1]))[0]: [b[1]]} if st else {}

def _l2_stream(p:UOp, loads:list[UOp], enclosing:dict, target:int):
  # -> (L, (param, reference index, box origin - reference address, form, width, stride, height, step of L, K, iterations of L,
  # inner ranges, bytes per thread slice)) or None. Bytes throughout; the reference is the first load's index with the inner loops at 0. The innermost
  # loop that qualifies, unless one chunk takes all of it: then the next loop out that does, for bigger boxes
  isz, idxs = p.dtype.itemsize, [x.src[0].src[1] for x in loads]
  nbs = [v.max_numel() * v.dtype.itemsize for x in loads for v in [x if x.op is Ops.LOAD else x.src[1]]]
  common = [r for r in enclosing[loads[0]] if all(r in enclosing[x] for x in loads)]
  leaves = {u for i in idxs for u in i.toposort() if u.op in (Ops.RANGE, Ops.PARAM)}
  if any(u.op is Ops.RANGE and u not in common for u in leaves): return None
  found = None
  for li in range(len(common) - 1, -1, -1):
    L, n = common[li], int(common[li].vmax) + 1
    inner = [r for r in common[li+1:] if r in leaves]
    if n < 2 or L not in leaves: continue
    if prod(int(r.vmax) + 1 for r in inner) * len(loads) > 8192: return found
    def footprint(env):
      ref, iv = _l2_eval(idxs[0], {**env, **{r: 0 for r in inner}}, {}), []
      for combo in itertools.product(*[range(int(r.vmax) + 1) for r in inner]):
        e, m = {**env, **dict(zip(inner, combo))}, {}
        for i, nb in zip(idxs, nbs):
          if (a:=_l2_eval(i, e, m)) is None: return None
          iv.append((a * isz, a * isz + nb))
      return None if ref is None or (box:=_l2_box(iv)) is None else (box[0] - ref * isz, *box[1:], ref * isz)
    shapes, steps = set(), set()
    for lo in (0, max(0, n - 2)):
      base = {u: (0 if lo == 0 else int(u.vmax)) for u in leaves if u not in inner and u is not L}
      f0, f1 = footprint({**base, L: lo}), footprint({**base, L: lo + 1})
      if f0 is None or f1 is None: return found
      shapes |= {f0[:4], f1[:4]}
      steps.add(f1[4] - f0[4])
    if len(shapes) != 1 or len(steps) != 1: return found
    (off, w, s, h), step = shapes.pop(), steps.pop()
    # the reference must move by the same step on every iteration of L (no div / mod of L in the index)
    z = {u: 0 for u in leaves}
    if any(_l2_eval(idxs[0], {**z, L: k}, {}) * isz != k * step + _l2_eval(idxs[0], z, {}) * isz for k in range(n)): return found
    # a contiguous stream of whole vectors is left to their dcfetches (HVX_PREFETCH bytes ahead): boxes of it were slower (the
    # decoder's fp32 -> fp16 casts E_450_4_128 43 -> 53 us per call on the V69, KB=16); HVX_L2STREAM_SEQ=1 boxes it anyway
    if h == 1 and step == w and min(nbs) >= 128 and HVX_PREFETCH > 0 and not getenv("HVX_L2STREAM_SEQ", 0) and loads[0].op is Ops.LOAD:
      return found
    if h == 1 and step >= w: form = "rows"
    elif h > 1 and step == w: form = "cols"
    else: continue  # the next loop out may move the whole footprint as one box
    k = max(1, -(-target // (w * h)))
    if form == "rows" and (step >= 65536 or w >= 65536): return found
    if form == "cols" and (s >= 65536 or h >= 65536 or min(2 * k, n) * w >= 65536): return found
    total = w * h * n * prod(int(r.vmax) + 1 for r in common[:li] if r in leaves)
    # a whole loop in one box that is issued per iteration of an outer loop must still be a worthwhile box (BEVFormer's
    # E_6_375_2_4_3_32: a 384-byte box per row, 2250 per call, 0.79 -> 1.03 ms on the V69)
    if k >= n and n * w * h < 4096 and any(int(r.vmax) > 0 for r in common[:li]): continue
    found = L, (p, idxs[0], off, form, w, s if form == "cols" else step, h, step, k, n, inner, total)
    if k < n: return found
  return found

def _l2_streamed(ctx, bidx:UOp) -> bool:
  # a load of a planned stream drops its dcfetches (unless HVX_L2STREAM_DC)
  return not _l2stream_dcfetch() and len(bidx.src) > 1 and any(s[0] is bidx.src[0] for v in getattr(ctx, "_l2", {}).values() for s in v)

def _l2_for(ctx, x:UOp) -> str|None:
  # a planned loop, strip-mined: an outer loop over chunks of K iterations issues the box, the inner loop runs the chunk. A branch
  # inside the hot loop instead cost more than the fetch saved (the decoder's r_900_32 row sums 55 -> 105 us per call on the V69,
  # 60K -> 144K cycles on hexagon-sim, the same with the l2fetch replaced by a nop)
  if x.dtype == dtypes.void or not (plan:=getattr(ctx, "_l2", {}).get(x)): return None
  p, idx, off, form, w, s, h, _, k, n, inner, _ = plan[0]
  i, c = ctx[x], f"{ctx[x]}_c"
  if (e:=_l2_cexpr(ctx, idx, {**{r: "0" for r in inner}, x: "_o"})) is None or p not in ctx.r: return None
  wd, ht = (str(w), "_n") if form == "rows" else (f"_n*{w}", str(h))
  # the first chunk fetches itself and the next; later ones only the next, [c+K, c+2K): their own came as the one before's next
  o = f"{c} ? {c}+{k} : 0" if getenv("HVX_L2STREAM_NEXT", 1) else c
  end = f"{c}+{k}" if n % k == 0 else f"({c}+{k} < {n} ? {c}+{k} : {n})"
  return (f"for (int {c} = 0; {c} < {n}; {c} += {k}) {{\n  {{ int _o = {o}, _n = {c}+{2*k} < {n} ? {c}+{2*k} : {n}; _n -= _o; "
          f"if (_n > 0) __tg_l2box((const char*)({ctx.r[p]}+{e})+{off}, {s}u, {wd}, {ht}); }}\n"
          f"for ({ctx.render_dtype(x.dtype)} {i} = {c}; {i} < {end}; {i}++) {{")

_L2BOX = """/* one l2fetch box: `height` rows of `width` bytes at `stride` (the 64-bit form, 16-bit fields): _l2_plan in ops_dsp.py */
static inline void __tg_l2box(const char* p, unsigned stride, unsigned width, unsigned height) {
  if (stride >= 65536u || width >= 65536u || height >= 65536u || !height || !width) return;
  __builtin_HEXAGON_Y5_l2fetch((void*)p, ((long long)stride << 32) | ((long long)width << 16) | height);
}"""

_SF_BARRIER = ("typedef float __hvx_f __attribute__((ext_vector_type(32)));\n"
               "static inline __hvx_f __hvx_sfbar(__hvx_f a) { __asm__(\"\" : \"+v\"(a)); return a; }")
def _sf_bits(ctx, x:UOp) -> str|None:
  if not HVX_QFLOAT or not _revec_bitcast() or x._shape is None or not _hvx_chunkable(n:=x.max_numel()) or n < 16: return None
  return f"__builtin_bit_cast({ctx.render_type(x)}, ({ctx.render_type(x.src[0])}){_hvx_chunked(n, lambda a: f'__hvx_sfbar({a})', [ctx[x.src[0]]])})"

def _vec_fmax(ctx, x:UOp) -> str|None:
  return f"__builtin_elementwise_max({ctx[x.src[0]]},{ctx[x.src[1]]})" if HVX_QFLOAT and x.max_numel() > 1 else None

def _interleave4_stack(ctx, x:UOp) -> str|None:
  # a 128-lane int8 STACK whose lane 4k+j is element k of the j-th of four 32-lane vectors (the int8 conv's dot-product
  # operand, built from four loaded vectors): two __builtin_shufflevector interleaves instead of 128 scalar lane inserts.
  # t01 = (v0[k], v1[k]) pairs, t23 = (v2[k], v3[k]) pairs; the result takes two bytes from each, per k
  if x.max_numel() != 128 or len(x.src) != 128 or x.dtype not in (dtypes.int8, dtypes.uint8): return None
  vecs: list[UOp] = []
  for j in range(4):
    s = x.src[j]
    if s.op is not Ops.INDEX or len(s.src) != 2 or _lane(s.src[1]) != 0 or s.src[0]._shape != (32,): return None
    vecs.append(s.src[0])
  for i, s in enumerate(x.src):
    if s.op is not Ops.INDEX or len(s.src) != 2 or s.src[0] is not vecs[i % 4] or _lane(s.src[1]) != i // 4: return None
  t01 = ", ".join(str(v) for k in range(32) for v in (k, 32 + k))
  idx = ", ".join(str(2 * (i // 4) + i % 4) if i % 4 < 2 else str(64 + 2 * (i // 4) + (i % 4 - 2)) for i in range(128))
  a, b, c, d = (ctx[v] for v in vecs)
  return (f"__builtin_shufflevector(__builtin_shufflevector({a}, {b}, {t01}), "
          f"__builtin_shufflevector({c}, {d}, {t01}), {idx})")

# HVX_REVEC_CMP: compares, bool logic, WHERE and float TRUNC re-vectorize too, at whole-HVX-register lane counts (a multiple
# of 32) over 32-bit operands. Kept scalar, a gather's bounds test / bilinear weight / floor ran as one scalar statement per
# lane (BEVFormer's sampler: ~40 per sample). Rendering (dsp_string, _cmp_helpers): a compare is an int mask (-1 / 0, what a
# C vector compare yields), narrowed to tinygrad's 0/1 byte-per-lane bool vector only where one is materialized; WHERE is a
# bit select on that mask, a bool -> float cast an AND with 1.0f's bits, and TRUNC / float -> int32 are exact integer-only
# helpers (v68/v69 have no vector float <-> int convert instruction; LLVM's own convertvector is integer vector code too, but truncf
# is a libcall per lane). An HVX_GATHER_MATH kernel's compares re-vectorize without this flag (_CMP_SCOPE).
# Small bool vectors stay scalar: LLVM's Hexagon backend can't select some of those ("v2i32 = bitcast (V2Q ...)").
HVX_REVEC_CMP = getenv("HVX_REVEC_CMP", 0)
def _gather_math() -> bool:
  from tinygrad.codegen.opt import heuristic  # HVX_GATHER_MATH (heuristic.py): one flag for the upcast and its rendering
  return bool(heuristic.HVX_GATHER_MATH)
# compares re-vectorize everywhere with HVX_REVEC_CMP, else only inside an HVX_GATHER_MATH kernel's stores (hvx_group_stores sets
# this while it rebuilds them, the renderer while it renders a kernel holding vector compares), and so do gathered loads (lane
# constructors of scalar loads): other kernels keep their code
_CMP_SCOPE = [False]
HVX_SPLAT_WHERE = getenv("HVX_SPLAT_WHERE", 1)
_CMP = {Ops.CMPLT: "<", Ops.CMPNE: "!=", Ops.CMPEQ: "=="}
def _revec_cmp() -> bool: return bool(HVX_REVEC_CMP) or _CMP_SCOPE[0]
HVX_SPLAT_SCALAR = getenv("HVX_SPLAT_SCALAR", 0)
def _splat_scalar_on() -> bool: return bool(HVX_SPLAT_SCALAR)
# (HVX_GATHER_MATH's upcasts are any 16 to 128 lanes, a divisor of the row count times the columns: as int masks those widen to
# whole registers fine)
def _cmp_lanes(n:int) -> bool: return n % 32 == 0 or (_CMP_SCOPE[0] and _hvx_chunkable(n))
def _bool_lanes_ok(n:int) -> bool: return _revec_cmp() and _cmp_lanes(n)
def _is32(dt) -> bool: return dt in (dtypes.float32, dtypes.int32, dtypes.uint32)
def _cmp_vec_op(u:UOp, n:int) -> bool:
  if not _bool_lanes_ok(n): return False
  if u.op is Ops.TRUNC: return u.dtype == dtypes.float32
  if u.op in _CMP: return u.dtype == dtypes.bool and (_is32(u.src[0].dtype) or u.src[0].dtype == dtypes.bool)
  if u.op in (Ops.AND, Ops.OR, Ops.XOR): return u.dtype == dtypes.bool
  if u.op is Ops.WHERE: return _is32(u.dtype)
  return False

def _vec_n(u:UOp) -> int|None:
  n = u.max_numel() if u._shape is not None else 1
  return n if n > 1 and _cmp_lanes(n) and _revec_cmp() else None

def _mask(ctx, u:UOp, n:int) -> str:
  # u (a bool vector of n lanes) as an int mask expression: -1 where true, 0 where false
  m = f"__hvx_m{n}"
  if u.op in _CMP and u.src[0].dtype != dtypes.bool: return f"({ctx[u.src[0]]}{_CMP[u.op]}{ctx[u.src[1]]})"
  if u.op in _CMP:
    a, b = _mask(ctx, u.src[0], n), _mask(ctx, u.src[1], n)
    return {Ops.CMPNE: f"({a}^{b})", Ops.CMPEQ: f"(~({a}^{b}))", Ops.CMPLT: f"(~{a}&{b})"}[u.op]
  if u.op in (Ops.AND, Ops.OR, Ops.XOR) and u.dtype == dtypes.bool:
    return f"({_mask(ctx, u.src[0], n)}{ {Ops.AND: '&', Ops.OR: '|', Ops.XOR: '^'}[u.op] }{_mask(ctx, u.src[1], n)})"
  if u.op is Ops.CONST: return f"(({m})({-1 if u.arg else 0}))"
  if u.op is Ops.STACK and all(s is u.src[0] for s in u.src) and u.src[0]._shape == ():
    s0 = u.src[0]
    return f"(({m})({-1 if s0.arg else 0}))" if s0.op is Ops.CONST else f"(({m})(-(int)({ctx[s0]})))"
  return f"(-__builtin_convertvector({ctx[u]}, {m}))"

def _cmp_where(ctx, x:UOp) -> str|None:
  if (n:=_vec_n(x)) is None or x.src[0].dtype != dtypes.bool or not _is32(x.dtype): return None
  m, t = f"__hvx_m{n}", ctx.render_type(x)
  return (f"({{ {m} _m = {_mask(ctx, x.src[0], n)}; ({t})((_m & ({m})({ctx[x.src[1]]})) | (~_m & ({m})({ctx[x.src[2]]}))); }})")

def _cmp_helpers(uops:list[UOp]) -> list[str]:
  mw, fw = set(), set()
  for u in uops:
    if (n:=_vec_n(u)) is None: continue
    if (u.op in _CMP or u.op is Ops.WHERE or u.op is Ops.CAST) and any(s.dtype == dtypes.bool for s in u.src) or u.op in _CMP: mw.add(n)
    if u.op is Ops.TRUNC and u.dtype == dtypes.float32 or u.op is Ops.CAST and u.dtype == dtypes.int32 and u.src[0].dtype == dtypes.float32:
      fw.add(n)
  out = []
  for n in sorted(mw | fw):
    out += [f"typedef int __hvx_m{n} __attribute__((ext_vector_type({n})));",
            f"typedef unsigned int __hvx_um{n} __attribute__((ext_vector_type({n})));"]
  for n in sorted(fw):
    m, um, f = f"__hvx_m{n}", f"__hvx_um{n}", f"__hvx_fv{n}"
    out += [f"typedef float {f} __attribute__((ext_vector_type({n})));",
            # trunc: clear the fraction bits (150 - biased exponent of them; above 23, |x| < 1 keeps only the sign);
            # exact for every input, including +-0, inf and NaN
            f"static inline {f} __hvx_trunc{n}({f} x) {{ {um} u = ({um})x; {m} d = 150 - ({m})((u >> 23) & 255u);"
            f" {m} sh = __builtin_elementwise_min(__builtin_elementwise_max(d, ({m})0), ({m})23) | ((d > 23) & 31);"
            f" return ({f})(u & ~((({um})1 << ({um})sh) - 1u)); }}",
            # C's (int)x for |x| < 2^31: the mantissa shifted by the exponent, then the sign
            f"static inline {m} __hvx_f2i{n}({f} x) {{ {um} u = ({um})x; {m} e = ({m})((u >> 23) & 255u) - 150;"
            f" {m} r = ({m})((u & 0x7fffffu) | 0x800000u);"
            f" r = (r >> __builtin_elementwise_min(__builtin_elementwise_max(-e, ({m})0), ({m})31))"
            f" << __builtin_elementwise_min(__builtin_elementwise_max(e, ({m})0), ({m})31);"
            f" {m} s = ({m})u >> 31; return (r ^ s) - s; }}"]
  return out

# a scalar half -> float cast (v68+): clang calls __extendhfsf2 for every one (no scalar hf instructions), ~100 cycles a value -- the
# decoder's reg-branch bias add, fp16 GEMM rows of 10 -> fp32, ran 70-85 us a call. Inline instead: the exponent rebiased (+112) and
# the mantissa shifted for normals, inf / nan kept, subnormals m * 2^-24 (an exact scalar convert); bit-exact for every half
HVX_SCALAR_H2F = getenv("HVX_SCALAR_H2F", 1)
_H2F = ("static inline float __tg_h2f(unsigned short u) { unsigned e = (u >> 10) & 31u, m = u & 1023u, s = (u & 0x8000u) << 16;"
        " unsigned b = e == 31u ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));"
        " float f; __builtin_memcpy(&f, &b, 4); float d = (float)m * 5.9604644775390625e-8f; return e ? f : (s ? -d : d); }")
def _scalar_h2f(x:UOp) -> bool:
  return bool(HVX_QFLOAT and HVX_SCALAR_H2F) and x.op is Ops.CAST and x.dtype == dtypes.float32 and x.src[0].dtype == dtypes.half and \
    x.max_numel() == 1

# ***** qf32 accumulators (HVX_QACC=1, or a kernel with register tables) *****
# a float accumulator of whole HVX registers updated as acc + (products / sums) is kept in qf32 between steps: its updates are qf32
# multiplies and adds (Q6_Vqf32_vmpy_VsfVsf / vadd_Vqf32Vqf32, per register), its final reads one conversion to sf. As float C, LLVM
# converted every product and partial sum back to sf (vX.sf = vX.qf32): 6 HVX ops a multiply-add instead of 4 (8 taps 33 -> 24 packets)
_QACC = ("typedef float __hvx_f __attribute__((ext_vector_type(32)));\ntypedef int __hvx_v __attribute__((vector_size(128)));\n"
         "#define __QB(x) __builtin_bit_cast(__hvx_v, (x))\n"
         "#define __QMUL(a, b) __builtin_HEXAGON_V6_vmpy_qf32_sf_128B(__QB(a), __QB(b))\n"
         "#define __QADD(a, b) __builtin_HEXAGON_V6_vadd_qf32_128B((a), (b))\n"
         "#define __QIN(a) __builtin_HEXAGON_V6_vadd_sf_128B(__QB(a), __builtin_HEXAGON_V6_vd0_128B())\n"
         "#define __QSF(a) __builtin_HEXAGON_V6_vconv_sf_qf32_128B(__QB(a))")

def _is_zero(u:UOp) -> bool:
  while u.op in (Ops.CAST, Ops.STACK) and (u.op is Ops.CAST or all(x is u.src[0] for x in u.src)): u = u.src[0]
  return u.op is Ops.CONST and u.arg == 0

def _qacc_find(uops:list[UOp], users:dict[UOp, list[UOp]]) -> tuple[set[UOp], set[UOp]]:
  # (update stores, final loads) of the register accumulators that qualify
  stores: dict[UOp, list[UOp]] = {}
  loads: dict[UOp, list[UOp]] = {}
  for u in uops:
    if u.op is Ops.STORE: stores.setdefault(_hmx_param(u.src[0]), []).append(u)
    elif u.op is Ops.LOAD: loads.setdefault(_hmx_param(u.src[0]), []).append(u)
  upd, fin = set(), set()
  for b, sts in stores.items():
    if b.op is not Ops.BUFFER or b.addrspace is not AddrSpace.REG or b.dtype != dtypes.float32: continue
    if any(st.src[1].dtype != dtypes.float32 or st.src[1]._shape is None or st.src[1].max_numel() % 32 or len(st.src) != 2 for st in sts): continue
    u_sts, ok = [], True
    for st in sts:
      v = st.src[1]
      if _is_zero(v): continue
      if v.op is Ops.ADD and (l:=next((x for x in v.src if x.op is Ops.LOAD and x.src[0] is st.src[0] and users.get(x) == [v]), None)) is not None \
         and users.get(v) == [st]: u_sts.append((st, l))
      else: ok = False
    if not ok or not u_sts: continue
    upd |= {st for st,_ in u_sts}
    fin |= set(loads.get(b, [])) - {l for _,l in u_sts}
  return upd, fin

def _qacc_store(ctx, x:UOp) -> str|None:
  if x not in getattr(ctx, "_qacc_upd", ()): return None
  v, n = x.src[1], x.src[1].max_numel()
  l = next(s for s in v.src if s.op is Ops.LOAD and s.src[0] is x.src[0])
  leaves: list[str] = []
  def leaf(u:UOp) -> str:
    leaves.append(ctx[u])
    return f"{{{len(leaves) - 1}}}"
  def q(u:UOp) -> str:
    # u in qf32: products and sums only this update uses stay qf32
    if ctx._users.get(u, []) and len(ctx._users[u]) == 1 and u.dtype == dtypes.float32 and u._shape is not None and u.max_numel() == n:
      if u.op is Ops.MUL: return f"__QMUL({leaf(u.src[0])}, {leaf(u.src[1])})"
      if u.op is Ops.ADD: return f"__QADD({q(u.src[0])}, {q(u.src[1])})"
    return f"__QIN({leaf(u)})"
  tmpl = f"__QADD(__QB({leaf(l)}), {q(v.src[1] if v.src[0] is l else v.src[0])})"
  # (wider than one HVX register: per 32-lane register, see _hvx_chunked)
  expr = _hvx_chunked(n, lambda *c: f"__builtin_bit_cast(__hvx_f, {tmpl.format(*c)})", leaves)
  return f"{ctx.render_access(x.src[0])} = ({ctx.render_type(v)}){expr};"

def _qacc_load(ctx, x:UOp) -> str|None:
  if x not in getattr(ctx, "_qacc_fin", ()): return None
  sf = _hvx_chunked(x.max_numel(), lambda c: f'__builtin_bit_cast(__hvx_f, __QSF({c}))', [ctx.render_access(x.src[0])])
  return f"(({ctx.render_type(x)}){sf})"

dsp_string = PatternMatcher([
  (UPat(Ops.RECIPROCAL, src=(UPat(Ops.STACK, name="st"),), name="x"), _recip_of_splat),
  (UPat(Ops.FDIV, src=(UPat.var("a"), UPat(Ops.STACK, name="st")), name="x"), lambda ctx,x,a,st:
   f"({ctx[a]}*{r})" if (r:=_recip_of_splat(ctx, x, st)) is not None else None),
  # a loop with an L2 stream prefetch (_l2_plan): strip-mined, the box issued per chunk (_l2_for); its END closes both loops
  (UPat(Ops.RANGE, name="x"), _l2_for),
  (UPat(Ops.END, src=(UPat(), UPat(Ops.RANGE, name="r"))), lambda ctx,r: "}}" if r in getattr(ctx, "_l2", {}) and r.dtype != dtypes.void else None),
  (UPat(Ops.CAST, dtype=dtypes.float32, name="x"), lambda ctx,x: f"__tg_h2f(__builtin_bit_cast(unsigned short, {ctx[x.src[0]]}))"
   if _scalar_h2f(x) else None),
  # a lane of hvx_group_stores' named vector
  (UPat(Ops.INDEX, src=(UPat(Ops.CUSTOM, arg="{0}", name="v"), UPat(name="c"))),
   lambda ctx,v,c: f"{ctx[v]}[{l}]" if (l:=_lane(c)) is not None else None),
  # HVX_REVEC_CMP (see _cmp_vec_op): vector compares as int masks narrowed to 0/1 bytes, WHERE as a mask bit select, bool ->
  # float as the mask AND 1.0f's bits, TRUNC / float -> int32 through the exact integer helpers
  (UPat(tuple(_CMP), dtype=dtypes.bool, name="x"), lambda ctx,x: f"__builtin_convertvector({_mask(ctx, x, n)} & 1, {ctx.render_type(x)})"
   if (n:=_vec_n(x)) is not None else None),
  (UPat(Ops.WHERE, name="x"), _cmp_where),
  (UPat(Ops.CAST, dtype=dtypes.float32, src=(UPat(dtype=dtypes.bool, name="b"),), name="x"), lambda ctx,x,b:
   f"(({ctx.render_type(x)})({_mask(ctx, b, n)} & ((__hvx_m{n})0x3f800000)))" if (n:=_vec_n(x)) is not None else None),
  (UPat(Ops.CAST, dtype=dtypes.int32, src=(UPat(dtype=dtypes.float32, name="f"),), name="x"), lambda ctx,x,f:
   f"(({ctx.render_type(x)})__hvx_f2i{n}({ctx[f]}))" if (n:=_vec_n(x)) is not None else None),
  (UPat(Ops.TRUNC, dtype=dtypes.float32, name="x"), lambda ctx,x:
   f"(({ctx.render_type(x)})__hvx_trunc{n}({ctx[x.src[0]]}))" if (n:=_vec_n(x)) is not None else None),
  # a bool vector that is one scalar bool broadcast: an i1 splat sign-extends to 0xFF on HVX (`sub(#0,r)` then `vsplatb`),
  # so every lane reads 255 instead of 1; the unsigned char form splats 0/1
  (UPat(Ops.STACK, name="c"), lambda ctx,c: (f"(({ctx.render_type(c)})((unsigned char)({ctx[c.src[0]]})))"
    if c.dtype == dtypes.bool and all(x is c.src[0] for x in c.src) and c.src[0].dtype == dtypes.bool else None)),
  (UPat(Ops.CAST, dtype=dtypes.half, name="x"), lambda ctx,x: _hf_exp2_render(ctx, x)),
  (UPat(Ops.FDIV, dtype=dtypes.half, name="x"), lambda ctx,x: _hf_div_render(ctx, x)),
  # a float MAX of vectors (see hvx_revectorize): HVX's native sf / hf max. It is IEEE maxNum (a NaN operand yields the other
  # operand) where the scalar form keeps tinygrad's (a<b)?b:a -- they only differ on NaN
  (UPat(Ops.MAX, dtype=(dtypes.float32, dtypes.half), name="x"), lambda ctx,x: _vec_fmax(ctx, x)),
  (UPat(Ops.STORE, name="x"), _qacc_store),
  (UPat(Ops.LOAD, src=(UPat(),), name="x"), _qacc_load),
  # a float vector's bits (HVX_REVEC_BITCAST): forced to IEEE sf first -- a qf32 value's bits are not its float's, and the rounding
  # adds before it (t + 1.5 2^23) only round in sf
  (UPat(Ops.BITCAST, dtype=(dtypes.int32, dtypes.uint32), src=(UPat(dtype=dtypes.float32),), name="x"), lambda ctx,x: _sf_bits(ctx, x)),
  (UPat(Ops.CONST, (dtypes.int8, dtypes.uint8), name="x"), lambda ctx,x: str(x.val)),
  (UPat(Ops.MUL, dtypes.float32, name="x"), lambda ctx,x:
   f"__hvx_{x.op.name.lower()}_f{x.max_numel()}({', '.join(ctx[s] for s in x.src)})" if _qf_vec(x) else None),
  # a STACK of consecutive lanes of one wider vector (memory_coalescing merged two adjacent loads) is a lane slice: one
  # shufflevector instead of a per-lane constructor; of a loaded vector, a narrower load of the same memory (_lane_window)
  (UPat(Ops.STACK, name="x"), lambda ctx,x: _interleave4_stack(ctx, x) if getenv("DSP_INTERLEAVE", 1) else None),
  (UPat(Ops.STACK, name="x"), lambda ctx,x: _lane_window(ctx, x)),
  (UPat(Ops.STACK, name="x"), lambda ctx,x: _lane_join(ctx, x)),
  (UPat(Ops.STACK, name="x"), lambda ctx,x: _render_lane_concat(ctx, x) if getenv("DSP_LANE_CONCAT", 1) else None),
  (UPat(Ops.STACK, name="x"), lambda ctx,x: f"(({ctx.render_type(x)})__builtin_shufflevector({ctx[v]}, {ctx[v]}, {','.join(str(l) for l in lanes)}))"
   if (sl:=_lane_slice(x)) is not None and (v:=sl[0]) is not None and (lanes:=sl[1]) else None),
  (UPat(Ops.STACK, name="x"), _render_transpose_col),
  (UPat(Ops.STACK, name="x"), _strided_gather),
  (UPat(Ops.STACK, name="x"), _render_lane_gather),
  # a splat of one lane of a loaded vector (memory_coalescing merged per-row loads, e.g. an HMX epilogue's bias, into one
  # vector load): reload that element as a scalar (then one vsplat) -- the lane splat clang v19 builds with vinserts
  (UPat(Ops.STACK, name="x"), lambda ctx,x: _splat_of_loaded_lane(ctx, x)),
  # a STACK of one repeated scalar is a splat, which clang lowers to a single HVX vsplat
  (UPat(Ops.STACK, name="x"), lambda ctx,x: f"(({ctx.render_type(x)})({ctx[x.src[0]]}))"
   if len(x.src) > 1 and all(s is x.src[0] for s in x.src) and x.src[0]._shape == () else None),
  # vector casts must convert per lane; a C cast between ext_vector_types is a bitcast
  # under MOCKDSP, fp16 vector casts convert lane by lane through the scalar casts (the v65 backend miscompiles the vector
  # conversion, and the scalar ones are covered by __extendhfsf2/__truncsfhf2 in fp16_helpers); the device keeps the vector op,
  # and so does a v68+ capture under MOCKDSP (traced for the device, never run by the mock): with the lane loop, a Gemm's fp16
  # operand casts on the V69 took 16 ms per 655K values and wrote garbage
  (UPat(Ops.CAST, name="x"), lambda ctx,x: (lambda src, dst, n: f"({{ {ctx.render_type(x)} _r; __typeof__({ctx[x.src[0]]}) _s = {ctx[x.src[0]]}; "
     f"for (int _i = 0; _i < {n}; _i++) _r[_i] = ({ctx.render_dtype(x.dtype)})(_s[_i]); _r; }})")(None, None, x.max_numel())
   if getenv("MOCKDSP") and not HVX_QFLOAT and x.max_numel() > 1 and (x.dtype == dtypes.half or x.src[0].dtype == dtypes.half) else None),
  (UPat(Ops.CAST, name="x"), lambda ctx,x: f"__builtin_convertvector({ctx[x.src[0]]}, {ctx.render_type(x)})"
   if x.max_numel() > 1 else None),
  # software-prefetch ahead of every vector load: streaming kernels on this DSP stall on DDR latency, not ALU. dcfetch is a
  # non-faulting hint, so prefetching past the end of a buffer is harmless. One dcfetch per 128-byte line the load covers
  # (a 128-lane int32 load is four HVX registers / lines); sub-line loads are skipped, a dcfetch per 32-byte load costs more
  # than it hides. HVX_PREFETCH is the distance in bytes (0 = off). A half-line (64-byte) load gets one dcfetch of the next
  # line instead (HVX_PREFETCH_HALF): an HMX epilogue reads its 32 rows of 64 bytes at the row stride, each a DDR miss, and the
  # tile after next reads that next line
  (UPat(Ops.LOAD, src=(UPat.var("bidx"),), name="x"), lambda ctx,bidx,x:
   "(" + "".join(f"__builtin_HEXAGON_Y2_dcfetch((char*){ctx[bidx]}+{_prefetch_distance(ctx, bidx, x.dtype.itemsize)+o}), "
                 for o in range(0, max(x.max_numel()*x.dtype.itemsize, 1), 128)) + f"{ctx.render_access(bidx)})"
   if HVX_PREFETCH > 0 and x.max_numel()*x.dtype.itemsize >= 128 and bidx.addrspace is AddrSpace.GLOBAL and not _gathered(bidx)
   and not _l2_streamed(ctx, bidx) else None),
  (UPat(Ops.LOAD, src=(UPat.var("bidx"),), name="x"), lambda ctx,bidx,x:
   f"(__builtin_HEXAGON_Y2_dcfetch((char*){ctx[bidx]}+{HVX_PREFETCH_HALF}), {ctx.render_access(bidx)})"
   if HVX_PREFETCH_HALF > 0 and x.max_numel()*x.dtype.itemsize == 64 and bidx.addrspace is AddrSpace.GLOBAL and not _l2_streamed(ctx, bidx)
   else None),
  (UPat(Ops.LOAD, src=(UPat.var("bidx"),), name="x"), _subline_prefetch),
  (UPat(Ops.INDEX, src=(UPat(Ops.LOAD), UPat()), name="x"), _lane_of_loaded),
])

# onnxsim::MSDA (nn/onnx.py MSDA): the hand-written multi-scale deformable attention kernel, test/external/dsp/hand/msda/msda_kernel.h,
# inlined as the kernel's prelude (its HVX body from v68 on, its scalar body below), plus one call that fills its argument
# struct for the one-level, MSDA_REF_PIX case and runs this thread's slice of the queries
_MSDA_CALL = """
static void __msda_call(float* out, const float* value, const float* loc, const float* ref, const float* attw, const unsigned char* vis,
                        int t, int nt, int NV, int S, int H, int W, int M, int D, int P, int Q, int NO, int NVR, int R) {
  msda_args_t a;  /* every field set (no memset: the freestanding mock link has none); only level 0 is read with L = 1 */
  a.NV = NV; a.L = 1; a.H[0] = H; a.W[0] = W; a.start[0] = 0; a.S = S; a.M = M; a.D = D; a.P = P; a.Q = Q; a.NO = NO;
  a.mode = MSDA_REF_PIX; a.NVR = NVR; a.RL = 1; a.R = R; a.RD = 2; a.vdtype = MSDA_F32;
  a.value = value; a.value_u8 = 0; a.vscale = 0; a.vzp = 0; a.loc = loc; a.ref = ref; a.attw = attw; a.vis = vis; a.out = out;
  msda_run(&a, (int)((long)Q * t / nt), (int)((long)Q * (t + 1) / nt));
}
"""
# the hand row copy of nn/onnx.py _rowcopy_dsp (the zero pad of GEMM_FP16's HMX operands): out (B, rows, cols) half = the top-left
# of each of in's B (R, C) half matrices, zero-filled; this thread's slice of the B * rows output rows, by unaligned HVX loads and
# stores (rows are only 2-byte aligned)
_ROWCOPY = """
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
static void __rowcopy(void* out, const void* in, int t, int nt, int B, int R, int C, int rows, int cols) {
  int total = B * rows, r0 = (int)((long)total * t / nt), r1 = (int)((long)total * (t + 1) / nt), n = C < cols ? C : cols;
  for (int i = r0; i < r1; i++) {
    int b = i / rows, r = i % rows, m = r < R ? n : 0, j = 0;
    const __fp16* s = (const __fp16*)in + ((long)b * R + r) * C;
    __fp16* d = (__fp16*)out + (long)i * cols;
    for (; j + 64 <= m; j += 64) *(HVX_UVector*)(d + j) = *(const HVX_UVector*)(s + j);
    for (; j < m; j++) d[j] = s[j];
    for (; j + 64 <= cols; j += 64) *(HVX_UVector*)(d + j) = Q6_V_vzero();
    for (; j < cols; j++) d[j] = 0;
  }
}
"""
# the hand fp16 softmax of nn/onnx.py _softmax_h16_dsp (attention probabilities between two GEMM_FP16 HMX products): out (B, R2, C2)
# half, row r < M = softmax over in[b, r, :N] of in (B, R, C) half, zero past N and in rows from M; this thread's slice of the
# B * R2 output rows. exp in hf (qf16 arithmetic), offset to 2^7 at the row max, lanes below 2^-13 zeroed; the row sum in qf32.
# hexagon-sim, 2 x 70 x 900 rows of logits up to +-30: max abs error 1e-3 against fp32 on the same fp16 inputs
_SOFTMAX_H16 = """
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define __SM_H(q) Q6_Vhf_equals_Vqf16(q)
static inline HVX_Vector __sm_hsplat(float f) { union { __fp16 h; short s; } u; u.h = (__fp16)f; return Q6_Vh_vsplat_R(u.s); }
static void __softmax_h16(void* out, const void* in, int t, int nt, int B, int R, int C, int M, int N, int R2, int C2) {
  const HVX_Vector lo = __sm_hsplat(-13.f), dmin = __sm_hsplat(-20.f), l2e = __sm_hsplat(1.44269504f), seven = __sm_hsplat(7.f),
                   magic = Q6_Vh_vsplat_R(0x6600), c4 = __sm_hsplat(0.00961813f), c3 = __sm_hsplat(-0.0555041f),
                   c2 = __sm_hsplat(0.2402265f), c1 = __sm_hsplat(-0.6931472f), c0 = __sm_hsplat(1.f), one = Q6_Vh_vsplat_R(0x3C00),
                   k2m7 = __sm_hsplat(1.f / 128.f), zero = Q6_V_vzero();
  HVX_Vector buf[32];  /* one row, N <= 2048 */
  __attribute__((aligned(128))) float part[32];
  unsigned short* bu = (unsigned short*)buf;
  int total = B * R2, r0 = (int)((long)total * t / nt), r1 = (int)((long)total * (t + 1) / nt), nv = (N + 63) / 64;
  for (int i = r0; i < r1; i++) {
    int b = i / R2, r = i % R2, j = 0;
    unsigned short* d = (unsigned short*)out + (long)i * C2;
    if (r >= M) { for (; j < C2; j++) d[j] = 0; continue; }
    const unsigned short* s = (const unsigned short*)in + ((long)b * R + r) * C;
    for (; j + 64 <= N; j += 64) buf[j / 64] = *(const HVX_UVector*)(s + j);
    for (; j < nv * 64; j++) bu[j] = j < N ? s[j] : 0xF753;  /* -30000: finite, so x - max stays finite in hf */
    HVX_Vector m = buf[0];
    for (int k = 1; k < nv; k++) m = Q6_Vhf_vmax_VhfVhf(m, buf[k]);
    for (int sh = 64; sh >= 2; sh >>= 1) m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, sh));
    HVX_Vector a0 = zero, a1 = zero;
    for (int k = 0; k < nv; k++) {
      /* e = 2^((x - max) log2(e) + 7), lanes below 2^-13 zeroed (the pad lanes among them); 2^n by the 1536.0 magic number,
         2^-g (g = n - t) by a degree-4 polynomial, as test/external/dsp/hand/mcc/mb_hvx.h's mbv_hexp2_n */
      HVX_Vector x = __SM_H(Q6_Vqf16_vadd_VhfVhf(__SM_H(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vmax_VhfVhf(__SM_H(Q6_Vqf16_vsub_VhfVhf(buf[k], m)), dmin), l2e)), seven));
      HVX_VectorPred keep = Q6_Q_vcmp_gt_VhfVhf(x, lo);
      x = Q6_Vhf_vmax_VhfVhf(x, lo);
      HVX_Vector rr = __SM_H(Q6_Vqf16_vadd_VhfVhf(x, magic)), n = Q6_Vh_vsub_VhVh(rr, magic);
      HVX_Vector g = __SM_H(Q6_Vqf16_vsub_VhfVhf(__SM_H(Q6_Vqf16_vsub_VhfVhf(rr, magic)), x));
      HVX_Vector p = __SM_H(Q6_Vqf16_vadd_VhfVhf(__SM_H(Q6_Vqf16_vmpy_VhfVhf(g, c4)), c3));
      p = __SM_H(Q6_Vqf16_vadd_VhfVhf(__SM_H(Q6_Vqf16_vmpy_VhfVhf(p, g)), c2));
      p = __SM_H(Q6_Vqf16_vadd_VhfVhf(__SM_H(Q6_Vqf16_vmpy_VhfVhf(p, g)), c1));
      p = __SM_H(Q6_Vqf16_vadd_VhfVhf(__SM_H(Q6_Vqf16_vmpy_VhfVhf(p, g)), c0));
      HVX_Vector e = Q6_V_vmux_QVV(keep, Q6_Vh_vadd_VhVh(p, Q6_Vh_vasl_VhR(n, 10)), zero);
      buf[k] = e;
      HVX_VectorPair w = Q6_Wqf32_vmpy_VhfVhf(e, one);
      a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_lo_W(w)), a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_hi_W(w));
    }
    *(HVX_Vector*)part = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1));
    float sum = 0.f;
    for (int k = 0; k < 32; k++) sum += part[k];
    const HVX_Vector inv = __sm_hsplat(128.f / sum);  /* e <= 128 and sum >= 128: P = e * (128 / sum) / 128 stays normal */
    for (int k = 0; k < nv; k++) buf[k] = __SM_H(Q6_Vqf16_vmpy_VhfVhf(__SM_H(Q6_Vqf16_vmpy_VhfVhf(buf[k], inv)), k2m7));
    for (j = 0; j + 64 <= C2 && j < nv * 64; j += 64) *(HVX_UVector*)(d + j) = buf[j / 64];
    for (; j < C2; j++) d[j] = j < nv * 64 ? bu[j] : 0;
  }
}
"""
# the hand softmax over small groups of nn/onnx.py _softmax_grp_dsp (deformable attention's weights over 4 / 8 sampling points):
# generated, the group max and sum read the R floats of each group at stride R (scalar gathers on HVX) and the exp ran 8 lanes
# wide, one lane at a time (BEVFormer's encoder layer: ~13 ms). hexagon-sim: max abs error 6e-6 against fp64
_SOFTMAX_GRP = """
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef float __sg_f __attribute__((ext_vector_type(32)));
typedef int __sg_i __attribute__((ext_vector_type(32)));
static inline __sg_f __sg_mul(__sg_f a, __sg_f b) { __asm__("" : "+v"(a)); __asm__("" : "+v"(b)); return a * b; }
static inline __sg_f __sg_exp2(__sg_f x) {  /* ops_dsp.py's __tg_exp2_v */
  x = __builtin_elementwise_max(x, (__sg_f)(-126.0f));
  __sg_f r = x + 12582912.0f; __asm__("" : "+v"(r));
  __sg_i n = __builtin_bit_cast(__sg_i, r) - 0x4B400000;
  __sg_f f = x - (r - 12582912.0f), p = 0.000153592089f * f + 0.0013392627f;
  p = __sg_mul(p, f) + 0.00961838476f; p = __sg_mul(p, f) + 0.0555034727f; p = __sg_mul(p, f) + 0.240226448f;
  p = __sg_mul(p, f) + 0.693147182f; p = __sg_mul(p, f) + 1.0f; __asm__("" : "+v"(p));
  return __builtin_bit_cast(__sg_f, __builtin_bit_cast(__sg_i, p) + (n << 23));
}
static inline __sg_f __sg_recip(__sg_f x) {
  __sg_f y = __builtin_bit_cast(__sg_f, 0x7EF311C7 - __builtin_bit_cast(__sg_i, x));
  for (int k = 0; k < 3; k++) y = __sg_mul(y, 2.0f - __sg_mul(x, y));
  return y;
}
static inline float __sg_exp2_s(float x) {
  x = x < -126.0f ? -126.0f : x;
  float r = x + 12582912.0f; int n; __builtin_memcpy(&n, &r, 4); n -= 0x4B400000;
  float f = x - (r - 12582912.0f), p = 0.000153592089f;
  p = p * f + 0.0013392627f; p = p * f + 0.00961838476f; p = p * f + 0.0555034727f; p = p * f + 0.240226448f;
  p = p * f + 0.693147182f; p = p * f + 1.0f;
  int b; __builtin_memcpy(&b, &p, 4); b += n << 23; __builtin_memcpy(&p, &b, 4); return p;
}
/* out[g, :] = softmax(in[g, :]) for G groups of R = 2, 4 or 8 contiguous floats, this thread's slice of the blocks of 32 groups:
   the block's R vectors dealt (vdeal, log2 R levels) so that vector j holds one element of every group, the softmax lane-wise
   across them, shuffled back (vshuff). in / out 128-byte aligned; the groups past the last whole block scalar, on thread 0 */
static void __softmax_grp(float* out, const float* in, int t, int nt, int G, int R) {
  int nb = G / 32, b0 = (int)((long)nb * t / nt), b1 = (int)((long)nb * (t + 1) / nt), lv = R == 8 ? 3 : R == 4 ? 2 : 1;
  for (int b = b0; b < b1; b++) {
    HVX_Vector v[8], w[8];
    for (int k = 0; k < R; k++) v[k] = ((const HVX_Vector*)(in + (long)b * 32 * R))[k];
    for (int l = 0; l < lv; l++) {
      for (int i = 0; i < R / 2; i++) {
        HVX_VectorPair d = Q6_W_vdeal_VVR(v[2 * i + 1], v[2 * i], -4);
        w[i] = Q6_V_lo_W(d), w[R / 2 + i] = Q6_V_hi_W(d);
      }
      for (int k = 0; k < R; k++) v[k] = w[k];
    }
    __sg_f m = (__sg_f)v[0];
    for (int k = 1; k < R; k++) m = __builtin_elementwise_max(m, (__sg_f)v[k]);
    __sg_f s = (__sg_f)(0.0f);
    for (int k = 0; k < R; k++) { __sg_f e = __sg_exp2(__sg_mul((__sg_f)v[k] - m, (__sg_f)(1.44269504f))); v[k] = (HVX_Vector)e; s = s + e; }
    __sg_f inv = __sg_recip(s);
    for (int k = 0; k < R; k++) v[k] = (HVX_Vector)__sg_mul((__sg_f)v[k], inv);
    for (int l = 0; l < lv; l++) {
      for (int i = 0; i < R / 2; i++) {
        HVX_VectorPair d = Q6_W_vshuff_VVR(v[R / 2 + i], v[i], -4);
        w[2 * i] = Q6_V_lo_W(d), w[2 * i + 1] = Q6_V_hi_W(d);
      }
      for (int k = 0; k < R; k++) v[k] = w[k];
    }
    for (int k = 0; k < R; k++) ((HVX_Vector*)(out + (long)b * 32 * R))[k] = v[k];
  }
  if (t != 0) return;
  for (int g = nb * 32; g < G; g++) {
    const float* x = in + (long)g * R; float* y = out + (long)g * R, m = x[0], s = 0.f;
    for (int k = 1; k < R; k++) m = x[k] > m ? x[k] : m;
    for (int k = 0; k < R; k++) { y[k] = __sg_exp2_s((x[k] - m) * 1.44269504f); s += y[k]; }
    for (int k = 0; k < R; k++) y[k] /= s;
  }
}
"""
def _attn_helpers(hmx:bool) -> str:
  # nn/onnx.py _hmx_attn_dsp: the hand attention kernels (softmax(q k^T) v per head on the HMX, the softmax on its VTCM tiles);
  # the pool's softmax call gets attn_softmax.h only (a kernel mentioning the HMX runs under its lock, off the pool)
  d = pathlib.Path(__file__).resolve().parents[2] / "test" / "external" / "dsp" / "hand" / "attn"
  return (d / "attn_softmax.h").read_text() + ((d / "hmx_attn.h").read_text() if hmx else "")
def _q4_helpers() -> str:
  # nn/onnx.py _matmul_q4: the group-wise int4 HMX GEMM (test/external/dsp/hand/q4/hmx_q4.h, self-contained)
  return (pathlib.Path(__file__).resolve().parents[2] / "test" / "external" / "dsp" / "hand" / "q4" / "hmx_q4.h").read_text()
def _msda_helpers() -> str:
  hdr = pathlib.Path(__file__).resolve().parents[2] / "test" / "external" / "dsp" / "hand" / "msda" / "msda_kernel.h"
  return hdr.read_text() + _MSDA_CALL

# ***** HVX re-vectorization *****
# devectorizer2 splits every elementwise op into per-lane scalars and memory_coalescing only regroups the loads and
# stores (up to 128 lanes for DSP), so the ALU in between is rendered as `(int128){(a[0]+b[0]),(a[1]+b[1]),...}`, which
# LLVM lowers lane by lane (~10x the instructions of one vector add). This pass rebuilds vector ALU ops bottom-up:
# STACK(op(a_i, b_i) for i) -> op(STACK(a_i), STACK(b_i)); STACK(v[0], ..., v[n-1]) -> v. clang lowers ext_vector_type
# arithmetic straight to HVX under -mhvx. Compares/WHERE are left scalar: C vector compares yield same-width int masks,
# not _Bool vectors, so they'd need mask-dtype plumbing -- MAX (the common select) is native instead.
HVX_LANE_GATHER = getenv("HVX_LANE_GATHER", 1)
HVX_VEC_OPS = {Ops.ADD, Ops.SUB, Ops.MUL, Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR, Ops.NEG, Ops.MAX, Ops.CAST}
# with qfloat (v68+) EXP2 / RECIPROCAL / float FDIV are rendered as vector helpers (_qf_math_helpers) instead of being
# decomposed, so they re-vectorize too (added while QF_MATH is on, see _vec_ops)
_QF_VEC_OPS = {Ops.EXP2, Ops.RECIPROCAL, Ops.FDIV, Ops.SQRT, Ops.LOG2}

def _vec_ops() -> set: return HVX_VEC_OPS | _QF_VEC_OPS if QF_MATH else HVX_VEC_OPS
# HVX_REVEC_BITCAST=1: a same-width bitcast (float32 <-> int32 lanes) re-vectorizes too -- the generated MSDA's row index goes
# float -> int through the mantissa (MSDA_STAGE builds it as a vector table)
def _revec_bitcast() -> bool: return bool(getenv("HVX_REVEC_BITCAST", 1))
def _vec_bitcast(u:UOp) -> bool:
  return _revec_bitcast() and u.op is Ops.BITCAST and u.dtype.itemsize == u.src[0].dtype.itemsize == 4

def _lane(u:UOp) -> int|None:
  if u.op is Ops.CAST: u = u.src[0]
  return u.arg if u.op is Ops.CONST and isinstance(u.arg, int) else None

def _norm_add_col(col:tuple[UOp, ...]) -> tuple[UOp, ...]:
  # (HVX_REVEC_BITCAST) lanes x + c next to lanes where c = 0 folded away (a per-map offset of 0 for map 0): those as x + 0 too
  if not _revec_bitcast() or len(col) < 2 or col[0]._shape != (): return col
  def k(c:UOp) -> int|None:
    return None if c.op is not Ops.ADD else 1 if c.src[1].op is Ops.CONST else 0 if c.src[0].op is Ops.CONST else None
  ks = [k(c) for c in col]
  if all(x == 1 for x in ks) or all(x is None for x in ks) or col[0].dtype not in (dtypes.int32, dtypes.float32): return col
  # (the constant second in every lane: c + x too)
  return tuple(UOp(Ops.ADD, c.dtype, (c, c.const_like(0))) if x is None else c if x == 1 else c.replace(src=c.src[::-1]) for c, x in zip(col, ks))

def _vec_column_ok(col:tuple[UOp, ...], depth:int=0) -> bool:
  # a column (the j-th operand of every lane) can become one vector operand if it's a splat, constants, consecutive lanes
  # of one vector, or (recursively) the same vectorizable op in every lane. Anything else -- e.g. a per-lane mix of
  # compare/cast/mul -- stays a scalar constructor: LLVM's Hexagon backend crashes selecting some of those once they're
  # wrapped in a vector op ("Cannot select v2i32 = bitcast (V2Q ...)"), and there's nothing to gain vectorizing them.
  col = _norm_add_col(col)
  c0 = col[0]
  if c0._shape != () or depth > (96 if _CMP_SCOPE[0] else 32) or (c0.dtype == dtypes.bool and not _bool_lanes_ok(len(col))): return False
  if all(c is c0 for c in col) or all(c.op is Ops.CONST for c in col): return True
  # HVX_GATHER_MATH: scalar loads (a strided gather) and lanes of loaded vectors as one lane constructor, so the math over them is
  # vector code
  if _CMP_SCOPE[0] and all(c.op is Ops.LOAD or (c.op is Ops.INDEX and len(c.src) == 2 and c.src[0].op is Ops.LOAD and
                                                  c.src[0]._shape is not None and _lane(c.src[1]) is not None) for c in col): return True
  # (HVX_REVEC_BITCAST) a few distinct loaded scalars across the lanes (the temporal attention's per-map reference points under its maps x
  # taps x points lanes): one vector built from them
  if _revec_bitcast() and all(c.op is Ops.LOAD for c in col) and c0.dtype.itemsize == 4 and len(set(col)) <= 4: return True
  if c0.op is Ops.INDEX and len(c0.src) == 2 and c0.src[0]._shape is not None and len(c0.src[0]._shape) == 1:
    # consecutive lanes of one vector, or of several vectors one after another (a row loaded as two 64-byte halves):
    # the vector operand is then that lane constructor, which clang lowers to shuffles
    if any(c.op is not Ops.INDEX or len(c.src) != 2 or c.src[0]._shape is None or len(c.src[0]._shape) != 1 for c in col): return False
    lanes = [_lane(c.src[1]) for c in col]
    if None in lanes: return False
    # any constant lanes of up to 8 equal-width vectors (_lane_gather: rendered as shuffles)
    if HVX_LANE_GATHER and _lane_gather(col) is not None: return True
    if _CMP_SCOPE[0]: return True  # (HVX_GATHER_MATH) any constant lanes: a lane constructor
    return all(b is not a or lb == la + 1 for (a, la), (b, lb) in zip(((c.src[0], l) for c, l in zip(col, lanes)),
                                                                       ((c.src[0], l) for c, l in zip(col[1:], lanes[1:]))))
  # a select on one scalar condition in every lane (hvx_revectorize's splat WHERE) under other math: a RoPE's rotate-half on its
  # half index, x * cos + (h ? x1 : -x2) * sin, stayed 64 scalar lanes (Qwen3 q RoPE on the V68)
  if HVX_SPLAT_WHERE and getenv("HVX_SPLAT_WHERE_NESTED", 1) and c0.op is Ops.WHERE and \
      (_is32(c0.dtype) or c0.dtype in (dtypes.half, dtypes.int16)) and \
      all(c.op is Ops.WHERE and c._shape == () and c.dtype == c0.dtype and c.src[0] is c0.src[0] for c in col):
    return _vec_column_ok(tuple(c.src[1] for c in col), depth+1) and _vec_column_ok(tuple(c.src[2] for c in col), depth+1)
  if (c0.op in _vec_ops() or _cmp_vec_op(c0, len(col)) or _vec_bitcast(c0)) and \
     all(c.op is c0.op and c.dtype == c0.dtype and c.arg == c0.arg and len(c.src) == len(c0.src) for c in col):
    return all(_vec_column_ok(tuple(c.src[j] for c in col), depth+1) for j in range(len(c0.src)))
  return False

# pattern functions get a snapshot of their globals when the matcher is first built (deconstruct_function): module flags are
# read through a function so they stay live
def _hvx_qfloat() -> bool: return HVX_QFLOAT

def hvx_revectorize(x:UOp) -> UOp|None:
  srcs, n = _norm_add_col(x.src), len(x.src)
  if n < 2 or x.dtype == dtypes.void: return None
  # v65 has integer HVX only. Keeping float lanes in an ext_vector_type makes LLVM lower unsupported vector-float
  # arithmetic incorrectly (e.g. the openpilot stem 1x1 convolution); let it render scalar lane expressions instead.
  if _v65_hw() and dtypes.is_float(x.dtype): return None
  s0 = srcs[0]
  # STACK(v[0], v[1], ..., v[n-1]) of a length-n vector is v itself
  if s0.op is Ops.INDEX and len(s0.src) == 2 and s0.src[0]._shape == (n,) and \
     all(s.op is Ops.INDEX and len(s.src) == 2 and s.src[0] is s0.src[0] and _lane(s.src[1]) == i for i,s in enumerate(srcs)):
    return s0.src[0]
  # a select whose condition is one scalar in every lane (a concat's source by row) is one whole-vector select: scalar condition,
  # vector operands, no bool vector (per lane, a 2.3 MB concat ran at ~1 GB/s on the V69). In fp16 too: BEVFormer's encoder pads
  # its (1, 128) can-bus row to 64 rows for the HMX, lane by lane 0.68 ms on the V69
  if HVX_SPLAT_WHERE and s0.op is Ops.WHERE and s0._shape == () and (_is32(s0.dtype) or s0.dtype in (dtypes.half, dtypes.int16)) and \
      all(s.op is Ops.WHERE and s._shape == () and s.dtype == s0.dtype and s.src[0] is s0.src[0] for s in srcs) and \
      _vec_column_ok(tuple(s.src[1] for s in srcs)) and _vec_column_ok(tuple(s.src[2] for s in srcs)):
    return UOp(Ops.CUSTOMI, x.dtype, (s0.src[0], UOp.stack(*[s.src[1] for s in srcs]), UOp.stack(*[s.src[2] for s in srcs])),
               "({0}?{1}:{2})")
  if s0._shape != () or not ((s0.op in _vec_ops() and s0.dtype != dtypes.bool) or _cmp_vec_op(s0, n) or _vec_bitcast(s0)): return None
  # a splat of one scalar op (a per-sample weight broadcast over the channel lanes) stays that scalar op and one vsplat: as a
  # vector op it does the same work on splatted operands, and pulls the scalar compares / selects under it into vectors too
  # HVX_SPLAT_SCALAR=1: always, float too. The generated MSDA's per-tap bilinear weights (scalar math from loaded locations, splat
  # over the head's 32 channels) were qf32 vector chains on splats with ~230 vector spills per gated body: cross-attention
  # 16.5 -> 8.7 ms, temporal self-attention 11.3 -> 6.6 ms per encoder layer on the V69 (HAND_MSDA=0)
  if (_revec_cmp() or _splat_scalar_on()) and all(s is s0 for s in srcs): return None
  # a scalar float max renders as a statement expression; a vector one (qfloat targets) as HVX's native max (dsp_string)
  if s0.op is Ops.MAX and dtypes.is_float(s0.dtype) and not _hvx_qfloat(): return None
  if any(s.op is not s0.op or s.dtype != s0.dtype or s.arg != s0.arg or len(s.src) != len(s0.src) or s._shape != () for s in srcs): return None
  if not _vec_column_ok(srcs): return None
  return UOp(s0.op, s0.dtype, tuple(UOp.stack(*[s.src[j] for s in srcs]) for j in range(len(s0.src))), s0.arg)

# HVX_GATHER_MATH (heuristic.py upcasts such kernels' rows through gathers): a kernel whose lanes are stored strided (the reference-
# point update's 3 of 10 columns) has no vector store, so nothing above starts the re-vectorization -- devectorization leaves a
# GROUP of per-lane scalar STOREs. Their values become the lanes of one STACK, rebuilt into vector ops here with compares and
# selects included (clip, the splat selects of the masked loads; _CMP_SCOPE), each store a lane of it. The loads are lane
# constructors of scalar loads (_vec_column_ok)
def _lane_of_named(x:UOp) -> bool:
  # a lane of hvx_group_stores' named vector: INDEX(CUSTOM "{0}" of a vector value, lane)
  return x.op is Ops.INDEX and len(x.src) == 2 and (v:=x.src[0]).op is Ops.CUSTOM and v.arg == "{0}" and len(v.src) == 1
def _gather_stores(stores) -> dict[UOp, UOp]|None:
  # the stores' lanes (a scalar store's value, a vector store's STACK lanes) as one vector computation -> {store: new store}
  owners, lanes = [], []  # (a GROUP lists a vector store once per lane)
  for s in dict.fromkeys(stores):
    if s.op is not Ops.STORE or len(s.src) != 2 or not _is32((v:=s.src[1]).dtype): continue
    if v._shape == () and not _lane_of_named(v): owners.append((s, len(lanes), 0))
    elif v.op is Ops.STACK and v._shape is not None and len(v._shape) == 1 and all(x._shape == () and not _lane_of_named(x) for x in v.src):
      owners.append((s, len(lanes), len(v.src)))
    else: continue
    lanes += [v] if v._shape == () else list(v.src)
  if not 16 <= len(lanes) <= 128 or not _hvx_chunkable(len(lanes)) or len({l.dtype for l in lanes}) != 1: return None
  # (only the kernels heuristic.py upcast for it: transcendental-heavy lanes, not e.g. a transposing copy's stores)
  from tinygrad.codegen.opt import heuristic
  if sum(u.op in (Ops.EXP2, Ops.LOG2, Ops.RECIPROCAL, Ops.FDIV, Ops.SQRT) for u in lanes[0].toposort()) < heuristic.HVX_GATHER_MATH: return None
  _CMP_SCOPE[0] = True
  try:
    if not _vec_column_ok(vals:=tuple(lanes)): return None
    stack = graph_rewrite(UOp.stack(*vals), pm_hvx_revectorize, name="hvx gather math")
  finally: _CMP_SCOPE[0] = False
  # (a CUSTOM names the vector once -- an inlined form, like the splat select's CUSTOMI, would be repeated in every store; its
  # lane INDEX renders as v[i], see dsp_string; a vector store's lanes, consecutive, as one shuffle: _lane_slice)
  vec = UOp(Ops.CUSTOM, vals[0].dtype, (stack,), "{0}")
  def lane(i:int) -> UOp: return UOp(Ops.INDEX, vals[0].dtype, (vec, UOp.const(i, dtypes.int)))
  return {s: s.replace(src=(s.src[0], lane(i) if k == 0 else UOp.stack(*[lane(j) for j in range(i, i + k)]))) for s, i, k in owners}

def hvx_group_stores(g:UOp) -> UOp|None:
  if not _gather_math() or (new:=_gather_stores(g.src)) is None: return None
  return g.replace(src=tuple(new.get(s, s) for s in g.src))

def hvx_end_store(e:UOp) -> UOp|None:
  # a kernel with one (vector) store has no GROUP: its END holds the store
  if not _gather_math() or (new:=_gather_stores(e.src[:1])) is None: return None
  return e.replace(src=(new[e.src[0]], *e.src[1:]))

pm_hvx_revectorize = PatternMatcher([(UPat(Ops.STACK, name="x"), hvx_revectorize), (UPat(Ops.GROUP, name="g"), hvx_group_stores),
                                     (UPat(Ops.END, src=(UPat(Ops.STORE),), allow_any_len=True, name="e"), hvx_end_store)])

# HMX=1 adds the V69 HMX (fp16) tensor core in front of the HVX vrmpy ones
def _dsp_tcs(): return (tc.hexagon_hmx + tc.hexagon_hmx_i8 if getenv("HMX") else []) + tc.hexagon_v65

# HMX (V69 matrix unit) tile op for the hexagon_hmx TensorCore: D = rne_fp16(C + A.B), all three 32x32 fp16 tiles in the HMX
# layout IDX(i,j) = 64*(i/2)+2*j+i%2 (the TC's swizzles make tinygrad's fragments exactly that order). C is folded into the
# same accumulation as a second K block against an identity weight tile, so one load pair + one store does the whole op.
# Preconditions are the runtime's (scripts/android/hmx_gemm/hmx_runtime.h in onnxsim): HMX power vote, VTCM + HMX context,
# HVX + HMX lock on this thread, __hmx_vtcm pointing at >= 16 KB of that VTCM inside one 256 KB window, 2 KB aligned, and
# __hmx_gen bumped (nonzero) on every (re)acquire so the tile op re-initializes its identity tile and bias table there.
# -DHMX_REF builds a scalar reference of the same op on the same layout instead (for qemu, which can't run HMX).
_HMX_REF_CONV = r"""/* bit-level fp16 <-> double (the freestanding qemu link has no __extendhfsf2/__truncdfhf2) */
static inline double __hmx_h2d(unsigned short h) {
  int e = (h >> 10) & 31, f = h & 1023; double v = e ? (double)(f | 1024) : (double)f;
  for (int i = 0; i < (e ? e : 1); i++) v *= 2.0;
  v /= 33554432.0;  /* 2^25 = 2^(15 + 10) */
  return (h & 0x8000) ? -v : v;
}
static inline unsigned short __hmx_d2h(double x) {  /* round to nearest even, saturate to inf */
  unsigned short sgn = x < 0 ? 0x8000 : 0; if (x < 0) x = -x;
  if (x >= 65520.0) return sgn | 0x7c00;
  int e = 15; double m = x;
  if (m >= 2048.0 / 1024.0 * 1.0) { while (m >= 2.0 && e < 30) { m /= 2.0; e++; } } else { while (m < 1.0 && e > 1) { m *= 2.0; e--; } }
  if (m < 1.0) e = 0;  /* subnormal: m = x / 2^-14 */
  double q = m * 1024.0; long r = (long)q; double fr = q - (double)r;
  if (fr > 0.5 || (fr == 0.5 && (r & 1))) r++;
  if (e == 0) return sgn | (unsigned short)r;  /* r == 1024 rounds up into the smallest normal, same bits */
  if (r == 2048) { r = 1024; e++; if (e >= 31) return sgn | 0x7c00; }
  return sgn | (unsigned short)((e << 10) | (r - 1024));
}
"""
def _hmx_wmma_helper(name:str, vt:str) -> str:
  return f"""#ifndef HMX_IDX
#define HMX_IDX(i, j) (64 * ((i) / 2) + 2 * (j) + ((i) % 2))
#endif
#ifdef HMX_REF
{_HMX_REF_CONV}static inline {vt} __{name}({vt} a, {vt} b, {vt} c) {{
  unsigned short A[1024], B[1024], C[1024], D[1024];
  __builtin_memcpy(A, &a, 2048); __builtin_memcpy(B, &b, 2048); __builtin_memcpy(C, &c, 2048);
  for (int m = 0; m < 32; m++) for (int n = 0; n < 32; n++) {{
    double s = __hmx_h2d(C[HMX_IDX(m, n)]);
    for (int k = 0; k < 32; k++) s += __hmx_h2d(A[HMX_IDX(m, k)]) * __hmx_h2d(B[HMX_IDX(k, n)]);
    D[HMX_IDX(m, n)] = __hmx_d2h(s);
  }}
  {vt} d; __builtin_memcpy(&d, D, 2048); return d;
}}
#else
extern unsigned char* __hmx_vtcm;
extern unsigned int __hmx_gen;  /* bumped by the runtime whenever __hmx_vtcm is (re)acquired */
static inline {vt} __{name}({vt} a, {vt} b, {vt} c) {{
  unsigned short* v = (unsigned short*)__hmx_vtcm;  /* act [C, A] | weight [I, B] | out | table */
  static unsigned int init = 0;
  if (init != __hmx_gen) {{
    for (int i = 0; i < 1024; i++) v[2048 + i] = 0;
    for (int k = 0; k < 32; k++) v[2048 + HMX_IDX(k, k)] = 0x3c00;  /* fp16 1.0 */
    for (int j = 0; j < 64; j++) ((unsigned int*)(v + 5120))[j] = 0;  /* zero bias */
    init = __hmx_gen;
  }}
  *({vt}*)v = c; *({vt}*)(v + 1024) = a; *({vt}*)(v + 3072) = b;  /* plain vector stores (no libc memcpy on the skel) */
  __asm__ volatile("bias = mxmem(%0)" :: "r"(v + 5120) : "memory");
  __asm__ volatile("{{ activation.hf = mxmem(%0,%1):deep\\n weight.hf = mxmem(%2,%3) }}" :: "r"(v), "r"(4095), "r"(v + 2048), "r"(4095) : "memory");
  __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(v + 4096), "r"(0) : "memory");
  return *({vt}*)(v + 4096);
}}
#endif"""

# int8 ":cm" tile op (hexagon_hmx_i8): D = C + A.B exact in int32, A u8 64x32 row-major, B s8 32x32 in the W layout, C/D
# int32 64x32 row-major. The plain (non-HMX_ACC) hardware op: four byte-plane stores of the exact accumulator (scales 1,
# 2^-8, 2^-16, 2^-24 in the 64-bit column table, the non-saturating :cm.ub store wraps), HVX byte->word interleave, + C.
def _hmx_i8_wmma_helper(name:str, vt_a:str, vt_b:str, vt_c:str) -> str:
  return f"""#pragma clang diagnostic ignored "-Wunused-variable"
#ifdef HMX_REF
static inline {vt_c} __{name}({vt_a} a, {vt_b} b, {vt_c} c) {{
  unsigned char A[2048]; signed char B[1024]; int C[2048];
  __builtin_memcpy(A, &a, 2048); __builtin_memcpy(B, &b, 1024); __builtin_memcpy(C, &c, 8192);
  for (int m = 0; m < 64; m++) for (int n = 0; n < 32; n++) {{
    int s = C[32 * m + n];
    for (int k = 0; k < 32; k++) s += (int)A[32 * m + k] * (int)B[128 * (k / 4) + 4 * n + k % 4];
    C[32 * m + n] = s;
  }}
  {vt_c} d; __builtin_memcpy(&d, C, 8192); return d;
}}
#else
extern unsigned char* __hmx_vtcm;
static inline {vt_c} __{name}({vt_a} a, {vt_b} b, {vt_c} c) {{
  unsigned char* v = __hmx_vtcm;  /* act @0 | weight @2K | table x4 @4K (256-byte aligned, 64-bit words) | planes @8K */
  unsigned int* t = (unsigned int*)(v + 4096);
  static const unsigned short sc[4] = {{0x6000, 0x4000, 0x2000, 0x0800}};
  for (int p = 0; p < 4; p++) for (int j = 0; j < 32; j++) {{ t[64 * p + j] = sc[p]; t[64 * p + 32 + j] = 0; }}
  *({vt_a}*)v = a; *({vt_b}*)(v + 2048) = b;
  __asm__ volatile("{{{{ activation.ub = mxmem(%0,%1):cm\\n weight.b = mxmem(%2,%3) }}}}" :: "r"(v), "r"(0x7ff), "r"(v + 2048), "r"(0x3ff) : "memory");
  for (int p = 0; p < 4; p++) {{
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(t + 64 * p) : "memory");
    if (p < 3) __asm__ volatile("mxmem(%0,%1):after:retain:cm.ub = acc" :: "r"(v + 8192 + 2048 * p), "r"(0) : "memory");
    else __asm__ volatile("mxmem(%0,%1):after:cm.ub = acc" :: "r"(v + 8192 + 2048 * p), "r"(0) : "memory");
  }}
  const unsigned char* P = v + 8192;
  int D[2048] __attribute__((aligned(128)));
  for (int i = 0; i < 2048; i++) D[i] = (int)((unsigned)P[i] | (unsigned)P[2048 + i] << 8 | (unsigned)P[4096 + i] << 16 | (unsigned)P[6144 + i] << 24);
  return *({vt_c}*)D + c;
}}
#endif"""


# ---- HMX_ACC (default with HMX=1): accumulator kept inside HMX across the reduce loop ----
# The hexagon_hmx WMMA as tinygrad lowers it passes 2 KB tiles by value and round-trips the fp16 accumulator through a
# register array every K block. _hmx_acc_rewrite turns the linearized kernel into what the hand kernel does instead:
#   before the reduce loop   __hmx_begin();                  (bias table, clear state)
#   each K block             pack A, B rows into VTCM (one 128-byte halfword interleave per row pair) + one load pair
#   after the reduce loop    __hmx_out(dst...)               (one :after.hf store, then HVX loads/shuffles into the acc array)
# so each output tile is rounded to fp16 once (exact accumulation, like hmx_block.h) and nothing 2 KB-sized lives on the stack.
# VTCM tile cache slots (2 KB each) for A and B. HMX_VTCM_KB=256 (default): 16 KB + 116 * 2 KB, one 256 KB window. Larger
# (the runtime must then give that much VTCM, 256 KB aligned): A from 64 KB, a multiple of 128 slots, then 128 B slots, and
# every K panel at a stride of _hmx_stride(kt) slots -- no load pair (<= 32 tiles) crosses a 256 KB window (a PD fault), so
# whole weight matrices (fc2: 16 x 64 tiles) stay packed across a call instead of being repacked per output tile
HMX_VTCM_KB = getenv("HMX_VTCM_KB", 256)
HMX_PF_A_ROWS = getenv("HMX_PF_A_ROWS", 1)
_HMX_AO = 65536  # activation staging, ahead of the operand pool in VTCM
# _HMX_CB (128 slots of 2 KB) is reserved out of the same VTCM as the A region, and the whole
# grant is shared rather than half of it: at the phone's 4 MB the old half-pool left 192 KB
# accounted for by nothing.
_HMX_CA, _HMX_CB = ((HMX_VTCM_KB - _HMX_AO // 1024 - 32 - 256) // 2, 128) if HMX_VTCM_KB > 320 else (76, 40)
def _hmx_stride(kt:int) -> int:
  # slots per K panel: a power of two (<= 32 tiles) or a multiple of 32, so from a 32-slot aligned base no 32-tile load pair
  # crosses a 128-slot (256 KB) window; the default layout packs panels densely (it is one window)
  if HMX_VTCM_KB <= 256: return kt
  return 1 << (kt - 1).bit_length() if kt <= 32 else round_up(kt, 32)
_HMX_ACC_HELPERS = r"""#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
typedef __fp16 __hmx_h32 __attribute__((ext_vector_type(32)));
typedef __fp16 __hmx_h64 __attribute__((aligned(128),ext_vector_type(64)));
typedef __fp16 __hmx_h128 __attribute__((aligned(128),ext_vector_type(128)));
typedef int __hmx_v __attribute__((vector_size(128)));
typedef int __hmx_vp __attribute__((vector_size(256)));
#ifdef HMX_REF
/* rows r0, r1 (32 fp16 each, 64-byte aligned) -> dst[2j + i] = row_i[j] (one HMX row pair) */
static inline void __hmx_pack2(__fp16* dst, const __fp16* r0, const __fp16* r1) {
  for (int j = 0; j < 32; j++) { dst[2 * j] = r0[j]; dst[2 * j + 1] = r1[j]; }
}
/* rows r0, r1 of two horizontally adjacent tiles (64 fp16 each, 128-byte aligned) -> both tiles' row pair */
static inline void __hmx_pack2x2(__fp16* d0, __fp16* d1, const __fp16* r0, const __fp16* r1) {
  for (int j = 0; j < 32; j++) { d0[2*j] = r0[j]; d0[2*j+1] = r1[j]; d1[2*j] = r0[32+j]; d1[2*j+1] = r1[32+j]; }
}
static inline void __hmx_pack2x2_blk(__fp16* d0, __fp16* d1, const __fp16* r0, const __fp16* r1) {
  for (int q = 0; q < 16; q++) __hmx_pack2x2(d0 + 64 * q, d1 + 64 * q, r0 + 2 * q * (r1 - r0), r0 + (2 * q + 1) * (r1 - r0));
}
#else
/* one halfword vshuff of two full 128-byte rows gives the row pair of both tiles (low half: tile n, high half: n+1) */
static inline void __hmx_pack2x2(__fp16* d0, __fp16* d1, const __fp16* r0, const __fp16* r1) {
  __hmx_vp p = __builtin_HEXAGON_V6_vshuffvdd_128B(*(const __hmx_v*)r1, *(const __hmx_v*)r0, -2);
  *(__hmx_v*)d0 = __builtin_HEXAGON_V6_lo_128B(p);
  *(__hmx_v*)d1 = __builtin_HEXAGON_V6_hi_128B(p);
}
/* one K block (32 rows at a constant row stride from r0) of two adjacent tiles: loads issued in batches of 8 rows before the
 * shuffles and VTCM stores (as 16 separate __hmx_pack2x2 calls the stores may alias the next rows' loads, so every load
 * waits for the previous store) */
static inline void __hmx_pack2x2_blk(__fp16* d0, __fp16* d1, const __fp16* r0, const __fp16* r1) {
  const char* p = (const char*)r0;
  int st = (int)((const char*)r1 - (const char*)r0);
  for (int q0 = 0; q0 < 16; q0 += 4) {
    __hmx_v x0 = *(const __hmx_v*)(p + (2*q0+0) * st), x1 = *(const __hmx_v*)(p + (2*q0+1) * st);
    __hmx_v x2 = *(const __hmx_v*)(p + (2*q0+2) * st), x3 = *(const __hmx_v*)(p + (2*q0+3) * st);
    __hmx_v x4 = *(const __hmx_v*)(p + (2*q0+4) * st), x5 = *(const __hmx_v*)(p + (2*q0+5) * st);
    __hmx_v x6 = *(const __hmx_v*)(p + (2*q0+6) * st), x7 = *(const __hmx_v*)(p + (2*q0+7) * st);
    __hmx_vp a = __builtin_HEXAGON_V6_vshuffvdd_128B(x1, x0, -2), b = __builtin_HEXAGON_V6_vshuffvdd_128B(x3, x2, -2);
    __hmx_vp c = __builtin_HEXAGON_V6_vshuffvdd_128B(x5, x4, -2), d = __builtin_HEXAGON_V6_vshuffvdd_128B(x7, x6, -2);
    __hmx_v* o0 = (__hmx_v*)(d0 + 64 * q0);
    __hmx_v* o1 = (__hmx_v*)(d1 + 64 * q0);
    o0[0] = __builtin_HEXAGON_V6_lo_128B(a); o1[0] = __builtin_HEXAGON_V6_hi_128B(a);
    o0[1] = __builtin_HEXAGON_V6_lo_128B(b); o1[1] = __builtin_HEXAGON_V6_hi_128B(b);
    o0[2] = __builtin_HEXAGON_V6_lo_128B(c); o1[2] = __builtin_HEXAGON_V6_hi_128B(c);
    o0[3] = __builtin_HEXAGON_V6_lo_128B(d); o1[3] = __builtin_HEXAGON_V6_hi_128B(d);
  }
}
/* the same with HVX: an aligned 128-byte load never leaves the row's 128-byte block (rows are 64-byte aligned), vror brings
 * the row to the low half, one halfword vshuff interleaves the pair */
static inline void __hmx_pack2(__fp16* dst, const __fp16* r0, const __fp16* r1) {
  __hmx_v a = __builtin_HEXAGON_V6_vror_128B(*(const __hmx_v*)((unsigned)r0 & ~127u), (int)(unsigned)r0);
  __hmx_v b = __builtin_HEXAGON_V6_vror_128B(*(const __hmx_v*)((unsigned)r1 & ~127u), (int)(unsigned)r1);
  *(__hmx_v*)dst = __builtin_HEXAGON_V6_lo_128B(__builtin_HEXAGON_V6_vshuffvdd_128B(b, a, -2));
}
#endif
#ifndef HMX_IDX
#define HMX_IDX(i, j) (64 * ((i) / 2) + 2 * (j) + ((i) % 2))
#endif
#ifdef HMX_REF
#ifndef __HMX_CONV
#define __HMX_CONV
""" + _HMX_REF_CONV + r"""#endif
@RQSTUB@
static __fp16 __hmx_ra[2][1024] __attribute__((aligned(128))), __hmx_rb[2][1024] __attribute__((aligned(128)));
static __fp16 __hmx_ro[1024] __attribute__((aligned(128)));
static double __hmx_racc[1024];
static int __hmx_t;
static inline __fp16* __hmx_sa(void) { return __hmx_ra[__hmx_t]; }
static inline __fp16* __hmx_sb(void) { return __hmx_rb[__hmx_t]; }
#define __HMX_CA @CA@
#define __HMX_CB @CB@
static __fp16 __hmx_rca[__HMX_CA + __HMX_CB][1024] __attribute__((aligned(128)));  /* one pool, B after A (as in VTCM) */
static inline __fp16* __hmx_ca(int i) { return __hmx_rca[i]; }
static inline __fp16* __hmx_cb(int i) { return __hmx_rca[__HMX_CA + i]; }
static inline void __hmx_begin(void) { for (int i = 0; i < 1024; i++) __hmx_racc[i] = 0.0; }
static inline void __hmx_mac(__fp16* a, __fp16* b) {
  const unsigned short *A = (const unsigned short*)a, *B = (const unsigned short*)b;
  for (int m = 0; m < 32; m++) for (int n = 0; n < 32; n++) {
    double s = 0.0;
    for (int k = 0; k < 32; k++) s += __hmx_h2d(A[HMX_IDX(m, k)]) * __hmx_h2d(B[HMX_IDX(k, n)]);
    __hmx_racc[HMX_IDX(m, n)] += s;
  }
  __hmx_t ^= 1;
}
static inline void __hmx_mac_span(__fp16* a, __fp16* b, int kt) {
  for (int k = 0; k < kt; k++) { __hmx_mac(a + 1024 * k, b + 1024 * k); }
}
static inline __fp16* __hmx_store(void) {
  unsigned short* o = (unsigned short*)__hmx_ro;
  for (int i = 0; i < 1024; i++) { o[i] = __hmx_d2h(__hmx_racc[i]); __hmx_racc[i] = 0.0; }
  return __hmx_ro;
}
static __fp16 __hmx_ro2[1024] __attribute__((aligned(128)));
static inline __fp16* __hmx_store2(void) {
  unsigned short* o = (unsigned short*)__hmx_ro2;
  for (int i = 0; i < 1024; i++) { o[i] = __hmx_d2h(__hmx_racc[i]); __hmx_racc[i] = 0.0; }
  return __hmx_ro2;
}
#else
extern unsigned char* __hmx_vtcm;
extern unsigned int __hmx_gen;
static int __hmx_t;
/* VTCM (2 KB aligned): A stage x2 @0, B stage x2 @4 KB, out @8 KB, bias table @10 KB */
static inline __fp16* __hmx_sa(void) { return (__fp16*)(__hmx_vtcm + 2048 * __hmx_t); }
static inline __fp16* __hmx_sb(void) { return (__fp16*)(__hmx_vtcm + 4096 + 2048 * __hmx_t); }
/* tile caches: A slots from @AO@ bytes, B slots after them (HMX_VTCM_KB: the runtime gives that much, 256 KB aligned) */
#define __HMX_CA @CA@
#define __HMX_CB @CB@
static inline __fp16* __hmx_ca(int i) { return (__fp16*)(__hmx_vtcm + @AO@ + 2048 * i); }
static inline __fp16* __hmx_cb(int i) { return (__fp16*)(__hmx_vtcm + @AO@ + 2048 * (__HMX_CA + i)); }
static inline void __hmx_begin(void) {
  static unsigned int init = 0;
  if (init != __hmx_gen) {
    for (int j = 0; j < 64; j++) ((unsigned int*)(__hmx_vtcm + 10240))[j] = 0;  /* zero bias */
    __asm__ volatile("bias = mxmem(%0)" :: "r"(__hmx_vtcm + 10240) : "memory");
    __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(__hmx_vtcm + 8192), "r"(0) : "memory");  /* clear the accumulator */
    init = __hmx_gen;
  }
}
static inline void __hmx_mac(__fp16* a, __fp16* b) {
  __asm__ volatile("{ activation.hf = mxmem(%0,%1):deep\n weight.hf = mxmem(%2,%3) }" :: "r"(a), "r"(2047), "r"(b), "r"(2047) : "memory");
  __hmx_t ^= 1;
}
static inline void __hmx_mac_span(__fp16* a, __fp16* b, int kt) {  /* kt consecutive K tiles, <= 32 per load pair */
  for (int k0 = 0; k0 < kt; k0 += 32) {
    int n = kt - k0 < 32 ? kt - k0 : 32;
    __asm__ volatile("{ activation.hf = mxmem(%0,%1):deep\n weight.hf = mxmem(%2,%3) }" :: "r"(a + 1024 * k0), "r"(n * 2048 - 1),
                     "r"(b + 1024 * k0), "r"(n * 2048 - 1) : "memory");
  }
}
static inline __fp16* __hmx_store(void) {
  __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(__hmx_vtcm + 8192), "r"(0) : "memory");
  return (__fp16*)(__hmx_vtcm + 8192);
}
/* the second output tile of a horizontal pair (VTCM @12 KB, free between the bias table and the tile caches) */
static inline __fp16* __hmx_store2(void) {
  __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(__hmx_vtcm + 12288), "r"(0) : "memory");
  return (__fp16*)(__hmx_vtcm + 12288);
}
#endif
/* output tile row pair q (IDX layout: rows 2q, 2q+1 interleaved) -> two 32-element rows at 64-byte aligned pointers */
#ifdef HMX_REF
static inline void __hmx_out2(__fp16* d0, __fp16* d1, const __fp16* o) {
  for (int j = 0; j < 32; j++) { d0[j] = o[2 * j]; d1[j] = o[2 * j + 1]; }
}
static inline void __hmx_deal2(__fp16* d, const __fp16* o) {
  for (int q = 0; q < 2; q++) __hmx_out2(d + 64 * q, d + 64 * q + 32, o + 64 * q);
}
/* row pair q of two horizontally adjacent output tiles (o0: columns 0..31, o1: 32..63) -> two full 64-element rows */
static inline void __hmx_outp(__fp16* d0, __fp16* d1, const __fp16* o0, const __fp16* o1) {
  for (int j = 0; j < 32; j++) { d0[j] = o0[2*j]; d1[j] = o0[2*j+1]; d0[32+j] = o1[2*j]; d1[32+j] = o1[2*j+1]; }
}
#else
static inline void __hmx_store64(__fp16* d, __hmx_v v) {  /* v's low 64 bytes -> d (64-byte aligned): byte-predicated vmem store
                                                             (no read of the destination block; the clang predicate builtins
                                                             assert in this toolchain, so the predicate is set in asm) */
  unsigned base = (unsigned)d & ~127u;
  if ((unsigned)d & 64u) {
    v = __builtin_HEXAGON_V6_vror_128B(v, 64);
    __asm__ volatile("q0 = vsetq(%2)\n if (!q0) vmem(%0+#0) = %1" :: "r"(base), "v"(v), "r"(64) : "q0", "memory");
  } else {
    __asm__ volatile("q0 = vsetq(%2)\n if (q0) vmem(%0+#0) = %1" :: "r"(base), "v"(v), "r"(64) : "q0", "memory");
  }
}
static inline void __hmx_out2(__fp16* d0, __fp16* d1, const __fp16* o) {
  __hmx_v v = __builtin_HEXAGON_V6_vdealh_128B(*(const __hmx_v*)o);  /* even halfwords (row 2q) low, odd (row 2q+1) high */
  __hmx_store64(d0, v);
  __hmx_store64(d1, __builtin_HEXAGON_V6_vror_128B(v, 64));
}
/* row pair q of two horizontally adjacent output tiles -> two full, 128-byte aligned 64-element rows: one vdealh per tile,
 * vmux/vror to combine the halves (the hand kernel's hmx_unpack2), plain aligned stores (no predicate, no half lines) */
static inline void __hmx_outp(__fp16* d0, __fp16* d1, const __fp16* o0, const __fp16* o1) {
  /* one halfword deal of the two tiles' row-pair vectors: evens (row 2q of both tiles) low, odds (row 2q+1) high */
  __hmx_vp w = __builtin_HEXAGON_V6_vdealvdd_128B(*(const __hmx_v*)o1, *(const __hmx_v*)o0, -2);
  *(__hmx_v*)d0 = __builtin_HEXAGON_V6_lo_128B(w);
  *(__hmx_v*)d1 = __builtin_HEXAGON_V6_hi_128B(w);
}
/* output row pairs q, q+1 -> rows 2q..2q+3 in order into a 256-byte accumulator-array vector: one vdealh per register (as
 * a __builtin_shufflevector clang doesn't find that and builds it lane by lane through the stack). The stores are asm: as C
 * stores clang forwards the registers into the epilogue's 32-lane row loads and assembles every row lane by lane (vinsert) */
static inline void __hmx_deal2(__fp16* d, const __fp16* o) {
  __asm__ volatile("vmem(%0+#0) = %1" :: "r"(d), "v"(__builtin_HEXAGON_V6_vdealh_128B(((const __hmx_v*)o)[0])) : "memory");
  __asm__ volatile("vmem(%0+#0) = %1" :: "r"(d + 64), "v"(__builtin_HEXAGON_V6_vdealh_128B(((const __hmx_v*)o)[1])) : "memory");
}
#endif
/* deferred output (HMX_DEFER): a tile (pair) is stored to one of two VTCM slot pairs and converted to its rows (HVX) only after the
 * next tile's load pair is issued, so the conversion runs while the HMX computes instead of waiting on each store; the last
 * pending tile is converted by __hmx_flush() at the end of the call */
static int __hmx_ob, __hmx_pn;
static const __fp16 *__hmx_pp, *__hmx_pq;
static __fp16* __hmx_pr[32];
#ifdef HMX_REF
static __fp16 __hmx_rd[4][1024] __attribute__((aligned(128)));
static inline const __fp16* __hmx_store_d(int k) {
  const __fp16* o = __hmx_store();
  for (int i = 0; i < 1024; i++) __hmx_rd[2 * __hmx_ob + k][i] = o[i];
  return __hmx_rd[2 * __hmx_ob + k];
}
#else
static inline const __fp16* __hmx_store_d(int k) {  /* VTCM @8 KB / 12 KB (the plain stores' slots) or @16 KB / 20 KB */
  unsigned char* o = __hmx_vtcm + (__hmx_ob ? 16384 : 8192) + 4096 * k;
  __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(o), "r"(0) : "memory");
  return (const __fp16*)o;
}
#endif
static inline void __hmx_flush(void) {
#ifndef HMX_REF
  if (__hmx_pn == 2) {
    /* four row pairs at a time, their tile vectors loaded before any row is stored (one at a time, each store kept the next
       loads waiting: the conversion was ~0.2 us per tile pair, longer than the products it overlaps) */
    const __hmx_v *p = (const __hmx_v*)__hmx_pp, *q = (const __hmx_v*)__hmx_pq;
    for (int g = 0; g < 16; g += 4) {
      __hmx_v a0 = p[g], a1 = p[g + 1], a2 = p[g + 2], a3 = p[g + 3], b0 = q[g], b1 = q[g + 1], b2 = q[g + 2], b3 = q[g + 3];
      __fp16 *d[8];
      for (int i = 0; i < 8; i++) d[i] = __hmx_pr[2 * g + i];
      __hmx_vp w0 = __builtin_HEXAGON_V6_vdealvdd_128B(b0, a0, -2), w1 = __builtin_HEXAGON_V6_vdealvdd_128B(b1, a1, -2);
      __hmx_vp w2 = __builtin_HEXAGON_V6_vdealvdd_128B(b2, a2, -2), w3 = __builtin_HEXAGON_V6_vdealvdd_128B(b3, a3, -2);
      *(__hmx_v*)d[0] = __builtin_HEXAGON_V6_lo_128B(w0); *(__hmx_v*)d[1] = __builtin_HEXAGON_V6_hi_128B(w0);
      *(__hmx_v*)d[2] = __builtin_HEXAGON_V6_lo_128B(w1); *(__hmx_v*)d[3] = __builtin_HEXAGON_V6_hi_128B(w1);
      *(__hmx_v*)d[4] = __builtin_HEXAGON_V6_lo_128B(w2); *(__hmx_v*)d[5] = __builtin_HEXAGON_V6_hi_128B(w2);
      *(__hmx_v*)d[6] = __builtin_HEXAGON_V6_lo_128B(w3); *(__hmx_v*)d[7] = __builtin_HEXAGON_V6_hi_128B(w3);
    }
    __hmx_pn = 0;
    return;
  }
#endif
  if (__hmx_pn == 2) for (int q = 0; q < 16; q++) __hmx_outp(__hmx_pr[2 * q], __hmx_pr[2 * q + 1], __hmx_pp + 64 * q, __hmx_pq + 64 * q);
  else if (__hmx_pn == 1) for (int q = 0; q < 16; q++) __hmx_out2(__hmx_pr[2 * q], __hmx_pr[2 * q + 1], __hmx_pp + 64 * q);
  __hmx_pn = 0;
}
static inline void __hmx_pend(int n, const __fp16* p, const __fp16* q) { __hmx_pn = n; __hmx_pp = p; __hmx_pq = q; __hmx_ob ^= 1; }
/* raw-tile buffers (a fp16 PARAM with layout "hmx_tile", nn/onnx.py's attention S^T and P): tinygrad indexes them
 * as a row-major (rows, LD) matrix, the HMX kernels write and read them as raw tiles -- tile (row tile a, column tile b) at
 * (b * rows / 32 + a) * 1024, in the HMX's own layout (row pairs interleaved), so neither side converts. __hmx_rawb: the raw B
 * operand's base, set at the start of the call */
static __fp16* __hmx_rawb;
static inline void __hmx_tcopy(__fp16* d, const __fp16* s, int nt) {
  for (int i = 0; i < 16 * nt; i++) ((__hmx_v*)d)[i] = ((const __hmx_v*)s)[i];
}
#ifdef HMX_REF
static inline void __hmx_store_raw(__fp16* d) { const __fp16* o = __hmx_store(); for (int i = 0; i < 1024; i++) d[i] = o[i]; }
static inline void __hmx_store_rawv(__fp16* d, int vt) { (void)vt; __hmx_store_raw(d); }
static inline int __hmx_vt(const void* p, unsigned n) { (void)p; (void)n; return 0; }
static inline void __hmx_mac_span_raw(__fp16* a, __fp16* b, int kt) { __hmx_mac_span(a, b, kt); }
#else
extern unsigned int __hmx_vtcm_size __attribute__((weak));
static inline int __hmx_vt(const void* p, unsigned n) {  /* p .. p + n in the VTCM this run holds, 2 KB aligned */
  unsigned o = (unsigned)p - (unsigned)__hmx_vtcm;
  return &__hmx_vtcm_size != 0 && ((unsigned)p & 2047u) == 0 && o < __hmx_vtcm_size && n <= __hmx_vtcm_size - o;
}
/* a raw tile out of the accumulator: straight into a VTCM destination, else through the output slot */
static inline void __hmx_store_raw(__fp16* d) {
  if (__hmx_vt(d, 2048)) __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(d), "r"(0) : "memory");
  else __hmx_tcopy(d, __hmx_store(), 1);
}
/* the same with the VTCM test done once per call (vt, a local the kernel sets: a static was reloaded after every asm store) */
static inline void __hmx_store_rawv(__fp16* d, int vt) {
  if (vt) __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(d), "r"(0) : "memory");
  else __hmx_tcopy(d, __hmx_store(), 1);
}
/* kt K tiles: a from the tile cache, b raw tiles in a row -- read in place when in VTCM (load pairs split where either side
 * crosses a 256 KB window), else copied 32 at a time into the B slots */
static inline void __hmx_span_w(__fp16* a, __fp16* b, int kt) {
  for (int k0 = 0; k0 < kt;) {
    unsigned pa = (unsigned)(a + 1024 * k0), pb = (unsigned)(b + 1024 * k0);
    int n = kt - k0 < 32 ? kt - k0 : 32, na = (int)((((pa >> 18) + 1) << 18) - pa) / 2048, nb = (int)((((pb >> 18) + 1) << 18) - pb) / 2048;
    if (na < n) n = na;
    if (nb < n) n = nb;
    __asm__ volatile("{ activation.hf = mxmem(%0,%1):deep\n weight.hf = mxmem(%2,%3) }"
                     :: "r"(pa), "r"(n * 2048 - 1), "r"(pb), "r"(n * 2048 - 1) : "memory");
    k0 += n;
  }
}
static inline void __hmx_mac_span_raw(__fp16* a, __fp16* b, int kt) {
  if (__hmx_vt(b, 2048u * kt)) { __hmx_span_w(a, b, kt); return; }
  for (int k0 = 0; k0 < kt; k0 += 32) {
    int n = kt - k0 < 32 ? kt - k0 : 32;
    __hmx_tcopy(__hmx_cb(0), b + 1024 * k0, n);
    __hmx_span_w(a + 1024 * k0, __hmx_cb(0), n);
  }
}
#endif
/* packed tiles of read-only operands are memoized by their first row pointer (same pointer = same tile within one
 * kernel call); __hmx_call_start() invalidates at every call */
static const void* __hmx_tag_a[__HMX_CA];
static const void* __hmx_tag_b[__HMX_CB];
static unsigned char __hmx_rr_a[__HMX_CA], __hmx_rr_b[__HMX_CB];
/* L2-prefetch the next K block of a 32-row operand (32 rows x 64 bytes at the row stride of r0, r1) */
static inline void __hmx_prefetch_next(const __fp16* r0, const __fp16* r1) {
#ifndef HMX_REF
  unsigned stride = (unsigned)((const char*)r1 - (const char*)r0);
  if (stride < 65536u) __builtin_HEXAGON_Y4_l2fetch((void*)((const char*)r0 + 32 * stride), (stride << 16) | (64u << 8) | 32u);
#else
  (void)r0; (void)r1;
#endif
}
/* one l2fetch box: `height` rows of `width` bytes at `stride` (the 64-bit form: 16-bit fields, any panel in one box). One at a
 * time: an l2fetch issued while another is in flight replaces it -- row-by-row boxes fetched little more than the last row
 * (BEVFormer's 2528-row value projection, A from DDR: 0.5 -> 0.18 ms per call on the V69) */
static inline void __hmx_l2box(const void* p, unsigned stride, unsigned width, unsigned height) {
#ifndef HMX_REF
  if (stride >= 65536u || width >= 65536u || height >= 65536u || !height) return;
  __builtin_HEXAGON_Y5_l2fetch((void*)p, ((long long)stride << 32) | ((long long)width << 16) | height);
#else
  (void)p; (void)stride; (void)width; (void)height;
#endif
}
/* L2-prefetch a whole K panel of a 32-column operand: rows x 64 bytes at the row stride of r0, r1 (l2fetch height <= 255) */
static inline void __hmx_prefetch_panel(const __fp16* r0, const __fp16* r1, int rows) {
  __hmx_l2box(r0, (unsigned)((const char*)r1 - (const char*)r0), 64u, (unsigned)rows);
}
/* the same for a pair of adjacent 32-column tiles packed together: whole 128-byte row lines. `ahead`: also fetch the next
 * pair's panel (the next 128 bytes of every row), which then streams in while this pair packs (only when the row stride
 * leaves room for it, i.e. the operand is wider than this pair) */
static inline void __hmx_prefetch_panel2(const __fp16* r0, const __fp16* r1, int rows, int ahead) {
  unsigned stride = (unsigned)((const char*)r1 - (const char*)r0);
  int next = ahead && stride >= 256u;
  if (ahead == 2) { if (next) __hmx_l2box((const char*)r0 + 128, stride, 128u, (unsigned)rows); }  /* this pair's came as "next" */
  else __hmx_l2box(r0, stride, next ? 256u : 128u, (unsigned)rows);
}
/* L2-prefetch the K panel of a 32-row operand (A: 32 rows of K columns): each row's `bytes` contiguous bytes at the row stride
 * of r0, r1. __hmx_prefetch_panel is the 32-column (B) shape; used on A it fetched 32*kt rows -- far past the operand, which
 * faults the PD on the phone once that lands on an unmapped page. */
static inline void __hmx_prefetch_rows(const __fp16* r0, const __fp16* r1, int bytes) {
  __hmx_l2box(r0, (unsigned)((const char*)r1 - (const char*)r0), (unsigned)bytes, 32u);
}
static inline void __hmx_call_start(void) {
  __hmx_pn = 0;
  for (int i = 0; i < __HMX_CA; i++) { __hmx_tag_a[i] = 0; __hmx_rr_a[i] = 0; }
  for (int i = 0; i < __HMX_CB; i++) { __hmx_tag_b[i] = 0; __hmx_rr_b[i] = 0; }
}
/* returns the cached tile for key k, or 0 after claiming its slot (*slot = where to pack) */
/* set-associative on the K index: set k owns slots [k*ways, k*ways+ways); ways and k are known when the kernel is rendered
 * (ways = slots / K tiles), round-robin replacement */
static inline __fp16* __hmx_lookup(const void** tags, unsigned char* rr, __fp16* (*at)(int), const void* key, int k, int ways,
                                   __fp16** slot) {
  const void** t = tags + k * ways;
  for (int w = 0; w < ways; w++) if (t[w] == key) return at(k * ways + w);
  int v = rr[k]; rr[k] = (unsigned char)(v + 1 == ways ? 0 : v + 1);
  t[v] = key; *slot = at(k * ways + v); return 0;
}
/* ---- int8 ":cm" accumulator in HMX (hexagon_hmx_i8): A crouton = 64 rows x 32 bytes row-major, B block = W(k, n) at byte
 * 128*(k/4) + 4*n + k%4; the exact int32 tile comes out of four non-saturating byte-plane stores ---- */
typedef int __hmx_iv __attribute__((vector_size(128)));
#ifdef HMX_REF
static unsigned char __hmx_i8a[2][2048] __attribute__((aligned(128)));
static signed char __hmx_i8b[2][1024] __attribute__((aligned(128)));
static int __hmx_i8acc[2048] __attribute__((aligned(128))), __hmx_i8out[2048] __attribute__((aligned(128)));
static int __hmx_i8t;
static inline unsigned char* __hmx_i8sa(void) { return __hmx_i8a[__hmx_i8t]; }
static inline signed char* __hmx_i8sb(void) { return __hmx_i8b[__hmx_i8t]; }
static inline void __hmx_i8_begin(void) { for (int i = 0; i < 2048; i++) __hmx_i8acc[i] = 0; }
static inline void __hmx_i8_pack_a4(unsigned char* d, const unsigned char* r0, const unsigned char* r1, const unsigned char* r2, const unsigned char* r3) {
  for (int j = 0; j < 32; j++) { d[j] = r0[j]; d[32 + j] = r1[j]; d[64 + j] = r2[j]; d[96 + j] = r3[j]; }
}
static inline void __hmx_i8_copy_a(unsigned char* d, const unsigned char* src) { for (int i = 0; i < 2048; i++) d[i] = src[i]; }
static inline void __hmx_i8_pack_b4(signed char* d, const signed char* r0, const signed char* r1, const signed char* r2, const signed char* r3) {
  for (int n = 0; n < 32; n++) { d[4 * n] = r0[n]; d[4 * n + 1] = r1[n]; d[4 * n + 2] = r2[n]; d[4 * n + 3] = r3[n]; }
}
static inline void __hmx_i8_mac(const void* av, const void* bv) {
  const unsigned char* a = (const unsigned char*)av; const signed char* b = (const signed char*)bv;
  for (int m = 0; m < 64; m++) for (int n = 0; n < 32; n++) {
    int s = 0;
    for (int k = 0; k < 32; k++) s += (int)a[32 * m + k] * (int)b[128 * (k / 4) + 4 * n + k % 4];
    __hmx_i8acc[32 * m + n] += s;
  }
}
static inline const unsigned char* __hmx_i8_store(void) {
  for (int i = 0; i < 2048; i++) { __hmx_i8out[i] = __hmx_i8acc[i]; __hmx_i8acc[i] = 0; }
  return (const unsigned char*)__hmx_i8out;
}
static inline void __hmx_i8_addq(int* acc, const unsigned char* P, int q) {
  for (int i = 0; i < 128; i++) acc[i] += ((const int*)P)[128 * q + i];
}
static inline void __hmx_i8_pack_b4x4(signed char* d0, signed char* d1, signed char* d2, signed char* d3, const signed char* r0,
                                      const signed char* r1, const signed char* r2, const signed char* r3) {
  __hmx_i8_pack_b4(d0, r0, r1, r2, r3); __hmx_i8_pack_b4(d1, r0 + 32, r1 + 32, r2 + 32, r3 + 32);
  __hmx_i8_pack_b4(d2, r0 + 64, r1 + 64, r2 + 64, r3 + 64); __hmx_i8_pack_b4(d3, r0 + 96, r1 + 96, r2 + 96, r3 + 96);
}
static inline void __hmx_i8_pack_a4x4(unsigned char* d0, unsigned char* d1, unsigned char* d2, unsigned char* d3, const unsigned char* r0,
                                      const unsigned char* r1, const unsigned char* r2, const unsigned char* r3) {
  __hmx_i8_pack_a4(d0, r0, r1, r2, r3); __hmx_i8_pack_a4(d1, r0 + 32, r1 + 32, r2 + 32, r3 + 32);
  __hmx_i8_pack_a4(d2, r0 + 64, r1 + 64, r2 + 64, r3 + 64); __hmx_i8_pack_a4(d3, r0 + 96, r1 + 96, r2 + 96, r3 + 96);
}
static int __hmx_i8acc2[2048], __hmx_i8out2[2048];
static inline void __hmx_i8_mac2(const void* av, const void* bv) {
  const unsigned char* a = (const unsigned char*)av; const signed char* b = (const signed char*)bv;
  for (int m = 0; m < 64; m++) for (int n = 0; n < 32; n++) {
    int s0 = 0, s1 = 0;
    for (int k = 0; k < 32; k++) { s0 += (int)a[32 * m + k] * (int)b[128 * (k / 4) + 4 * n + k % 4]; s1 += (int)a[32 * m + k] * (int)b[1024 + 128 * (k / 4) + 4 * n + k % 4]; }
    __hmx_i8acc[32 * m + n] += s0; __hmx_i8acc2[32 * m + n] += s1;
  }
}
static inline const unsigned char* __hmx_i8_store2(unsigned char* P) {
  for (int i = 0; i < 2048; i++) { ((int*)P)[i] = __hmx_i8acc2[i]; __hmx_i8acc2[i] = 0; }
  return __hmx_i8_store();
}
#else
/* VTCM: A stage @0 (2 KB), B stage @2 KB (1 KB), plane tables @4 KB (4 x 256 B), byte planes @8 KB (8 KB); tile caches in
 * the fp16 path's slots (__hmx_ca / __hmx_cb, 2 KB each) from @AO */
static inline unsigned char* __hmx_i8sa(void) { return __hmx_vtcm; }
static inline signed char* __hmx_i8sb(void) { return (signed char*)(__hmx_vtcm + 2048); }
static inline void __hmx_i8_begin(void) {
  static unsigned int init = 0;
  if (init != __hmx_gen) {
    static const unsigned short sc[4] = {0x6000, 0x4000, 0x2000, 0x0800};  /* x1, /2^8, /2^16, /2^24 */
    for (int p = 0; p < 4; p++)
      for (int j = 0; j < 32; j++) { ((unsigned int*)(__hmx_vtcm + 4096))[64 * p + j] = sc[p]; ((unsigned int*)(__hmx_vtcm + 4096))[64 * p + 32 + j] = 0; }
    init = __hmx_gen;
  }
  __asm__ volatile("mxclracc" ::: "memory");
}
typedef int __hmx_vu __attribute__((vector_size(128), aligned(1)));
static inline __hmx_v __hmx_row32(const void* r) {
  /* the 32 bytes at r in lanes 0..31. A row inside its 128-byte line: the aligned line rotated. Otherwise (rows at 8-byte
   * steps, e.g. a stride-2 stem's overlapping windows) an unaligned load -- which reads up to 96 bytes past the row: the
   * runtime keeps 128 bytes of slack after every buffer */
  unsigned o = (unsigned)r & 127u;
  if (__builtin_expect(o <= 96u, 1)) return __builtin_HEXAGON_V6_vror_128B(*(const __hmx_v*)((unsigned)r & ~127u), (int)o);
  return (__hmx_v)*(const __hmx_vu*)r;
}
static inline void __hmx_i8_pack_a4(unsigned char* d, const unsigned char* r0, const unsigned char* r1, const unsigned char* r2, const unsigned char* r3) {
  __hmx_vp x = __builtin_HEXAGON_V6_vshuffvdd_128B(__hmx_row32(r1), __hmx_row32(r0), -32);
  __hmx_vp y = __builtin_HEXAGON_V6_vshuffvdd_128B(__hmx_row32(r3), __hmx_row32(r2), -32);
  *(__hmx_v*)d = __builtin_HEXAGON_V6_lo_128B(__builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_lo_128B(y), __builtin_HEXAGON_V6_lo_128B(x), -64));
}
static inline void __hmx_i8_pack_b4(signed char* d, const signed char* r0, const signed char* r1, const signed char* r2, const signed char* r3) {
  __hmx_vp x = __builtin_HEXAGON_V6_vshuffvdd_128B(__hmx_row32(r1), __hmx_row32(r0), -1);
  __hmx_vp y = __builtin_HEXAGON_V6_vshuffvdd_128B(__hmx_row32(r3), __hmx_row32(r2), -1);
  *(__hmx_v*)d = __builtin_HEXAGON_V6_lo_128B(__builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_lo_128B(y), __builtin_HEXAGON_V6_lo_128B(x), -2));
}
/* 64 activation rows that are one contiguous 2 KB (rows at a 32-byte stride: a 32-channel-block layout) -> the tile: 16
 * unaligned 128-byte loads, 16 aligned stores */
typedef int __hmx_i8vu __attribute__((vector_size(128), aligned(1)));
static inline void __hmx_i8_copy_a(unsigned char* d, const unsigned char* src) {
  for (int q = 0; q < 16; q++) ((__hmx_v*)d)[q] = (__hmx_v)((const __hmx_i8vu*)src)[q];
}
static inline void __hmx_i8_mac(const void* a, const void* b) {
  __asm__ volatile("{ activation.ub = mxmem(%0,%1):cm\n weight.b = mxmem(%2,%3) }" :: "r"(a), "r"(0x7ff), "r"(b), "r"(0x3ff) : "memory");
}
static inline const unsigned char* __hmx_i8_store(void) {  /* the exact int32 tile as four byte planes (VTCM @8 KB) */
  unsigned char* P = __hmx_vtcm + 8192;
  for (int p = 0; p < 4; p++) {
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(__hmx_vtcm + 4096 + 256 * p) : "memory");
    if (p < 3) __asm__ volatile("mxmem(%0,%1):after:retain:cm.ub = acc" :: "r"(P + 2048 * p), "r"(0) : "memory");
    else __asm__ volatile("mxmem(%0,%1):after:cm.ub = acc" :: "r"(P + 2048 * p), "r"(0) : "memory");
  }
  return P;
}
/* four rows (k..k+3, 128-byte aligned lines) of four horizontally adjacent 32-column tiles -> each tile's 128-byte W-layout
 * row group: byte interleave of the row pairs, then halfword interleave (d0..d3: tiles n..n+3) */
static inline void __hmx_i8_pack_b4x4(signed char* d0, signed char* d1, signed char* d2, signed char* d3, const signed char* r0,
                                      const signed char* r1, const signed char* r2, const signed char* r3) {
  __hmx_vp x = __builtin_HEXAGON_V6_vshuffvdd_128B(*(const __hmx_v*)r1, *(const __hmx_v*)r0, -1);
  __hmx_vp y = __builtin_HEXAGON_V6_vshuffvdd_128B(*(const __hmx_v*)r3, *(const __hmx_v*)r2, -1);
  __hmx_vp lo = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_lo_128B(y), __builtin_HEXAGON_V6_lo_128B(x), -2);
  __hmx_vp hi = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_hi_128B(y), __builtin_HEXAGON_V6_hi_128B(x), -2);
  *(__hmx_v*)d0 = __builtin_HEXAGON_V6_lo_128B(lo); *(__hmx_v*)d1 = __builtin_HEXAGON_V6_hi_128B(lo);
  *(__hmx_v*)d2 = __builtin_HEXAGON_V6_lo_128B(hi); *(__hmx_v*)d3 = __builtin_HEXAGON_V6_hi_128B(hi);
}
/* four rows (128-byte aligned lines, e.g. 4 NHWC pixels of 128 channels) -> the 128-byte row group of each of four activation
 * tiles (channel blocks 0..3): a 4x4 transpose of 32-byte blocks, two vshuff stages; each line is read once for four tiles */
static inline void __hmx_i8_pack_a4x4(unsigned char* d0, unsigned char* d1, unsigned char* d2, unsigned char* d3, const unsigned char* r0,
                                      const unsigned char* r1, const unsigned char* r2, const unsigned char* r3) {
  __hmx_vp x = __builtin_HEXAGON_V6_vshuffvdd_128B(*(const __hmx_v*)r1, *(const __hmx_v*)r0, -32);
  __hmx_vp y = __builtin_HEXAGON_V6_vshuffvdd_128B(*(const __hmx_v*)r3, *(const __hmx_v*)r2, -32);
  __hmx_vp lo = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_lo_128B(y), __builtin_HEXAGON_V6_lo_128B(x), -64);
  __hmx_vp hi = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_hi_128B(y), __builtin_HEXAGON_V6_hi_128B(x), -64);
  *(__hmx_v*)d0 = __builtin_HEXAGON_V6_lo_128B(lo); *(__hmx_v*)d1 = __builtin_HEXAGON_V6_hi_128B(lo);
  *(__hmx_v*)d2 = __builtin_HEXAGON_V6_lo_128B(hi); *(__hmx_v*)d3 = __builtin_HEXAGON_V6_hi_128B(hi);
}
/* weight :deep: 64 columns (b = [tile n | tile n+1], 2 KB) into both accumulators */
static inline void __hmx_i8_mac2(const void* a, const void* b) {
  __asm__ volatile("{ activation.ub = mxmem(%0,%1):cm\n weight.b = mxmem(%2,%3):deep }" :: "r"(a), "r"(0x7ff), "r"(b), "r"(0x7ff) : "memory");
}
/* both accumulators of a :deep pair as byte planes: the first (tile n) @8 KB, the second (n+1) at P */
static inline const unsigned char* __hmx_i8_store2(unsigned char* P) {  /* P: 8 KB of VTCM for the second tile's planes */
  const unsigned char* P0 = __hmx_i8_store();
  for (int p = 0; p < 4; p++) {
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(__hmx_vtcm + 4096 + 256 * p) : "memory");
    if (p < 3) __asm__ volatile("mxmem(%0,%1):after:retain:cm.ub = acc" :: "r"(P + 2048 * p), "r"(0) : "memory");
    else __asm__ volatile("mxmem(%0,%1):after:cm.ub = acc" :: "r"(P + 2048 * p), "r"(0) : "memory");
  }
  return P0;
}
/* acc (int32, 128-byte aligned) += tile rows 4q .. 4q+3 (128 ints) from the byte planes: one byte -> word interleave */
static inline void __hmx_i8_addq(int* acc, const unsigned char* P, int q) {
  const __hmx_v* v = (const __hmx_v*)P;
  __hmx_vp b01 = __builtin_HEXAGON_V6_vshuffvdd_128B(v[16 + q], v[q], -1), b23 = __builtin_HEXAGON_V6_vshuffvdd_128B(v[48 + q], v[32 + q], -1);
  __hmx_vp w0 = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_lo_128B(b23), __builtin_HEXAGON_V6_lo_128B(b01), -2);
  __hmx_vp w1 = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_hi_128B(b23), __builtin_HEXAGON_V6_hi_128B(b01), -2);
  __hmx_iv* a = (__hmx_iv*)acc;
  a[0] += (__hmx_iv)__builtin_HEXAGON_V6_lo_128B(w0); a[1] += (__hmx_iv)__builtin_HEXAGON_V6_hi_128B(w0);
  a[2] += (__hmx_iv)__builtin_HEXAGON_V6_lo_128B(w1); a[3] += (__hmx_iv)__builtin_HEXAGON_V6_hi_128B(w1);
}
#endif
/* ---- ORT-exact requantization of 32 int32 accumulators (QLinearConv / a QDQ Conv or MatMul after ORT's QDQ fusion):
 *   y = clamp(rne(fp32(fp32(a + b) * m)) + zy, lo, 255)
 * in integer HVX ops. V69 HVX has no IEEE fp32 (its sf encodings compute qf32 on the phone; hexagon-sim runs them as IEEE, so
 * the simulator can't catch that), so ORT's two fp32 roundings are emulated exactly: fp32(acc) = |acc| rounded to 24
 * significant bits (RNE), the 24 x 24-bit mantissa product with m's mantissa exact in two words, rounded to 24 bits (RNE),
 * then to an integer (RNE) at the combined exponent, saturated. m > 0, normal ---- */
typedef int __hmx_i32x32 __attribute__((ext_vector_type(32)));
typedef float __hmx_f32x32 __attribute__((ext_vector_type(32)));
#ifdef HMX_REF
static inline unsigned char __hmx_rq1s(int a, int b, float m, int zy, int lo) {
  volatile float f = (float)(a + b), v = f * m;
  float l = (float)(lo - zy), h = (float)(255 - zy), c = v < l ? l : v > h ? h : v;
  volatile float t = c + 12582912.0f;
  return (unsigned char)((int)(t - 12582912.0f) + zy);
}
static inline void __hmx_rq1(unsigned char* d, __hmx_i32x32 a, __hmx_i32x32 b, __hmx_f32x32 m, int zy, int lo) {
  for (int i = 0; i < 32; i++) d[i] = __hmx_rq1s(a[i], b[i], m[i], zy, lo);
}
static inline void __hmx_rq4(unsigned char* d0, unsigned char* d1, unsigned char* d2, unsigned char* d3, const int* acc,
                             __hmx_i32x32 b, __hmx_f32x32 m, int zy, int lo) {
  const __hmx_i32x32* a = (const __hmx_i32x32*)acc;
  __hmx_rq1(d0, a[0], b, m, zy, lo); __hmx_rq1(d1, a[1], b, m, zy, lo); __hmx_rq1(d2, a[2], b, m, zy, lo); __hmx_rq1(d3, a[3], b, m, zy, lo);
}
typedef unsigned int __hmx_u32x32 __attribute__((ext_vector_type(32)));
#define __hmx_rq4f(d0, d1, d2, d3, acc, b, m, zy, lo, fl) __hmx_rq4(d0, d1, d2, d3, acc, b, m, zy, lo)
#define __hmx_rq4x(d0, d1, d2, d3, acc, b, m, zy, lo) do {} while (0)
static inline int __hmx_rq_any(__hmx_u32x32 fl) { (void)fl; return 0; }
#else
typedef unsigned int __hmx_u32x32 __attribute__((ext_vector_type(32)));
static inline __hmx_u32x32 __hmx_bitlen(__hmx_u32x32 x) { return (__hmx_u32x32)32 - (__hmx_u32x32)__builtin_HEXAGON_V6_vcl0w_128B((__hmx_v)x); }
static inline __hmx_u32x32 __hmx_rne_shr(__hmx_u32x32 q, __hmx_u32x32 sh) {  /* rne(q / 2^sh), sh in [0, 31] */
  __hmx_u32x32 one = 1, r = q >> sh, rem = q & ((one << sh) - one), half = (one << sh) >> one;
  __hmx_i32x32 up = (sh > 0) & ((rem > half) | ((rem == half) & ((r & one) == one)));
  return r + ((__hmx_u32x32)up & one);
}
/* 32 int32 accumulators (+ bias) and m's fp32 bits -> 32 words y in [lo, 255]; out of line: only for rows with some
 * |acc| > 2^24 */
__attribute__((noinline)) static __hmx_v __hmx_rqw(__hmx_i32x32 acc, __hmx_u32x32 mbits, int zy, int lo) {
  __hmx_u32x32 one = 1, z = 0;
  __hmx_i32x32 neg = acc < 0;
  __hmx_u32x32 u = (__hmx_u32x32)(neg ? -acc : acc), na = __hmx_bitlen(u), sa = na > 24 ? na - 24 : z;
  __hmx_u32x32 ma = __hmx_rne_shr(u, sa), mm = (mbits & 0x7fffff) | 0x800000;           /* fp32(acc) = ma 2^sa, m = mm 2^em */
  __hmx_i32x32 em = (__hmx_i32x32)((mbits >> 23) & 255) - 150;
  __hmx_u32x32 al = ma & 0xfff, ah = ma >> 12, ml = mm & 0xfff, mh = mm >> 12;          /* ma * mm = hw 2^24 + lw, exact */
  __hmx_u32x32 t1 = ah * ml + al * mh, lf = al * ml + ((t1 & 0xfff) << 12);
  __hmx_u32x32 lw = lf & 0xffffff, hw = ah * mh + (t1 >> 12) + (lf >> 24);
  __hmx_u32x32 n = hw > z ? __hmx_bitlen(hw) + 24 : __hmx_bitlen(lw), sp = n > 24 ? n - 24 : z;   /* product -> 24 bits */
  __hmx_u32x32 q = (hw << (24 - sp)) | (lw >> sp), rem = lw & ((one << sp) - one), half = (one << sp) >> one;
  __hmx_i32x32 up = (sp > z) & ((rem > half) | ((rem == half) & ((q & one) == one)));
  __hmx_u32x32 pq = q + ((__hmx_u32x32)up & one);
  __hmx_i32x32 e = (__hmx_i32x32)sa + em + (__hmx_i32x32)sp;                               /* value = pq 2^e */
  __hmx_u32x32 left = (__hmx_u32x32)(e > 8 ? 9 : e), s = (__hmx_u32x32)(-e);
  __hmx_u32x32 yl = pq == z ? z : e > 8 ? (__hmx_u32x32)256 : pq > ((__hmx_u32x32)256 >> left) ? (__hmx_u32x32)256 : pq << left;
  __hmx_u32x32 yr = s >= 32 ? z : __hmx_rne_shr(pq, s & 31);
  __hmx_i32x32 y = (__hmx_i32x32)(e >= 0 ? yl : yr);
  y = neg ? -y : y;
  y = y < lo - zy ? lo - zy : y > 255 - zy ? 255 - zy : y;
  return (__hmx_v)(y + zy);
}
/* the common case, |acc| <= 2^24 (fp32(acc) exact), as fixed point: r = floor(|acc| 2^L * mm7 / 2^32) = floor(|v| 2^F) with
 * |acc| 2^L normalized below 2^31 and mm7 = m's 24-bit mantissa << 7, F = L + emf (emf = -em - 25); y = round half up of
 * r / 2^F. It differs from ORT only where |v| is within truncation (a unit of r) or ORT's double rounding (|v| 2^-24 <= 2^-16)
 * of a .5: those lanes set *flag and the caller redoes the rows with __hmx_rqw */
__attribute__((always_inline)) static inline __hmx_v __hmx_rqwf(__hmx_i32x32 acc, __hmx_u32x32 mm7, __hmx_i32x32 emf, int zy, int lo,
                                                                 __hmx_u32x32* flag) {
  __hmx_u32x32 one = 1, u = (__hmx_u32x32)__builtin_HEXAGON_V6_vabsw_128B((__hmx_v)acc);
  __hmx_u32x32 L = __builtin_elementwise_min((__hmx_u32x32)__builtin_HEXAGON_V6_vcl0w_128B((__hmx_v)u) - one, (__hmx_u32x32)30);
  __hmx_u32x32 a = u << L;
  __hmx_vp p = __builtin_HEXAGON_V6_vmpyowh_64_acc_128B(__builtin_HEXAGON_V6_vmpyewuh_64_128B((__hmx_v)a, (__hmx_v)mm7), (__hmx_v)a, (__hmx_v)mm7);
  __hmx_u32x32 r = (__hmx_u32x32)__builtin_HEXAGON_V6_hi_128B(p);
  __hmx_i32x32 F = (__hmx_i32x32)L + emf;
  __hmx_u32x32 Fc = (__hmx_u32x32)__builtin_elementwise_min(__builtin_elementwise_max(F, (__hmx_i32x32)1), (__hmx_i32x32)31);
  __hmx_u32x32 half = one << (Fc - one), y = (r + half) >> Fc;
  __hmx_u32x32 d = (__hmx_u32x32)__builtin_HEXAGON_V6_vabsw_128B((__hmx_v)((__hmx_i32x32)(r & ((one << Fc) - one)) - (__hmx_i32x32)half));
  __hmx_u32x32 win = (one << (__hmx_u32x32)__builtin_elementwise_max(F - 16, (__hmx_i32x32)0)) + 3;
  *flag |= (__hmx_u32x32)(d <= win) & (__hmx_u32x32)(F > 0);
  y = F <= 0 ? (__hmx_u32x32)256 : y;
  __hmx_i32x32 ys = acc < 0 ? -(__hmx_i32x32)y : (__hmx_i32x32)y;
  ys = __builtin_elementwise_min(__builtin_elementwise_max(ys, (__hmx_i32x32)(lo - zy)), (__hmx_i32x32)(255 - zy));
  return (__hmx_v)(ys + zy);
}
/* nonzero when some lane of x has |x| > 2^24 (x = OR of a ^ (a >> 31) over the rows) or a flag set (flags: 0 or -1) */
static inline int __hmx_any_big(__hmx_i32x32 x, __hmx_u32x32 flags) {
  __hmx_v v = __builtin_HEXAGON_V6_vor_128B(__builtin_HEXAGON_V6_vand_128B((__hmx_v)x, __builtin_HEXAGON_V6_lvsplatw_128B((int)0xff000000)), (__hmx_v)flags);
  for (int r = 64; r >= 4; r >>= 1) v = __builtin_HEXAGON_V6_vor_128B(v, __builtin_HEXAGON_V6_vror_128B(v, r));
  return __builtin_HEXAGON_V6_extractw_128B(v, 0);
}
/* bytes 32j .. 32j+31 of v to d (32-byte aligned): rotated into place in d's 128-byte line, one byte-predicated store */
static inline void __hmx_st32(unsigned char* d, __hmx_v v, int j) {
  unsigned off = (unsigned)d & 127u;
  v = __builtin_HEXAGON_V6_vror_128B(v, (int)((32u * (unsigned)j - off) & 127u));
  __asm__ volatile("q0 = vsetq2(%2)\n q1 = vsetq(%3)\n q0 = and(q0, !q1)\n if (q0) vmem(%0+#0) = %1"
                   :: "r"((unsigned)d & ~127u), "v"(v), "r"(off + 32u), "r"(off) : "q0", "q1", "memory");
}
__attribute__((always_inline)) static inline void __hmx_rq1(unsigned char* d, __hmx_i32x32 a, __hmx_i32x32 b, __hmx_f32x32 m, int zy, int lo) {
  __hmx_i32x32 x = a + b;
  __hmx_v z = __builtin_HEXAGON_V6_vd0_128B();
  __hmx_u32x32 mb = (__hmx_u32x32)m, mm7 = ((mb & 0x7fffff) | 0x800000) << 7, fl = 0;
  __hmx_i32x32 emf = 125 - (__hmx_i32x32)((mb >> 23) & 255);  /* -em - 25, em = exp - 150 */
#if HMX_RQ_STUB
  (void)mb; (void)mm7; (void)emf;
  __hmx_v y = (__hmx_v)x;  /* the measurement build: the arithmetic out, the packs and the store in */
#else
  __hmx_v y = __hmx_rqwf(x, mm7, emf, zy, lo, &fl);
  if (__builtin_expect(__hmx_any_big(x ^ (x >> 31), fl), 0)) y = __hmx_rqw(x, mb, zy, lo);
#endif
  (void)zy; (void)lo; (void)fl;
  __hmx_st32(d, __builtin_HEXAGON_V6_vpackhub_sat_128B(z, __builtin_HEXAGON_V6_vpackwh_sat_128B(z, y)), 0);
}
/* four rows sharing bias and scale (the four rows at acc, one 128-lane accumulator-array vector): the fixed-point fast path,
 * flags (window lanes, |acc| > 2^24) ORed into *fl -- checked once per output tile (__hmx_rq_any: moving a vector to a scalar
 * stalls ~250 cycles, per group it cost 3x the whole requantization) -- then two word -> halfword packs, one halfword -> byte
 * pack, the rows at bytes 0, 32, 64, 96 */
static inline __hmx_i32x32 __hmx_fp24(__hmx_i32x32 x) {
  /* x rounded to fp32 precision (RNE to 24 significant bits): exact for the fast path, so the accumulators above 2^24 need no
     exact redo (the redo was 15% of the backbone's HMX time) */
  __hmx_i32x32 neg = x >> 31;
  __hmx_u32x32 u = (__hmx_u32x32)((x ^ neg) - neg);
  __hmx_u32x32 na = __hmx_bitlen(u), sa = (__hmx_u32x32)__builtin_elementwise_max((__hmx_i32x32)na - 24, (__hmx_i32x32)0);
  __hmx_u32x32 r = __hmx_rne_shr(u, sa) << sa, ng = (__hmx_u32x32)neg;
  return (__hmx_i32x32)((r ^ ng) - ng);
}
__attribute__((always_inline)) static inline void __hmx_rq4f(unsigned char* d0, unsigned char* d1, unsigned char* d2, unsigned char* d3,
    const int* acc, __hmx_i32x32 b, __hmx_f32x32 m, int zy, int lo, __hmx_u32x32* fl) {
  const __hmx_i32x32* a = (const __hmx_i32x32*)acc;
  __hmx_i32x32 x0 = a[0] + b, x1 = a[1] + b, x2 = a[2] + b, x3 = a[3] + b;
#if HMX_RQ_STUB
  /* HMX_RQ_STUB is a measurement build, not a mode. It keeps the whole epilogue - the bias add, the |acc| > 2^24 flag,
     the two packs, the four stores, the __hmx_rq_any check and the out-of-line __hmx_rq4x exact redo - and replaces only
     the ORT-exact arithmetic of the fast path (__hmx_rqwf: the per-lane normalization, the 24x24 product, the tie window).
     The one thing it also drops is __hmx_rqwf's *fast-path* flag (window lanes), so a tile that would have redone exactly
     no longer does; __hmx_rq4x is data-dependent and dropping its *fast-path* trigger is what makes the A/B isolate the
     arithmetic, so both arms on one tree pay that event rate. It never drops a |acc| > 2^24 redo (that flag is kept in
     rq4f below), and on ResNet-18 no tile takes the exact redo at all, so here the two arms differ by exactly the
     fast-path arithmetic and nothing else. See test/external/dsp/hand/REQUANT_RECONCILE.md. */
  __hmx_v y0 = (__hmx_v)x0, y1 = (__hmx_v)x1, y2 = (__hmx_v)x2, y3 = (__hmx_v)x3;
#else
  __hmx_u32x32 mb = (__hmx_u32x32)m, mm7 = ((mb & 0x7fffff) | 0x800000) << 7;
  __hmx_i32x32 emf = 125 - (__hmx_i32x32)((mb >> 23) & 255);  /* -em - 25, em = exp - 150 */
  x0 = __hmx_fp24(x0); x1 = __hmx_fp24(x1); x2 = __hmx_fp24(x2); x3 = __hmx_fp24(x3);
  __hmx_v y0 = __hmx_rqwf(x0, mm7, emf, zy, lo, fl), y1 = __hmx_rqwf(x1, mm7, emf, zy, lo, fl);
  __hmx_v y2 = __hmx_rqwf(x2, mm7, emf, zy, lo, fl), y3 = __hmx_rqwf(x3, mm7, emf, zy, lo, fl);
#endif
  (void)m; (void)zy; (void)lo;
  /* no |acc| > 2^24 flag: __hmx_fp24 rounds those in-lane, so only the window flags (near-ties) send a group to the redo */
  __hmx_v p = __builtin_HEXAGON_V6_vpackhub_sat_128B(__builtin_HEXAGON_V6_vpackwh_sat_128B(y3, y2), __builtin_HEXAGON_V6_vpackwh_sat_128B(y1, y0));
  __hmx_st32(d0, p, 0); __hmx_st32(d1, p, 1); __hmx_st32(d2, p, 2); __hmx_st32(d3, p, 3);
}
/* the same four rows through the exact emulation (a tile whose fast path flagged something) */
__attribute__((noinline)) static void __hmx_rq4x(unsigned char* d0, unsigned char* d1, unsigned char* d2, unsigned char* d3,
    const int* acc, __hmx_i32x32 b, __hmx_f32x32 m, int zy, int lo) {
  const __hmx_i32x32* a = (const __hmx_i32x32*)acc;
  __hmx_u32x32 mb = (__hmx_u32x32)m;
  __hmx_v y0 = __hmx_rqw(a[0] + b, mb, zy, lo), y1 = __hmx_rqw(a[1] + b, mb, zy, lo), y2 = __hmx_rqw(a[2] + b, mb, zy, lo), y3 = __hmx_rqw(a[3] + b, mb, zy, lo);
  __hmx_v p = __builtin_HEXAGON_V6_vpackhub_sat_128B(__builtin_HEXAGON_V6_vpackwh_sat_128B(y3, y2), __builtin_HEXAGON_V6_vpackwh_sat_128B(y1, y0));
  __hmx_st32(d0, p, 0); __hmx_st32(d1, p, 1); __hmx_st32(d2, p, 2); __hmx_st32(d3, p, 3);
}
static inline int __hmx_rq_any(__hmx_u32x32 fl) {
  __hmx_v v = (__hmx_v)fl;
  for (int r = 64; r >= 4; r >>= 1) v = __builtin_HEXAGON_V6_vor_128B(v, __builtin_HEXAGON_V6_vror_128B(v, r));
  return __builtin_HEXAGON_V6_extractw_128B(v, 0);
}
#endif
""".replace("@CA@", str(_HMX_CA)).replace("@CB@", str(_HMX_CB)).replace("@AO@", str(_HMX_AO)) \
  .replace("@RQSTUB@", f"#define HMX_RQ_STUB {int(getenv('HMX_RQ_STUB', 0))}")
def _hmx_lane(u:UOp):
  # lane j of a vector value: INDEX(value, CAST(CONST j)) -> (value, j)
  if u.op is not Ops.INDEX or len(u.src) != 2: return None
  i = u.src[1]
  while i.op is Ops.CAST: i = i.src[0]
  return (u.src[0], i.arg) if i.op is Ops.CONST else None

def _hmx_rows(stack:UOp):
  # a 1024-lane operand whose lanes are HMX IDX(i, j) = lane base_i + j of vector value v_i (32/64/128 lanes, base_i a
  # multiple of 32) -> the 32 (v_i, base_i), else None
  if stack.op is not Ops.STACK or len(stack.src) != 1024: return None
  rows: list = [None]*32
  for p, s in enumerate(stack.src):
    if (lj:=_hmx_lane(s)) is None: return None
    i, j = 2*(p//64) + p%2, (p%64)//2
    v, lane = lj
    if v.max_numel() not in (32, 64, 128) or (lane - j) % 32 != 0 or not 0 <= lane - j < v.max_numel(): return None
    if rows[i] is None: rows[i] = (v, lane - j)
    elif rows[i] != (v, lane - j): return None
  return rows

_ILV = ",".join(f"{j},{j+32}" for j in range(32))
def _hmx_param(u:UOp):
  # the PARAM (or register BUFFER) an address expression indexes
  while u.op in (Ops.SHRINK, Ops.INDEX, Ops.AFTER, Ops.CAST, Ops.BITCAST): u = u.src[0]
  return u

def _hmx_const(u:UOp):
  while u.op is Ops.CAST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None

def _hmx_direct_out(uops, pos, users, at:int, stores):
  # after the reduce loop tinygrad reloads the accumulator array and stores lane permutations of it to the output. If that
  # is all that happens to it, return (pointer uop for each tile row 0..31 as an "(expr+off)"-able uop list, uops to drop)
  buf = _hmx_param(stores[0].src[0])
  elem_lane: dict[int, int] = {}
  for so in stores:
    if (off:=_hmx_const(so.src[0].src[1])) is None or len(so.src[0].src) < 2: return None
    for t, x in enumerate(so.src[1].src): elem_lane[off + t] = _hmx_lane(x)[1]
  loads = [u for u in uops[at+1:] if u.op is Ops.LOAD and _hmx_param(u.src[0]) is buf]
  if not loads: return None
  gone: set[UOp] = set(loads)
  rows: dict[int, UOp] = {}
  for ld in loads:
    if (off:=_hmx_const(ld.src[0].src[1])) is None: return None
    for u in users.get(ld, []):
      if u.op is Ops.STORE and u.src[1] is ld:
        elems, outs = [[(off + t) for t in range(ld.max_numel())]], [u]
      elif _hmx_lane(u) is not None:
        gone.add(u)
        outs = []
        for st in users.get(u, []):
          if st.op is not Ops.STACK: return None
          gone.add(st)
          for g in users.get(st, []):
            if g.op is not Ops.STORE or g.src[1] is not st: return None
            outs.append(g)
        elems = []
        for g in outs:
          el = []
          for x in g.src[1].src:
            if (lj:=_hmx_lane(x)) is None or lj[0].op is not Ops.LOAD or _hmx_param(lj[0].src[0]) is not buf: return None
            el.append(_hmx_const(lj[0].src[0].src[1]) + lj[1])
          elems.append(el)
      else: return None
      for g, el in zip(outs, elems):
        if _hmx_param(g.src[0]).op is not Ops.PARAM or len(el) % 32: return None
        gone.add(g)
        for c in range(len(el) // 32):
          lanes = [elem_lane.get(x) for x in el[32*c:32*c+32]]
          if any(l is None for l in lanes): return None
          i = 2 * (lanes[0] // 64) + lanes[0] % 2
          if lanes != [64*(i//2) + 2*j + i%2 for j in range(32)]: return None
          ptr = g.src[0] if c == 0 else UOp(Ops.CUSTOMI, g.src[0].dtype, (g.src[0],), f"({{0}}+{32*c})")
          if rows.setdefault(i, ptr) is not ptr: return None
  if sorted(rows) != list(range(32)): return None
  return [rows[i] for i in range(32)], gone

def _hmx_rows_i8(stack:UOp, n:int, lane_of):
  # the rows of an int8 operand: lane_of(r, j) = the fragment lane of row r, column j (32 columns) -> [(value, base)] per
  # row when every row is 32 consecutive lanes of one loaded vector, else None
  # a row may also run on from the end of one load into lane 0 of the load right after it in memory (a stride-2 conv's
  # overlapping rows): only the row's start address is used, and the bytes are contiguous
  if stack.op is not Ops.STACK: return None
  rows, nxt = [], {}
  def follows(v:UOp, v2:UOp) -> bool:
    if (v, v2) not in nxt:
      ok = v.src[0].op in (Ops.INDEX, Ops.SHRINK) and v2.src[0].op is v.src[0].op and v.src[0].src[0] is v2.src[0].src[0]
      if ok:
        i0, i1 = v.src[0].src[1], v2.src[0].src[1]
        rng = list({u for u in (*i0.toposort(), *i1.toposort()) if u.op is Ops.RANGE})
        ok = _hmx_const_delta(lambda env: None if (a:=_hmx_eval(i1, env)) is None or (z:=_hmx_eval(i0, env)) is None else a - z,
                              rng) == v.max_numel()
      nxt[(v, v2)] = ok
    return nxt[(v, v2)]
  for r in range(n):
    lj = [_hmx_lane(stack.src[lane_of(r, j)]) for j in range(32)]
    if any(x is None for x in lj): return None
    for (v0, b0), (v1, b1) in zip(lj, lj[1:]):
      if not ((v1 is v0 and b1 == b0 + 1) or (b0 == v0.max_numel() - 1 and b1 == 0 and follows(v0, v1))): return None
    rows.append(lj[0])
  return rows

def _hmx_i8_rewrite(w:UOp, uops, pos, users, drop, before, after, replace, swap_out:list):
  # int8 :cm tile op with the accumulator kept in HMX: per K block pack A (64 rows x 32 B) and B (32 rows x 32 B -> W layout)
  # into VTCM stages and issue one :cm load pair; after the reduce loop four byte-plane stores give the exact int32 tile,
  # which is added into tinygrad's accumulator array (whose per-K-block += of the WMMA lanes is dropped)
  ra = _hmx_rows_i8(w.src[0], 64, lambda m, k: 32 * m + k)
  rb = _hmx_rows_i8(w.src[1], 32, lambda k, n: 128 * (k // 4) + 4 * n + k % 4)
  if ra is None or rb is None: return 21
  ends = [e for e in uops if e.op is Ops.END and len(e.src) > 1 and e.src[1].op is Ops.RANGE and e.src[1].arg[-1] == AxisType.REDUCE
          and pos[e.src[1]] < pos[w] < pos[e]]
  e = min(ends, key=lambda e: pos[e]-pos[e.src[1]]) if ends else None
  # every reduce loop around the tile op (a 3x3 conv: the tap row dy outside the K blocks of dx*C + c): the accumulator is begun
  # before the outermost and stored after it, and a cached tile's K slot is the index over all of them (outermost first)
  eo = max(ends, key=lambda e: pos[e]-pos[e.src[1]]) if ends else None
  reds = [x.src[1] for x in sorted(ends, key=lambda x: pos[x.src[1]])]
  # consumers: lane INDEX -> STACK (128) -> ADD(LOAD acc, STACK) -> STORE acc
  adds: list[UOp] = []
  for lane in users.get(w, []):
    if _hmx_lane(lane) is None: return 23
    for st in users.get(lane, []):
      if st.op is not Ops.STACK: return 24
      for a in users.get(st, []):
        if a.op is not Ops.ADD or a.src[1] is not st or a.src[0].op is not Ops.LOAD: return 25
        if a not in adds: adds.append(a)
  stores = []
  for a in adds:
    so = [u for u in users.get(a, []) if u.op is Ops.STORE and u.src[1] is a]
    if len(so) != 1 or len(users.get(a, [])) != 1: return 26
    lanes = [_hmx_lane(x)[1] for x in a.src[1].src]
    if lanes != list(range(lanes[0], lanes[0] + len(lanes))) or len(lanes) % 32: return 27
    stores.append((so[0], lanes[0], len(lanes)))
  vals = list(dict.fromkeys(v for v, _ in ra + rb))
  if not all(v.op is Ops.LOAD and len(v.src) == 1 for v in vals): return 28
  dead = {w, *w.src[:3], *w.src[0].src, *w.src[1].src, *vals} | {x for x in w.src[2].src if x.op not in (Ops.CONST, Ops.CAST)}
  for a in adds: dead |= {a, a.src[0], a.src[1], *a.src[1].src}
  for so, _, _ in stores: dead.add(so)
  bad = [(d.op, v.op) for d in dead for v in users.get(d, []) if v not in dead and v.op not in (Ops.GROUP, Ops.END)]
  if bad:
    if getenv("HMX_DEBUG"): print("i8 live users of dropped uops:", bad[:6])
    return 29
  drop |= dead
  before.setdefault(pos[eo.src[1]] if eo is not None else pos[w], []).append(UOp(Ops.CUSTOM, dtypes.void, (), "__hmx_i8_begin();"))
  ptr = [f"((const unsigned char*){{{vals.index(v)}}}+{b})" if b else f"((const unsigned char*){{{vals.index(v)}}})" for v, b in ra] + \
        [f"((const signed char*){{{vals.index(v)}}}+{b})" if b else f"((const signed char*){{{vals.index(v)}}})" for v, b in rb]
  pa = "".join(f" __hmx_i8_pack_a4((unsigned char*)_a+{128*q}, {ptr[4*q]}, {ptr[4*q+1]}, {ptr[4*q+2]}, {ptr[4*q+3]});" for q in range(16))
  # the 64 rows contiguous (row r at row 0 + 32 r bytes): one 2 KB copy instead of 64 row gathers
  if getenv("HMX_I8_CONTIG_A", 1) and _hmx_contig_rows(ra, [u for u in uops if u.op is Ops.RANGE]): pa = f" __hmx_i8_copy_a((unsigned char*)_a, {ptr[0]});"
  pb = "".join(f" __hmx_i8_pack_b4((signed char*)_b+{128*q}, {ptr[64+4*q]}, {ptr[65+4*q]}, {ptr[66+4*q]}, {ptr[67+4*q]});" for q in range(8))
  srcs = tuple(v.src[0] for v in vals)
  code = "{{ void* _a = __hmx_i8sa(); void* _b = __hmx_i8sb();" + pa + pb + " __hmx_i8_mac(_a, _b); }}"
  loops = _hmx_tile_loops(uops, pos[w])
  ranges = [u for u in uops if u.op is Ops.RANGE]
  quad = None
  written = {_hmx_param(u.src[0]) for u in uops if u.op is Ops.STORE}
  ro = [all(_hmx_param(v.src[0]) not in written for v, _ in r) for r in (ra, rb)]
  if loops is not None and e is not None and all(ro) and getenv("HMX_I8_CACHE", 1):
    # read-only operand tiles stay in VTCM, in one pool of 2 KB slots (__hmx_ca: A first, then the quad path's spare byte-plane
    # slots, then B): an operand indexed by one output-tile loop is packed on the first iteration of the other, at slot (its
    # tile index)*kt + k. The loop order is chosen for what fits: both orders are planned when they can be interchanged
    kt = prod(int(r.vmax) + 1 for r in reds)
    no = len(reds) - 1  # outer reduce loops, as srcs before the inner one (outer, inner stay the last two srcs)
    kr = f"{{{len(srcs)+no}}}"
    for j in range(no - 1, -1, -1):
      kr = f"({{{len(srcs)+j}}})*{prod(int(r.vmax) + 1 for r in reds[j+1:])}+" + kr
    k0 = " && ".join(f"({{{len(srcs)+j}}})==0" for j in range(no + 1))  # the first K block of the whole reduction
    on, iname = f"{{{len(srcs)+no+1}}}", f"{{{len(srcs)+no+2}}}"
    pool = _HMX_CA + _HMX_CB
    def plan(outer, inner):
      # -> (rank, need_a, need_b, quad): rank 4 quad, 3 both cached, 2 A only, 1 B only, 0 none
      ti = int(inner.vmax) + 1
      def need(r):
        deps = {l for l in (outer, inner) if _hmx_uses(r[0][0].src[0], l)}
        return ti * kt if deps == {inner} else kt if deps in ({outer}, set()) else None
      na, nb = need(ra), need(rb)
      bdeps = {l for l in (outer, inner) if _hmx_uses(rb[0][0].src[0], l)}
      if (na is not None and bdeps == {outer} and int(outer.vmax + 1) % 4 == 0 and na + 4 * ti + 2 * kt <= pool and
          _hmx_quad_rows(rb, outer, ranges) and getenv("HMX_I8_QUAD", 1)): return (4, na, 2 * kt, True)
      if na is not None and nb is not None and na + nb <= pool: return (3, na, nb, False)
      if na is not None and na <= pool: return (2, na, 0, False)
      if nb is not None and nb <= pool: return (1, 0, nb, False)
      return (0, 0, 0, False)
    orders = [(loops[0], loops[1], False)] + ([(loops[1], loops[0], True)] if loops[3] and not loops[4] else [])
    # best rank; ties keep the default (the longer loop outermost)
    outer, inner, sw = max(orders, key=lambda o: (plan(o[0], o[1])[0], o[2] == loops[2]))
    swap_out.append(sw)
    rank, na, nb, is_quad = plan(outer, inner)
    ti = int(inner.vmax) + 1
    def slot(r, base, j=0):
      deps = {l for l in (outer, inner) if _hmx_uses(r[0][0].src[0], l)}
      oj = f"+{j}" if j else ""
      if deps == {inner}: return f"__hmx_ca({base}+({iname})*{kt}+({kr}){oj})", f"({on})==0"
      if deps == {outer}: return f"__hmx_ca({base}+({kr}){oj})", f"({iname})==0"
      return f"__hmx_ca({base}+({kr}){oj})", f"({on})==0 && ({iname})==0"
    # A rows reading the same 128-byte lines for K blocks 4j .. 4j+3: filled four slots at a time, each line loaded once
    ki = f"{{{len(srcs)+no}}}"
    qa = bool(getenv("HMX_I8_QUAD_A", 1)) and _hmx_quad_k_rows(ra, e.src[1], ranges)
    def fill_a(a_):
      if not qa: return f" if ({a_[1]}) {{{{{pa} }}}}"
      d = [slot(ra, 0, j)[0] for j in range(4)]
      pq4 = "".join(f" __hmx_i8_pack_a4x4((unsigned char*){d[0]}+{128*q}, (unsigned char*){d[1]}+{128*q}, (unsigned char*){d[2]}+{128*q}, "
                    f"(unsigned char*){d[3]}+{128*q}, {ptr[4*q]}, {ptr[4*q+1]}, {ptr[4*q+2]}, {ptr[4*q+3]});" for q in range(16))
      return f" if ({a_[1]} && ({ki})%4==0) {{{{{pq4} }}}}"
    if is_quad:
      # B: four adjacent N tiles share every 128-byte row line: packed together (one byte + one halfword interleave per four
      # rows) into pair slots [n | n+1] (2 KB), pair p of the quad at slot p*kt + k; even n runs one weight :deep load pair
      # per K block for tiles n and n+1 and stores both accumulators (n+1's byte planes in 8 KB of spare slots, per inner
      # tile), odd n only adds those planes
      sa_ = slot(ra, 0)
      bb = na + 4 * ti
      nm = f"({on})"
      dst = lambda t, g: f"(signed char*)__hmx_ca({bb}+{t//2}*{kt}+({kr}))+{1024*(t%2)+128*g}"
      pq = "".join(f" __hmx_i8_pack_b4x4({dst(0,g)}, {dst(1,g)}, {dst(2,g)}, {dst(3,g)}, {ptr[64+4*g]}, {ptr[65+4*g]}, {ptr[66+4*g]}, {ptr[67+4*g]});"
                   for g in range(8))
      pf = (f" if ({k0}) __hmx_prefetch_panel2((const __fp16*){ptr[64]}, (const __fp16*){ptr[65]}, {32*kt}, "
            f"{'(' + nm + ')+4<' + str(int(outer.vmax)+1) + ' ? ((' + nm + ')==0 ? 1 : 2) : 0' if getenv('HMX_PF_AHEAD', 1) else 0});")
      code = (f"{{{{ void* _a = {sa_[0]};{fill_a(sa_)} if ({nm}%4==0 && ({iname})==0) {{{{{pf}{pq} }}}}"
              f" if ({nm}%2==0) __hmx_i8_mac2(_a, __hmx_ca({bb}+({nm}%4/2)*{kt}+({kr}))); }}}}")
      srcs = srcs + (*reds[:-1], e.src[1], outer, inner)
      quad = (nm, f"(unsigned char*)__hmx_ca({na}+4*({iname}))")
    elif rank >= 1:
      a_ = slot(ra, 0) if rank in (3, 2) else None
      b_ = slot(rb, na) if rank in (3, 1) else None
      ca = f"void* _a = {a_[0]};{fill_a(a_)}" if a_ else f"void* _a = __hmx_i8sa();{pa}"
      cb = f" void* _b = {b_[0]}; if ({b_[1]}) {{{{{pb} }}}}" if b_ else f" void* _b = __hmx_i8sb();{pb}"
      code = "{{ " + ca + cb + " __hmx_i8_mac(_a, _b); }}"
      srcs = srcs + (*reds[:-1], e.src[1], outer, inner)
    if getenv("HMX_DEBUG"): print(f"i8 plan: rank {rank} (quad {is_quad}, quad A {qa}) A {na} B {nb} slots of {pool}, kt {kt}, swap {sw}")
  replace[w] = UOp(Ops.CUSTOM, dtypes.void, srcs, code)
  end_at = pos[eo] if eo is not None else max(pos[so] for so, _, _ in stores)
  body = []
  for k, (_, l0, n) in enumerate(stores):
    if l0 % 128 or n % 128: return 30
    body += [f" __hmx_i8_addq((int*){{{k}}}+{128*j}, _P, {l0//128 + j});" for j in range(n // 128)]
  accs = tuple(a.src[0].src[0] for a in adds)
  if quad is not None:
    nm, p1 = quad
    for k_, v_ in ((f"{{{len(srcs)-2}}}", f"{{{len(accs)}}}"), (f"{{{len(srcs)-1}}}", f"{{{len(accs)+1}}}")):
      nm, p1 = nm.replace(k_, v_), p1.replace(k_, v_)
    after.setdefault(end_at, []).append(UOp(Ops.CUSTOM, dtypes.void, accs + (srcs[-2], srcs[-1]),
      f"{{{{ const unsigned char* _P = ({nm}%2==0) ? __hmx_i8_store2({p1}) : (const unsigned char*)({p1});" + "".join(body) + " }}"))
  else:
    after.setdefault(end_at, []).append(UOp(Ops.CUSTOM, dtypes.void, accs,
                                            "{{ const unsigned char* _P = __hmx_i8_store();" + "".join(body) + " }}"))
  return None

def _hmx_cval(u:UOp):
  # the value of a (casted) constant, else None
  while u.op is Ops.CAST: u = u.src[0]
  if u.op is not Ops.CONST: return None
  try: return float(u.arg)
  except (TypeError, ValueError): return None

def _hmx_cadd(u:UOp):
  # x + c (either order) -> (x, c), else None
  if u.op is not Ops.ADD: return None
  for x, c in (u.src, u.src[::-1]):
    if (cv:=_hmx_cval(c)) is not None and _hmx_cval(x) is None: return x, cv
  return None

def _hmx_rne_of(r:UOp):
  # tinygrad's round() (half to even) as it is linearized -> its operand v, else None:
  #   WHERE((0 < v) != (trunc(h) == h), floor(v + 0.5), ceil(v - 0.5)), h = trunc(v) * 0.5
  #   floor(z) = WHERE(z < trunc(z), trunc(z) - 1, trunc(z)), ceil(z) = WHERE(trunc(z) < z, trunc(z) + 1, trunc(z))
  if r.op is not Ops.WHERE: return None
  c, fl, ce = r.src
  if c.op is not Ops.CMPNE or c.src[0].op is not Ops.CMPLT or _hmx_cval(c.src[0].src[0]) != 0.0: return None
  v, e = c.src[0].src[1], c.src[1]
  if e.op is not Ops.CMPEQ or e.src[0].op is not Ops.TRUNC or e.src[0].src[0] is not e.src[1]: return None
  h = e.src[1]
  if h.op is not Ops.MUL or not any(x.op is Ops.TRUNC and x.src[0] is v and _hmx_cval(y) == 0.5 for x, y in (h.src, h.src[::-1])): return None
  def rounded(w:UOp, off:float, lt_first:bool, step:float) -> bool:
    if w.op is not Ops.WHERE or w.src[1].op is not Ops.ADD or w.src[0].op is not Ops.CMPLT: return False
    t = w.src[2]
    if t.op is not Ops.TRUNC or _hmx_cadd(t.src[0]) != (v, off) or _hmx_cadd(w.src[1]) != (t, step): return False
    return w.src[0].src == ((t.src[0], t) if lt_first else (t, t.src[0]))
  return v if rounded(fl, 0.5, True, -1.0) and rounded(ce, -0.5, False, 1.0) else None

def _hmx_rq_lane(x:UOp):
  # one lane of a QDQ requantization, y = clip(round((float)(p [+ q]) * m) + zy, lo, 255).cast(uint8), as linearized:
  #   WHERE(255 < X, 255, (uchar)X), X = MAX(round(v) [+ zy], lo), v = (float)(p [+ q]) * m (lanes of vector loads)
  # -> ((p, lane), (q, lane) | None, (m, lane), zy, lo) or None
  if x.op is not Ops.WHERE or x.dtype != dtypes.uchar or len(x.src) != 3: return None
  c, hi, cx = x.src
  if c.op is not Ops.CMPLT or _hmx_cval(c.src[0]) != 255.0 or _hmx_cval(hi) != 255.0: return None
  X = c.src[1]
  if cx.op is not Ops.CAST or cx.src[0] is not X or X.op is not Ops.MAX: return None
  y, lo = next(((a, _hmx_cval(b)) for a, b in (X.src, X.src[::-1]) if _hmx_cval(b) is not None), (None, None))
  if y is None: return None
  y, zy = _hmx_cadd(y) or (y, 0.0)
  v = _hmx_rne_of(y)
  if v is None or v.op is not Ops.MUL: return None
  for f, ml in (v.src, v.src[::-1]):
    if f.op is Ops.CAST and f.dtype == dtypes.float and f.src[0].dtype == dtypes.int and (m := _hmx_lane(ml)) is not None: break
  else: return None
  a = f.src[0]
  pq = [_hmx_lane(a)] if a.op is Ops.INDEX else [_hmx_lane(z) for z in a.src] if a.op is Ops.ADD else [None]
  if any(t is None or t[0].op is not Ops.LOAD for t in pq + [m]) or m[0].dtype != dtypes.float: return None
  if zy != int(zy) or lo != int(lo) or not 0 <= zy <= 255 or not -255 <= lo <= 255: return None
  return pq[0], (pq[1] if len(pq) > 1 else None), m, int(zy), int(lo)

def _hmx_rq_rows(uops, users, drop:set, before:dict, replace:dict, pos) -> int:
  # uint8 row stores of 32 lanes that are each an ORT-exact requantization of the same lane of the same vector loads
  # (accumulator, bias, per-column scale): the lanes go; the four rows of one 128-lane accumulator load (same bias, scale,
  # zero point) become one HVX __hmx_rq4, any other row one __hmx_rq1
  # a row: (store, j) = lanes 32j .. 32j+31 of a uint8 store of 32k lanes (k rows of 32 contiguous bytes: a 32-channel-block
  # output layout stores 4 pixels at once), at the store's address + 32j
  rows = []
  for st in uops:
    if st.op is not Ops.STORE or st.src[1].op is not Ops.STACK or st.src[1].dtype != dtypes.uchar or len(st.src[1].src) % 32: continue
    srows = []
    for j in range(len(st.src[1].src) // 32):
      ms = [_hmx_rq_lane(x) for x in st.src[1].src[32 * j:32 * j + 32]]
      if any(m is None for m in ms) or len({(m[3], m[4]) for m in ms}) != 1: break
      cols = [tuple(m[i] for m in ms) for i in range(3)]
      if cols[1][0] is None: cols[1] = None
      picks = []
      for c in cols:
        if c is None: picks.append(None); continue
        o, ld = c[0][1], c[0][0]
        if len({t[0] for t in c}) != 1 or [t[1] for t in c] != list(range(o, o + 32)) or o % 32 or len(ld.shape) != 1 or ld.shape[0] % 32: break
        picks.append((ld, o))
      else:
        srows.append(((st, j), picks, ms[0][3], ms[0][4])); continue
      break
    if len(srows) == len(st.src[1].src) // 32: rows += srows  # all of the store's rows, or none of it
  rp = lambda k, j: f"({{{k}}}+{32 * j})" if j else f"{{{k}}}"  # row j's pointer from its store's (placeholder k)
  def pick(k:int, o:int, n:int) -> str:
    return f"{{{k}}}" if n == 32 else f"__builtin_shufflevector({{{k}}}, {{{k}}}, {', '.join(str(o+i) for i in range(32))})"
  groups: dict[tuple, dict[int, tuple]] = {}
  for r in rows:
    st, (a, b, m), zy, lo = r
    if a[0].shape == (128,) and (b is None or b[1] == 0) and m[1] == 0:
      groups.setdefault((a[0], b and b[0], m[0], zy, lo), {})[a[1] // 32] = r
  done_rows: set = set()
  quads = []
  for (al, bl, ml, zy, lo), g in groups.items():
    if sorted(g) != [0, 1, 2, 3]: continue
    rws = [g[j][0] for j in range(4)]
    sts = [r[0] for r in rws]
    # the accumulator rows go in by address (al's pointer into the accumulator array), not as the loaded 128 lanes
    loads = [al.src[0], ml] + ([bl] if bl is not None else [])
    ptrs = tuple(x.src[0] for x in sts)
    bias = pick(2, 0, bl.shape[0]) if bl is not None else "(__hmx_i32x32)(0)"
    k = len(loads)
    args = f"{rp(k, rws[0][1])}, {rp(k+1, rws[1][1])}, {rp(k+2, rws[2][1])}, {rp(k+3, rws[3][1])}, (const int*){{0}}, {bias}, {pick(1, 0, ml.shape[0])}, {zy}, {lo}"
    quads.append((max(sts, key=lambda x: pos[x]), tuple(loads) + ptrs, args))
    drop.update(sts)
    done_rows.update(rws)
  # fast path per group, flags ORed per run of groups between two uses of the same accumulator row (an output tile); one check
  # after the run redoes all of it exactly when anything flagged
  quads.sort(key=lambda q: pos[q[0]])
  runs: list[list] = []
  for q in quads:
    if not runs or any(q[1][0] is r[1][0] for r in runs[-1]): runs.append([q])
    else: runs[-1].append(q)
  ranges = [u for u in uops if u.op is Ops.RANGE]
  def delta(p0:UOp, p1:UOp):
    # element offset of pointer p1 from p0 (same buffer), constant over the loops, else None
    if p0.op not in (Ops.INDEX, Ops.SHRINK) or p1.op is not p0.op or p0.src[0] is not p1.src[0]: return None
    def f(env):
      a, b = _hmx_eval(p1.src[1], env), _hmx_eval(p0.src[1], env)
      return None if a is None or b is None else a - b
    return _hmx_const_delta(f, ranges)
  for run in runs:
    # a regular run -- every group's pointers at one constant offset per group from the first's -- becomes one C loop: 16
    # unrolled copies of the requantization are ~25 KB of code per output tile and ran at half the speed of the loop
    # in accumulator-row order (the store order has group 0 last)
    offs = [delta(run[0][1][0], q[1][0]) for q in run]
    if None not in offs: run = [q for _, q in sorted(zip(offs, run), key=lambda t: t[0])]
    g0 = run[0][1]
    steps = None
    if len(run) > 1 and all(len(q[1]) == len(g0) and all(a is b for a, b in zip(q[1][1:len(g0)-4], g0[1:len(g0)-4])) for q in run):
      pidx = [0] + list(range(len(g0) - 4, len(g0)))  # the accumulator pointer and the four row pointers
      d1 = [delta(g0[i], run[1][1][i]) for i in pidx]
      if None not in d1 and len(set(d1[1:])) == 1 and \
         all(delta(g0[i], q[1][i]) == n * d for n, q in enumerate(run) for i, d in zip(pidx, d1)): steps = (d1[0], d1[1])
    if steps is not None:
      st_last, srcs, args = max((q[0] for q in run), key=lambda x: pos[x]), g0, run[0][2]
      da, dd = steps
      ga = re.sub(r"\{(\d+)\}", lambda mt: f"({{{mt.group(1)}}}+_g*{dd})" if int(mt.group(1)) >= len(g0) - 4 else mt.group(0), args)
      ga = ga.replace("(const int*){0}", f"(const int*)({{0}}+_g*{da})")
      code = (f"__hmx_u32x32 _rqf = (__hmx_u32x32)(0), _rqg[{len(run)}]; for (int _g = 0; _g < {len(run)}; _g++) {{{{ _rqg[_g] = "
              f"(__hmx_u32x32)(0); __hmx_rq4f({ga}, &_rqg[_g]); _rqf |= _rqg[_g]; }}}}" +
              (" (void)_rqf;" if HMX_RQ_FAST else f" if (__builtin_expect(__hmx_rq_any(_rqf), 0)) "
               f"for (int _g = 0; _g < {len(run)}; _g++) if (__hmx_rq_any(_rqg[_g])) __hmx_rq4x({ga});"))
      replace[st_last] = UOp(Ops.CUSTOM, dtypes.void, srcs, code)
      drop.discard(st_last)
      continue
    # per group its own flags (_rqg[n]) and the run's OR (_rqf): the rare flagged run then redoes only its flagged groups
    for n, (st, srcs, args) in enumerate(run):
      code = (f"__hmx_u32x32 _rqf = (__hmx_u32x32)(0), _rqg[{len(run)}]; " if n == 0 else "") + \
             f"_rqg[{n}] = (__hmx_u32x32)(0); __hmx_rq4f({args}, &_rqg[{n}]); _rqf |= _rqg[{n}];"
      if n == len(run) - 1:
        base, allsrc, redo = 0, (), []
        for j, (_, s2, a2) in enumerate(run):
          a2 = re.sub(r"\{(\d+)\}", lambda mt: f"{{{int(mt.group(1)) + base}}}", a2)
          redo.append(f"if (__hmx_rq_any(_rqg[{j}])) __hmx_rq4x({a2});"); allsrc += s2; base += len(s2)
        code = re.sub(r"\{(\d+)\}", lambda mt: f"{{{int(mt.group(1)) + base - len(srcs)}}}", code)
        code += " (void)_rqf;" if HMX_RQ_FAST else " if (__builtin_expect(__hmx_rq_any(_rqf), 0)) {{ " + " ".join(redo) + " }}"
        srcs = allsrc
      replace[st] = UOp(Ops.CUSTOM, dtypes.void, srcs, code)
      drop.discard(st)
  # rows no group took: one __hmx_rq1 each, one CUSTOM per store (a store none of whose rows is grouped)
  grouped = {r[0] for r in done_rows}
  singles: dict = {}
  for (st, j), abm, zy, lo in rows:
    if st not in grouped: singles.setdefault(st, []).append((j, abm, zy, lo))
  for st, rs in singles.items():
    srcs, code = [], []
    for j, (a, b, m), zy, lo in rs:
      loads = [a[0], m[0]] + ([b[0]] if b is not None else [])
      k0 = len(srcs)
      srcs += loads
      bias = pick(k0 + 2, b[1], b[0].shape[0]) if b is not None else "(__hmx_i32x32)(0)"
      code.append(f"__hmx_rq1(PTR, {pick(k0, a[1], a[0].shape[0])}, {bias}, {pick(k0 + 1, m[1], m[0].shape[0])}, {zy}, {lo});".replace(
        "PTR", rp(len(srcs), j) if False else f"@P{j}@"))
    kp = len(srcs)
    srcs.append(st.src[0])
    code_s = " ".join(code)
    for j, *_ in rs: code_s = code_s.replace(f"@P{j}@", rp(kp, j))
    replace[st] = UOp(Ops.CUSTOM, dtypes.void, tuple(srcs), code_s)
  # a store half grouped (its other rows single) isn't expected: leave it, and its lanes, to the plain rendering
  done = {st for st in grouped if all(((st, j) in done_rows) for j in range(len(st.src[1].src) // 32))} | set(singles)
  for st in grouped - done: drop.discard(st)
  # the lanes' own uops, down to the loads, go when nothing else uses them
  keep_loads = {x for u in replace.values() if u.op is Ops.CUSTOM for x in u.src}
  dead, stack = set(), [x for st in done for x in st.src[1:]]
  while stack:
    u = stack.pop()
    if u in dead or u in keep_loads or u.op in (Ops.CONST, Ops.PARAM, Ops.RANGE) or u not in pos: continue
    dead.add(u); stack.extend(u.src)
  live = {d for d in dead if any(v not in dead and v not in done for v in users.get(d, []))}
  while live:
    more = {x for d in live for x in d.src if x in dead} - live
    dead -= live
    live = more
  drop |= dead
  return len(done)

# ---- ORT's QLinearAdd, exactly: y = clamp(rne(rb*b + (ra*a + fixed)), 0, 255) in separate fp32 operations in that order (MLAS),
# fixed = zy - (ra*za + rb*zb). Spelled as tinygrad float ops it can't be exact on any backend: symbolic reassociates the adds
# ((a*ra + b*rb) + fixed, round()'s +-0.5 folded into the constant), and which input the constant pairs with is lost. So it is a
# custom kernel over 2 KB chunks calling one helper per chunk (onnxsim's hmx_gemm/runner rn_add): HVX fixed point v * 2^F from
# the exact products a * mantissa(ra) (12-bit halves), round half up, lanes within the window of ORT's four fp32 roundings of a
# .5 recomputed with ORT's sequence on the scalar core; one vector -> scalar flag check per chunk
_HMX_QADD_HELPERS = r"""#pragma clang diagnostic ignored "-Wunused-function"
#ifndef __HMX_QADD
#define __HMX_QADD
#ifdef HMX_REF
static void __hmx_qadd_chunk(unsigned char* y, const unsigned char* a, const unsigned char* b, int nvec, float ra, float rb, float fixed,
                             int ah, int al, int bh, int bl, int sa, int sb, int fq, int F, int win) {
  (void)ah; (void)al; (void)bh; (void)bl; (void)sa; (void)sb; (void)fq; (void)F; (void)win;
  for (int i = 0; i < 128 * nvec; i++) {
    volatile float t1 = ra * (float)a[i], t2 = t1 + fixed, t3 = rb * (float)b[i], v = t3 + t2;
    float c = v < 0.0f ? 0.0f : v > 255.0f ? 255.0f : v;
    volatile float r = c + 12582912.0f;
    y[i] = (unsigned char)(int)(r - 12582912.0f);
  }
}
#else
typedef int __hmx_qv __attribute__((vector_size(128)));
typedef int __hmx_qvp __attribute__((vector_size(256)));
/* one word half: v = (a*ma >> sa) + (b*mb >> sb) + fq in 2^-F units from the 12-bit mantissa halves, r = round half up, f = 1
 * where |frac - .5| < win (the sign bit of |frac - half| - win: no vector predicates, their builtins assert in this toolchain) */
__attribute__((always_inline)) static inline __hmx_qv __hmx_qadd_w(__hmx_qv xa, __hmx_qv xl, __hmx_qv xb, __hmx_qv xm, int sa, int sb,
                                                                    __hmx_qv fq, __hmx_qv half, __hmx_qv mask, __hmx_qv win, int F, __hmx_qv* f) {
  __hmx_qv t = __builtin_HEXAGON_V6_vaddw_128B(__builtin_HEXAGON_V6_vaslw_128B(xa, 12 - sa), __builtin_HEXAGON_V6_vlsrw_128B(xl, sa));
  __hmx_qv u = __builtin_HEXAGON_V6_vaddw_128B(__builtin_HEXAGON_V6_vaslw_128B(xb, 12 - sb), __builtin_HEXAGON_V6_vlsrw_128B(xm, sb));
  __hmx_qv v = __builtin_HEXAGON_V6_vaddw_128B(__builtin_HEXAGON_V6_vaddw_128B(t, u), fq);
  __hmx_qv d = __builtin_HEXAGON_V6_vabsw_128B(__builtin_HEXAGON_V6_vsubw_128B(__builtin_HEXAGON_V6_vand_128B(v, mask), half));
  *f = __builtin_HEXAGON_V6_vlsrw_128B(__builtin_HEXAGON_V6_vsubw_128B(d, win), 31);
  return __builtin_HEXAGON_V6_vasrw_128B(__builtin_HEXAGON_V6_vaddw_128B(v, half), F);
}
/* 64 halfword lanes (a, b unpacked): both word halves of the products, straight-line so the two chains interleave */
__attribute__((always_inline)) static inline __hmx_qv __hmx_qadd_half(__hmx_qv va, __hmx_qv vb, int ah, int al, int bh, int bl, int sa, int sb,
                                                                       __hmx_qv fq, __hmx_qv half, __hmx_qv mask, __hmx_qv win, int F, __hmx_qv* fl) {
  __hmx_qvp pah = __builtin_HEXAGON_V6_vmpyh_128B(va, ah), pal = __builtin_HEXAGON_V6_vmpyh_128B(va, al);
  __hmx_qvp pbh = __builtin_HEXAGON_V6_vmpyh_128B(vb, bh), pbl = __builtin_HEXAGON_V6_vmpyh_128B(vb, bl);
  __hmx_qv f0, f1;
  __hmx_qv r0 = __hmx_qadd_w(__builtin_HEXAGON_V6_lo_128B(pah), __builtin_HEXAGON_V6_lo_128B(pal), __builtin_HEXAGON_V6_lo_128B(pbh),
                             __builtin_HEXAGON_V6_lo_128B(pbl), sa, sb, fq, half, mask, win, F, &f0);
  __hmx_qv r1 = __hmx_qadd_w(__builtin_HEXAGON_V6_hi_128B(pah), __builtin_HEXAGON_V6_hi_128B(pal), __builtin_HEXAGON_V6_hi_128B(pbh),
                             __builtin_HEXAGON_V6_hi_128B(pbl), sa, sb, fq, half, mask, win, F, &f1);
  *fl = __builtin_HEXAGON_V6_vsatwh_128B(f1, f0);
  return __builtin_HEXAGON_V6_vsatwh_128B(r1, r0);
}
static void __hmx_qadd_chunk(unsigned char* y, const unsigned char* a, const unsigned char* b, int nvec, float ra, float rb, float fixed,
                             int ah, int al, int bh, int bl, int sa, int sb, int fq, int F, int win) {
  __hmx_qv fl[16] __attribute__((aligned(128))), any = __builtin_HEXAGON_V6_vd0_128B();
  /* the inputs stream from DDR: L2-prefetch the next chunk of both while this one computes (16 lines of 128 bytes) */
  __builtin_HEXAGON_Y4_l2fetch((void*)(a + 2048), (128u << 16) | (128u << 8) | 16u);
  __builtin_HEXAGON_Y4_l2fetch((void*)(b + 2048), (128u << 16) | (128u << 8) | 16u);
  int ahh = (ah << 16) | ah, all = (al << 16) | al, bhh = (bh << 16) | bh, bll = (bl << 16) | bl;
  __hmx_qv fqv = __builtin_HEXAGON_V6_lvsplatw_128B(fq), half = __builtin_HEXAGON_V6_lvsplatw_128B(1 << (F - 1));
  __hmx_qv mask = __builtin_HEXAGON_V6_lvsplatw_128B((1 << F) - 1), winv = __builtin_HEXAGON_V6_lvsplatw_128B(win);
  for (int k = 0; k < nvec; k++) {
    __hmx_qvp ua = __builtin_HEXAGON_V6_vunpackub_128B(((const __hmx_qv*)a)[k]), ub = __builtin_HEXAGON_V6_vunpackub_128B(((const __hmx_qv*)b)[k]);
    __hmx_qv f0, f1;
    __hmx_qv y0 = __hmx_qadd_half(__builtin_HEXAGON_V6_lo_128B(ua), __builtin_HEXAGON_V6_lo_128B(ub), ahh, all, bhh, bll, sa, sb, fqv, half, mask, winv, F, &f0);
    __hmx_qv y1 = __hmx_qadd_half(__builtin_HEXAGON_V6_hi_128B(ua), __builtin_HEXAGON_V6_hi_128B(ub), ahh, all, bhh, bll, sa, sb, fqv, half, mask, winv, F, &f1);
    ((__hmx_qv*)y)[k] = __builtin_HEXAGON_V6_vpackhub_sat_128B(y1, y0);
    fl[k] = __builtin_HEXAGON_V6_vpackhub_sat_128B(f1, f0);
    any = __builtin_HEXAGON_V6_vor_128B(any, fl[k]);
  }
  for (int r = 64; r >= 4; r >>= 1) any = __builtin_HEXAGON_V6_vor_128B(any, __builtin_HEXAGON_V6_vror_128B(any, r));
  if (__builtin_expect(!__builtin_HEXAGON_V6_extractw_128B(any, 0), 1)) return;
  const unsigned long long* fw = (const unsigned long long*)fl;  /* 64-bit words, skipping the (almost always) zero ones */
  for (int w = 0; w < 16 * nvec; w++) {
    unsigned long long bits = fw[w];
    while (bits) {
      int j = __builtin_ctzll(bits) / 8, off = 8 * w + j;
      bits &= ~(0xffull << (8 * j));
      float t1 = __builtin_HEXAGON_F2_sfmpy(ra, __builtin_HEXAGON_F2_conv_w2sf(a[off]));
      float t2 = __builtin_HEXAGON_F2_sfadd(t1, fixed);
      float t3 = __builtin_HEXAGON_F2_sfmpy(rb, __builtin_HEXAGON_F2_conv_w2sf(b[off]));
      int v = __builtin_HEXAGON_F2_conv_sf2w(__builtin_HEXAGON_F2_sfadd(t3, t2));
      y[off] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
  }
}
#endif
#endif
"""


# Depthwise conv on v65 HVX (nn/dw_v65.py): the padded image of a channel is one flat u8 signal (row stride Wp). A vrmpy lane owns 4
# consecutive bytes, so with an unaligned 128-byte load at flat offset 128*b + s + ky*Wp + 4*g and a splat of the 4 weights
# w[ky][4g..4g+3] it computes, in lane n, the 4-tap partial of output j = 128*b + 4*n + s; the four shifts s = 0..3 fill all
# 128 outputs of block b. Accumulators are int32 and the sum is exact (the caller's combination of activation / weight byte planes
# is shifted-added in int32: identical to the plain integer convolution). Output is the flat signal [Lout = nb*128] in true order.
_DW_HVX_HELPERS = r"""#pragma clang diagnostic ignored "-Wunused-function"
typedef int __dw_v __attribute__((__vector_size__(128)));
typedef int __dw_vu __attribute__((__vector_size__(128), aligned(1)));
typedef int __dw_vp __attribute__((__vector_size__(256)));
static inline void __dw_hvx(int* restrict y, const unsigned char* restrict x0, const unsigned char* restrict x1, const int* restrict w,
                            int nb, int Wp, int kh, int G, int P, int Q) {
  for (int b = 0; b < nb; b++) {
    __dw_v acc[4];
    for (int s = 0; s < 4; s++) {
      __dw_v tot = __builtin_HEXAGON_V6_vd0_128B();
      for (int p = 0; p < P; p++) {
        const unsigned char* xp = (p ? x1 : x0) + 128 * b + s;
        __dw_v ap = __builtin_HEXAGON_V6_vd0_128B();
        for (int q = 0; q < Q; q++) {
          __dw_v aq = __builtin_HEXAGON_V6_vd0_128B();
          for (int ky = 0; ky < kh; ky++)
            for (int g = 0; g < G; g++) {
              __dw_v a = *(const __dw_vu*)(xp + ky * Wp + 4 * g);
              int wv = w[(q * kh + ky) * G + g];
              if (Q == 2 && q == 0) aq = __builtin_HEXAGON_V6_vrmpyub_acc_128B(aq, a, wv);
              else aq = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(aq, a, __builtin_HEXAGON_V6_lvsplatw_128B(wv));
            }
          ap += q ? (aq << 8) : aq;
        }
        tot += p ? (ap << 8) : ap;
      }
      acc[s] = tot;
    }
    // acc[s] lane n is output 4n+s: interleave the words of the four vectors back into output order
    __dw_vp p01 = __builtin_HEXAGON_V6_vshuffvdd_128B(acc[1], acc[0], -4);
    __dw_vp p23 = __builtin_HEXAGON_V6_vshuffvdd_128B(acc[3], acc[2], -4);
    __dw_vp q0 = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_lo_128B(p23), __builtin_HEXAGON_V6_lo_128B(p01), -8);
    __dw_vp q1 = __builtin_HEXAGON_V6_vshuffvdd_128B(__builtin_HEXAGON_V6_hi_128B(p23), __builtin_HEXAGON_V6_hi_128B(p01), -8);
    __dw_v* o = (__dw_v*)(y + 128 * b);
    o[0] = __builtin_HEXAGON_V6_lo_128B(q0); o[1] = __builtin_HEXAGON_V6_hi_128B(q0);
    o[2] = __builtin_HEXAGON_V6_lo_128B(q1); o[3] = __builtin_HEXAGON_V6_hi_128B(q1);
  }
}
// (C, H, W) unsigned values -> flat padded byte planes [C][Lin]: every plane pre-filled with its pad value, the image rows copied to
// rows pt.. / columns pl.. of the Hp x Wp image; the low byte and (for 16-bit values) the high byte as separate planes
static inline void __dw_prep8(unsigned char* restrict lo, const unsigned char* restrict src, int H, int W, int Lin, int Wp, int pt, int pl, int pv) {
  __dw_v fill = __builtin_HEXAGON_V6_lvsplatw_128B(pv * 0x01010101);
  for (int i = 0; i < Lin; i += 128) *(__dw_vu*)(lo + i) = fill;
  for (int y = 0; y < H; y++) {
    unsigned char* d = lo + (pt + y) * Wp + pl; const unsigned char* r = src + y * W;
    for (int x = 0; x < W; x++) d[x] = r[x];
  }
}
static inline void __dw_prep16(unsigned char* restrict lo, unsigned char* restrict hi, const unsigned short* restrict src, int H, int W, int Lin, int Wp,
                               int pt, int pl, int pv) {
  __dw_v fl = __builtin_HEXAGON_V6_lvsplatw_128B((pv & 255) * 0x01010101), fh = __builtin_HEXAGON_V6_lvsplatw_128B((pv >> 8) * 0x01010101);
  for (int i = 0; i < Lin; i += 128) { *(__dw_vu*)(lo + i) = fl; *(__dw_vu*)(hi + i) = fh; }
  for (int y = 0; y < H; y++) {
    unsigned char* dl = lo + (pt + y) * Wp + pl; unsigned char* dh = hi + (pt + y) * Wp + pl; const unsigned short* r = src + y * W;
    for (int x = 0; x < W; x++) { unsigned v = r[x]; dl[x] = v; dh[x] = v >> 8; }
  }
}
"""

def _hmx_qadd_consts(ra:float, rb:float, fixed:float) -> tuple:
  # the fixed-point form of ORT's add (onnxsim hmx_gemm/runner/rn_load.h): v * 2^F = a*ra*2^F + b*rb*2^F + fixed*2^F from
  # 24-bit mantissas in 12-bit halves, and the window: our truncations (< 3 units) + half an ulp of each of ORT's 4 fp32 roundings
  import math
  bound = 255.0 * (ra + rb) + abs(fixed) + 1
  F = min(21, math.floor(math.log2(2.0 ** 30 / bound)))
  (fa, ea), (fb, eb) = math.frexp(ra), math.frexp(rb)
  ma, mb = round(math.ldexp(fa, 24)), round(math.ldexp(fb, 24))
  sa, sb = -(ea - 24) - F, -(eb - 24) - F
  if not (0 <= sa <= 12 and 0 <= sb <= 12): raise ValueError(f"QLinearAdd scale ratios {ra} / {rb} out of the supported range")
  fq = round(math.ldexp(fixed, F))
  ulp = lambda x: math.ldexp(1.0, math.floor(math.log2(x)) - 23)
  win = math.ceil(3.0 + math.ldexp(0.5 * (ulp(255.0 * ra) + ulp(255.0 * rb) + ulp(255.0 * ra + abs(fixed) + 1) + ulp(bound)), F)) + 2
  return (ma >> 12, ma & 4095, mb >> 12, mb & 4095, sa, sb, fq, F, win)

def hmx_qlinear_add(a, b, ra:float, rb:float, fixed:float):
  """ORT's QLinearAdd on uint8 a, b (same shape; ra, rb, fixed as ORT computes them in fp32): exactly
  clamp(rne(rb*b + (ra*a + fixed)), 0, 255), as one DSP kernel over 2 KB chunks. numel % 128 == 0."""
  import struct
  from tinygrad import Tensor
  from tinygrad.uop.ops import KernelInfo
  f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]
  ra, rb, fixed = f32(ra), f32(rb), f32(fixed)
  n = a.numel()
  assert a.dtype == b.dtype == dtypes.uint8 and b.numel() == n and n % 128 == 0, "uint8 inputs of the same size, a multiple of 128"
  c = ", ".join(str(x) for x in _hmx_qadd_consts(ra, rb, fixed))
  fl = lambda x: f"{x.hex()}f" if x != 0 else "0.0f"
  nv = n // 128
  def kern(Y, A, B):
    Y, A, B = Y.flatten(), A.flatten(), B.flatten()
    i = UOp.range((n + 2047) // 2048, 0)
    cu = UOp(Ops.CUSTOM, dtypes.void, (Y.index(i * 2048), A.index(i * 2048), B.index(i * 2048), i),
             arg=f"__hmx_qadd_chunk({{0}}, {{1}}, {{2}}, {nv}-16*{{3}} < 16 ? {nv}-16*{{3}} : 16, {fl(ra)}, {fl(rb)}, {fl(fixed)}, {c});")
    return cu.end(i).sink(arg=KernelInfo(name=f"qadd_{n}", opts_to_apply=()))
  y = Tensor.empty(*a.shape, dtype=dtypes.uint8, device=a.device)
  return Tensor.custom_kernel(y, a, b, fxn=kern)[0]

# raw-tile buffers (see __hmx_store_raw): fp16 buffers of 1024 k elements in layout HMX_TILE (Tensor.empty(..., layout=HMX_TILE),
# nn/onnx.py's attention S^T and P). The layout rides on the buffer (ParamArg.layout), not a view: tinygrad's matmul sees a row-major
# (rows, LD) matrix the HMX lowering redirects to the tiles, while the softmax between reads the same memory flat. (As a view, the
# key range's %2 split by pm_split_ranges had the tensor core tile the wrong axes.) The renderer lists them for the graph emitter
# (/* hmx-tile: j */), which places them at 2 KB in VTCM
HMX_TILE = "hmx_tile"
def _hmx_raw_param(p:UOp) -> bool:
  if p.op is not Ops.PARAM or p.layout != HMX_TILE: return False
  if p.dtype != dtypes.half or len(p.shape) != 1 or p.shape[0] % 1024: raise RuntimeError(f"{HMX_TILE} buffer must be fp16 of 1024 k elements")
  return True

def _hmx_raw_geom(idx:list[UOp], p:UOp, ranges:list[UOp]):
  # row r's index idx[r] = idx[0] + r LD, (size - tail) / LD rows: -> (LD, row tiles), else None
  d = [_hmx_const_delta(lambda env, ii=ii: None if (a:=_hmx_eval(ii, env)) is None or (z:=_hmx_eval(idx[0], env)) is None else a - z, ranges)
       for ii in idx]
  if d[1] is None or d[1] <= 0 or d[1] % 32 or any(x != r * d[1] for r, x in enumerate(d)): return None
  n = p.shape[0]
  return (d[1], n // d[1] // 32) if n % (32 * d[1]) == 0 else None

def _hmx_raw_b(rows, kr:UOp, loops:tuple, ranges:list[UOp]):
  # a B operand in a raw-tile buffer, row r of K tile k and N tile n at (32 k + r) LD + 32 n with n a tile loop -> (PARAM,
  # that loop, row tiles); None if B isn't raw-tile; RuntimeError if it is but not in that form (its natural load would be wrong)
  p = _hmx_param(rows[0][0].src[0])
  if not _hmx_raw_param(p): return None
  if any(b or len(v.src[0].src) < 2 or _hmx_param(v.src[0]) is not p for v, b in rows) or \
     (g:=_hmx_raw_geom([v.src[0].src[1] for v, _ in rows], p, ranges)) is None:
    raise RuntimeError("HMX raw-tile B operand in an unsupported form")
  i0 = rows[0][0].src[0].src[1]
  for lv in loops[:2]:
    if _hmx_const_delta(lambda env: None if (a:=_hmx_eval(i0, env)) is None else a - 32 * env[kr] * g[0] - 32 * env[lv], ranges) == 0:
      return p, lv, g[1]
  raise RuntimeError("HMX raw-tile B operand in an unsupported form")

def _hmx_raw_lin(i0:UOp, g:tuple, ranges:list[UOp]):
  # a raw output tile's place (b rows / 32 + a) 1024 as base + sum(c r) over the loops r, from its first row's index i0 = 32 LD a
  # + 32 b with a and b linear in the loops -> (base, [(range, c)]), None if not of that form (the store divides instead)
  ld, rt = g
  z = {r: 0 for r in ranges}
  if (b0:=_hmx_eval(i0, z)) is None: return None
  coef = []
  for r in ranges:
    if (d:=_hmx_eval(i0, {**z, r: 1})) is None: return None
    if (d:=d - b0): coef.append((r, d))
  if _hmx_const_delta(lambda env: None if (v:=_hmx_eval(i0, env)) is None else v - sum(c * env[r] for r, c in coef), ranges) != b0: return None
  # every term within one of the two: whole row tiles (multiples of 32 LD), or column tiles that never carry into the next row
  # tile (the column part's largest value below LD)
  if b0 % 32 or b0 < 0: return None
  colmax = b0 % (32 * ld) + sum(c * int(r.vmax) for r, c in coef if c % (32 * ld))
  if any(c < 0 or c % 32 for _, c in coef) or colmax >= ld or (b0 % (32 * ld)) % 32: return None
  out = [(r, c // (32 * ld) * 1024 if c % (32 * ld) == 0 else c // 32 * rt * 1024) for r, c in coef]
  return (b0 // (32 * ld) * 1024 + (b0 % (32 * ld)) // 32 * rt * 1024, out)

HMX_DEFER = getenv("HMX_DEFER", 1)
def _hmx_deferred(mac0:str, mac1:str|None) -> str:
  # one output tile (pair) stored to the free slot pair and left pending; the previous pending one converted after the next load
  # pair is issued (HMX_DEFER=1: after the first, 2: after the second). Row pointers are the CUSTOM's srcs {0}..{31}
  f, rows = " __hmx_flush();", "".join(f" __hmx_pr[{i}] = {{{i}}};" for i in range(32))
  if mac1 is None: return f"{mac0}{f} const __fp16* _p = __hmx_store_d(0);{rows} __hmx_pend(1, _p, 0);"
  return (f"{mac0}{f if HMX_DEFER == 1 else ''} const __fp16* _p = __hmx_store_d(0);{mac1}{f if HMX_DEFER != 1 else ''}"
          f" const __fp16* _q = __hmx_store_d(1);{rows} __hmx_pend(2, _p, _q);")

def _hmx_bail(uops, why:int):
  if getenv("HMX_DEBUG"): print(f"hmx_acc rewrite skipped (check {why})")
  return uops, False

def _hmx_acc_rewrite(uops:list[UOp]) -> tuple[list[UOp], bool]:
  pos = {u:i for i,u in enumerate(uops)}
  users: dict[UOp, list[UOp]] = {}
  for u in uops:
    for x in u.src: users.setdefault(x, []).append(u)
  written = {_hmx_param(u.src[0]) for u in uops if u.op is Ops.STORE}
  first = next((k for k,u in enumerate(uops) if u.op is Ops.WMMA), None)
  ranges = [u for u in uops if u.op is Ops.RANGE]
  loops = _hmx_tile_loops(uops, first) if first is not None else None
  call_start = False
  span: dict[UOp, tuple] = {}
  drop: set[UOp] = set()
  before: dict[int, list[UOp]] = {}
  after: dict[int, list[UOp]] = {}
  replace: dict[UOp, UOp] = {}
  swap_out: list[bool] = []  # the int8 path's loop-order choice (planned for what fits in the VTCM tile pool)
  rawo: set[UOp] = set()  # raw-tile outputs whose VTCM test (__hmx_rv, a local) is set at the start of the call
  begun: list[bool] = []
  deferred: list[bool] = []  # an output path converts its tiles late (HMX_DEFER): flush the last one at the end of the call
  for w in uops:
    if w.op is Ops.WMMA and w.arg[0] == (32, 64, 32) and w.arg[1] == dtypes.uint8 and getenv("HMX_I8", 1):
      r = _hmx_i8_rewrite(w, uops, pos, users, drop, before, after, replace, swap_out)
      if r is not None: return _hmx_bail(uops, r)
      continue
    if w.op is not Ops.WMMA or w.arg[1] != dtypes.half: continue
    ra, rb = _hmx_rows(w.src[0]), _hmx_rows(w.src[1])
    if ra is None or rb is None: return _hmx_bail(uops, 1)
    # the reduce loop: the innermost REDUCE RANGE whose END encloses the WMMA. None when K is a single tile (e.g. an
    # attention score q . k^T with head_dim 32): then the tile op runs once, begun right before the WMMA and stored after
    # its accumulator stores (an enclosing output-tile loop must not be mistaken for the reduction)
    ends = [e for e in uops if e.op is Ops.END and len(e.src) > 1 and e.src[1].op is Ops.RANGE and e.src[1].arg[-1] == AxisType.REDUCE
            and pos[e.src[1]] < pos[w] < pos[e]]
    e = min(ends, key=lambda e: pos[e]-pos[e.src[1]]) if ends else None
    # consumers: lane INDEXes of w -> STACKs -> STOREs into the accumulator array
    stores = []
    for lane in users.get(w, []):
      if _hmx_lane(lane) is None: return _hmx_bail(uops, 3)
      for st in users.get(lane, []):
        if st.op is not Ops.STACK or any((l:=_hmx_lane(x)) is None or l[0] is not w for x in st.src): return _hmx_bail(uops, 4)
        for so in users.get(st, []):
          if so.op is not Ops.STORE or so.src[1] is not st: return _hmx_bail(uops, 5)
          if so not in stores: stores.append(so)
    if not stores: return _hmx_bail(uops, 6)
    # dead after the rewrite: the three 1024-lane operands, their lanes, the accumulator loads feeding C, the old stores
    c_loads = {l[0] for x in w.src[2].src if (l:=_hmx_lane(x)) is not None}
    if w.src[2].op is not Ops.STACK or any(l.op is not Ops.LOAD for l in c_loads): return _hmx_bail(uops, 7)
    dead = {w, *w.src[:3], *w.src[0].src, *w.src[1].src, *w.src[2].src, *c_loads}
    for so in stores: dead |= {so, so.src[1], *so.src[1].src}
    if any(any(v not in dead and v.op not in (Ops.GROUP, Ops.END) for v in users.get(d, [])) for d in dead): return _hmx_bail(uops, 8)
    drop |= dead
    end_at = pos[e] if e is not None else max(pos[so] for so in stores)  # where the reduction is complete
    # once per call, ahead of everything (a store resets the accumulator, on the HMX and in HMX_REF alike): before every output
    # tile it was a static's test per tile, ~2 of the ~12 scalar packets between attention S^T's tiles
    if not begun: before.setdefault(0, []).append(UOp(Ops.CUSTOM, dtypes.void, (), "__hmx_begin();"))
    begun.append(True)
    rows = ra + rb
    vals = list(dict.fromkeys(v for v, _ in rows))
    if all(v.op is Ops.LOAD and len(v.src) == 1 and all(u in dead or u.op in (Ops.GROUP, Ops.END) for u in users.get(v, [])) for v in vals):
      # plain vector loads: pack straight from the row pointers with HVX (the loaded values themselves become dead)
      drop |= set(vals)
      ptr = [f"({{{vals.index(v)}}}+{b})" if b else f"{{{vals.index(v)}}}" for v, b in rows]
      pa = "".join(f" __hmx_pack2(_a+{64*q}, {ptr[2*q]}, {ptr[2*q+1]});" for q in range(16))
      pb = "".join(f" __hmx_pack2(_b+{64*q}, {ptr[32+2*q]}, {ptr[33+2*q]});" for q in range(16))
      srcs = tuple(v.src[0] for v in vals)
      # operands the kernel never writes are memoized in VTCM by their first row pointer (A repeats across the N tiles)
      ro = [all(_hmx_param(v.src[0]) not in written for v, _ in r) for r in (ra, rb)]
      # the reduce loop's variable and trip count; no reduce loop: K index 0, one K tile (the placeholder slot is then
      # filled with an already-rendered uop and never referenced)
      kr, kt = (f"{{{len(srcs)}}}", int(e.src[1].vmax) + 1) if e is not None else ("0", 1)
      def cached(x, n, key, dst, pack):
        if kt > n: return pack  # fewer slots than K tiles: no set per K index, just pack
        return (f" __fp16* _c{dst} = __hmx_lookup(__hmx_tag_{x}, __hmx_rr_{x}, __hmx_c{x}, {key}, {kr}, {min(n // kt, 8)}, &_s);"
                f" if (_c{dst}) _{dst} = _c{dst}; else {{{{ _{dst} = _s;{pack} }}}}")
      if loops is not None:
        # exact, tag-free: an operand's tiles are indexed by the loops its address depends on; pack on the first iteration of
        # the others (outer/inner as rendered, i.e. after the interchange)
        outer, inner = (loops[1], loops[0]) if loops[2] else (loops[0], loops[1])
        ti = int(inner.vmax) + 1
        on, iname = f"{{{len(srcs)+1}}}", f"{{{len(srcs)+2}}}"
        def exact(r, n, x, pack, acc=None, off=0):
          # slots contiguous in K for each tile index, so one spanning load pair can read them after the loop. Returns (code,
          # the panel base expression, slots used); acc / off: the slot accessor and first slot (B in A's pool: "ca", A's use)
          acc, o = acc or f"c{x}", f"{off}+" if off else ""
          deps = {l for l in (outer, inner) if _hmx_uses(r[0][0].src[0], l)}
          st = _hmx_stride(kt)
          if deps == {inner} and st * ti <= n: base, cond, used = f"{o}({iname})*{st}", f"({on})==0", st * ti
          elif deps == {outer} and 2 * st <= n and _hmx_pairable(r, outer, ranges):
            # adjacent outer tiles share every 128-byte row line: pack tiles n, n+1 together on even n (vshuff of full rows)
            p0 = 0 if x == "a" else 32
            pk = "".join(f" __hmx_pack2x2(_{x}+{64*q}, _{x}+{1024*st+64*q}, {ptr[p0+2*q]}, {ptr[p0+2*q+1]});" for q in range(16))
            if _hmx_uniform_rows(r, ranges): pk = f" __hmx_pack2x2_blk(_{x}, _{x}+{1024*st}, {ptr[p0]}, {ptr[p0+1]});"
            pf = (f" if (({kr})==0) __hmx_prefetch_rows({ptr[p0]}, {ptr[p0+1]}, {128*kt});" if x == "a" else
                  f" if (({kr})==0) __hmx_prefetch_panel2({ptr[p0]}, {ptr[p0+1]}, {32*kt}, "
                  f"{'(' + on + ')+2<' + str(int(outer.vmax)+1) + ' ? ((' + on + ')==0 ? 1 : 2) : 0' if getenv('HMX_PF_AHEAD', 1) else 0});")
            return (f" _{x} = __hmx_{acc}({o}({on})%2*{st}+({kr})); if (({iname})==0 && ({on})%2==0) {{{{{pf}{pk} }}}}",
                    f"{o}({on})%2*{st}", 2 * st)
          elif deps == {outer} and x == "a" and 2 * st <= n and getenv("HMX_A_DBL", 1):
            # A's two slot sets alternate by row tile: packing row tile n+1 doesn't overwrite the tiles row tile n's last
            # products may still be reading
            base, cond, used = f"{o}({on})%2*{st}", f"({iname})==0", 2 * st
          elif deps == {outer} and kt <= n: base, cond, used = f"{off}", f"({iname})==0", st
          elif not deps and kt <= n: base, cond, used = f"{off}", f"({on})==0 && ({iname})==0", st
          else: return None
          p0, p1 = (ptr[0], ptr[1]) if x == "a" else (ptr[32], ptr[33])
          # the whole K panel, on its first fill: A = 32 rows x K columns, B = K rows x 32 columns
          pf = (f" if (({kr})==0) __hmx_prefetch_rows({p0}, {p1}, {64*kt});" if x == "a" else
                f" if (({kr})==0) __hmx_prefetch_panel({p0}, {p1}, {32*kt});")
          pack = pack.replace(f' __hmx_prefetch_next({p0}, {p1});', '')
          if x == "a" and deps == {outer} and kt > 1 and getenv("HMX_PF_A_NEXT", 1):
            # and the next row tile's panel, right after this one's (which it replaces: one l2fetch at a time -- this row tile's
            # came in as the previous one's "next"), streaming in while this row tile's products run
            nx = f"({p0})+32*(({p1})-({p0}))"
            pf += f" if (({kr})==0 && ({on})+1<{int(outer.vmax)+1}) __hmx_prefetch_rows({nx}, {nx}+(({p1})-({p0})), {64*kt});"
          if x == "a" and e is not None and kt % 2 == 0 and getenv("HMX_PACK_K2", 1) and _hmx_kpairable(r, e.src[1], ranges):
            # A's K tiles k, k+1 (k even) from the same aligned 128-byte row lines: one vshuff per row pair for both, no unaligned
            # loads (per K tile it was two rotated loads and a shuffle). With A's slot sets alternating (HMX_A_DBL): 0.8 of the
            # BEVFormer decoder's 34.2 ms on the V69
            pk = "".join(f" __hmx_pack2x2(_a+{64*q}, _a+{1024+64*q}, {ptr[2*q]}, {ptr[2*q+1]});" for q in range(16))
            # rows at one stride: the block helper, eight row loads in flight before their shuffles (one at a time, each load's
            # latency was exposed: ~30 ns per row pair from L2, ~7 from VTCM)
            if _hmx_uniform_rows(r, ranges): pk = f" __hmx_pack2x2_blk(_a, _a+1024, {ptr[0]}, {ptr[1]});"
            pack = " if ((" + kr + ")%2==0) {{" + pk + " }}"
          return (f" _{x} = __hmx_{acc}({base}+({kr})); if ({cond}) {{{{{pf}{pack} }}}}", base, used)
        eb_acc = "cb"
        rawb = _hmx_raw_b(rb, e.src[1], loops, ranges) if e is not None else None
        if rawb is None and _hmx_raw_param(_hmx_param(rb[0][0].src[0])): raise RuntimeError("HMX raw-tile B operand without a K loop")
        if rawb is not None:
          # B read as raw tiles, in place (no packing): one spanning load pair per output tile from its K panel
          if loops[4] is not None:
            # one output-tile loop (loops = (the reduce, the tile loop)): A, indexed by K only, packed on the first tile
            if not ro[0] or _hmx_uses(ra[0][0].src[0], inner) or kt > _HMX_CA: raise RuntimeError("HMX raw-tile B operand: A not cacheable")
            # (its whole K panel L2-prefetched on the first fill, as exact() does: without, P V's V^T rows from DDR were ~35 of its
            # 47 us per head, one miss per 64-byte row piece)
            pf = f" if (({kr})==0) __hmx_prefetch_rows({ptr[0]}, {ptr[1]}, {64*kt});"
            ea = (f" _a = __hmx_ca({kr}); if (({iname})==0) {{{{{pf}{pa} }}}}", "0", kt)
          elif not ro[1] or (ea:=exact(ra, _HMX_CA, "a", pa)) is None: raise RuntimeError("HMX raw-tile B operand: A not cacheable")
          last_param = max(pos[x] for x in uops if x.op is Ops.PARAM)
          after.setdefault(last_param, []).append(UOp(Ops.CUSTOM, dtypes.void, (rawb[0],), "__hmx_rawb = (__fp16*){0};"))
          lv = on if rawb[1] is outer else iname
          span[w] = (ea[1], f"__hmx_rawb+({lv})*{rawb[2]*1024}", kt, outer, inner, on, iname, "raw", _hmx_stride(kt), False,
                     int(outer.vmax) + 1, False, ti)
          ea, eb = ea[0], ""
        elif HMX_VTCM_KB > 256 and ro[0] and ro[1]:
          # one pool (the B slots follow A's): A takes what it needs, B the rest from the next 32-slot boundary; if B doesn't
          # fit, back to the fixed split (B then goes through its tag cache)
          ea = exact(ra, _HMX_CA + _HMX_CB, "a", pa)
          eb = exact(rb, _HMX_CA + _HMX_CB - round_up(ea[2], 32), "b", pb, "ca", round_up(ea[2], 32)) if ea else None
          if eb: eb_acc = "ca"
          else: ea, eb = exact(ra, _HMX_CA, "a", pa), exact(rb, _HMX_CB, "b", pb)
        else:
          ea = exact(ra, _HMX_CA, "a", pa) if ro[0] else None
          eb = exact(rb, _HMX_CB, "b", pb) if ro[1] else None
        if w in span: pass
        elif ea and eb:
          # K tiles stay in VTCM: no load pair per K block, one spanning pair after the loop (see the output statement)
          span[w] = (ea[1], eb[1], kt, outer, inner, on, iname, eb_acc, _hmx_stride(kt), "%2*" in eb[1], int(outer.vmax) + 1,
                     eb[1].endswith(f"({iname})*{_hmx_stride(kt)}"), ti)
          ea, eb = ea[0], eb[0]
        else: ea, eb = ea and ea[0], eb and eb[0]
        if w in span and span[w][7] == "raw": pa, pb = ea, ""
        else: pa, pb = ea or (cached("a", _HMX_CA, ptr[0], "a", pa) if ro[0] else pa), eb or (cached("b", _HMX_CB, ptr[32], "b", pb) if ro[1] else pb)
        srcs = srcs + (e.src[1] if e is not None else outer, outer, inner)
      else:
        if ro[0]: pa = cached("a", _HMX_CA, ptr[0], "a", pa)
        if ro[1]: pb = cached("b", _HMX_CB, ptr[32], "b", pb)
        if any(ro) and e is not None: srcs = srcs + (e.src[1],)
      if any(ro): call_start = True
      # the next K block of B (and of A while it's still being packed) is fetched into L2 while this one packs; the exact
      # cache paths prefetch whole panels on their first fill instead (a per-K-block l2fetch there cost ~12% of the call)
      if w not in span: pb = f" __hmx_prefetch_next({ptr[32]}, {ptr[33]});" + pb
      # A: its whole K panel (32 rows x K) on the first K block. __hmx_prefetch_next fetches the tile 32 rows down -- B's next K
      # block, but for A the next row tile, used only after the N loop: an A read once (attention's P @ V, P a 13.8 MB product
      # packed from DDR) went at ~2 GB/s
      pfa = (f" if (({kr})==0) __hmx_prefetch_rows({ptr[0]}, {ptr[1]}, {64*kt});" if HMX_PF_A_ROWS and e is not None and (loops is not None or any(ro)) else
             f" __hmx_prefetch_next({ptr[0]}, {ptr[1]});")
      pa = pfa + pa if not ro[0] else pa.replace("{{ _a = _s;", "{{ _a = _s;" + pfa, 1)
    elif all(v.max_numel() == 32 for v, _ in rows):
      pa = "".join(f" *(__hmx_h64*)(_a+{64*q}) = __builtin_shufflevector({{{2*q}}},{{{2*q+1}}},{_ILV});" for q in range(16))
      pb = "".join(f" *(__hmx_h64*)(_b+{64*q}) = __builtin_shufflevector({{{32+2*q}}},{{{33+2*q}}},{_ILV});" for q in range(16))
      srcs = tuple(v for v, _ in rows)
    else: return _hmx_bail(uops, 10)
    replace[w] = UOp(Ops.CUSTOM, dtypes.void, srcs, "{{ __fp16* _a = __hmx_sa(); __fp16* _b = __hmx_sb(); __fp16* _s = 0; (void)_s;"+pa+pb+
                     (" (void)_a; (void)_b; }}" if w in span else " __hmx_mac(_a, _b); }}"))
    def span_mac(srcs0:tuple) -> tuple[str, tuple]:
      # after the loop: the spanning load pair(s) over all K tiles, rendered with the tile loops' indices
      if w not in span: return "", ()
      ab, bb, kt_, o_, i_, on_, in_, bacc = span[w][:8]
      for k_, v_ in ((on_, "{%d}" % len(srcs0)), (in_, "{%d}" % (len(srcs0)+1))): ab, bb = ab.replace(k_, v_), bb.replace(k_, v_)
      if bacc == "raw": return f" __hmx_mac_span_raw(__hmx_ca({ab}), {bb}, {kt_});", (o_, i_)
      return f" __hmx_mac_span(__hmx_ca({ab}), __hmx_{bacc}({bb}), {kt_});", (o_, i_)
    # after the loop: one store, then each accumulator-array vector = the same lanes of the output tile
    outs = []
    for k, so in enumerate(stores):
      lanes = [l[1] for x in so.src[1].src if (l:=_hmx_lane(x)) is not None]
      if len(lanes) == 128 and all(0 <= l < 1024 for l in lanes) and len({l//128 for l in lanes}) <= 2:
        blks = sorted({l//128 for l in lanes})
        b0, b1 = blks[0], blks[-1]
        if lanes == [b0*128 + 64*q + 2*j + i for q in range(2) for i in range(2) for j in range(32)]:
          # four consecutive rows, in order (the accumulator array is row-major): one vdealh per HVX register
          outs.append(f" __hmx_deal2((__fp16*){{{k}}}, _p+{b0*128});")
          continue
        idx = ",".join(str(l - b0*128 if l//128 == b0 else 128 + l - b1*128) for l in lanes)
        outs.append(f" *(__hmx_h128*){{{k}}} = __builtin_shufflevector(_o[{b0}], _o[{b1}], {idx});")
      else:  # a vector as wide as the store (a single-K-tile op stores straight to the output, 32 lanes per row)
        vt = {32: "__hmx_h32", 64: "__hmx_h64", 128: "__hmx_h128"}.get(len(lanes))
        if vt is None: return _hmx_bail(uops, 11)
        outs.append(f" *({vt}*){{{k}}} = ({vt}){{{{{','.join(f'_p[{l}]' for l in lanes)}}}}};")
    def raw_store(rowptr:list[UOp], at:int) -> bool:
      # the output is a raw-tile buffer: the tile goes out as it is (__hmx_store_raw), at its raw place
      p = _hmx_param(rowptr[0])
      if not _hmx_raw_param(p): return False
      if any(r.op not in (Ops.INDEX, Ops.SHRINK) or len(r.src) < 2 for r in rowptr) or \
         (g:=_hmx_raw_geom([r.src[1] for r in rowptr], p, ranges)) is None: raise RuntimeError("HMX raw-tile output in an unsupported form")
      sm, sx = span_mac((rowptr[0], p))
      if (lin:=_hmx_raw_lin(rowptr[0].src[1], g, ranges)) is not None:
        # the tile's raw place straight from the loops (row tile a = i / 32 LD, column tile b = i % LD / 32, each linear in them)
        # and the VTCM test hoisted: S^T's per-tile divides and range checks were ~25 scalar packets between the HMX's store and
        # its next load pair, 50 us per head where the hand S loop takes 22 (BEVFormer's 30 x 30 tiles, V69)
        base, coef = lin
        off = "+".join([str(base)] + [f"({{{2+len(sx)+j}}})*{c}" for j, (_, c) in enumerate(coef)])
        code = f"{{{{{sm} __hmx_store_rawv((__fp16*){{1}} + {off}, __hmx_rv); }}}}"
        if p not in rawo:
          rawo.add(p)
          last_param = max(pos[x] for x in uops if x.op is Ops.PARAM)
          vt = f"const int __hmx_rv = __hmx_vt({{0}}, {2*p.shape[0]}u);"
          after.setdefault(last_param, []).append(UOp(Ops.CUSTOM, dtypes.void, (p,), vt))
        after.setdefault(at, []).extend(([rowptr[0]] if rowptr[0] not in pos else []) +
                                        [UOp(Ops.CUSTOM, dtypes.void, (rowptr[0], p)+sx+tuple(r for r, _ in coef), code)])
        return True
      code = (f"{{{{{sm} {{{{ int _o = (int)({{0}} - (__fp16*){{1}}); __hmx_store_raw((__fp16*){{1}} + "
              f"((_o / {32*g[0]}) + (_o % {g[0]}) / 32 * {g[1]}) * 1024); }}}} }}}}")
      after.setdefault(at, []).extend(([rowptr[0]] if rowptr[0] not in pos else []) + [UOp(Ops.CUSTOM, dtypes.void, (rowptr[0], p)+sx, code)])
      return True
    def one_tile(sm:str, pairs:str) -> str:
      # a single output tile per spanning load pair, its rows converted after the next tile's loads are issued (HMX_DEFER): converted
      # at once, the thread waited out each tile's products first (attention's P V, one output tile per 30 K tiles: 44 -> ~20 us)
      if not (HMX_DEFER and sm and getenv("HMX_DEFER_ONE", 1)): return "{{"+sm+" const __fp16* _p = __hmx_store();"+pairs+" }}"
      deferred.append(True)
      return "{{" + _hmx_deferred(sm, None) + " }}"
    def pair_raw(rowptr:list[UOp]) -> tuple[str, tuple]|None:
      # a raw-tile B (one K panel per N tile, read in place): on even N tiles compute n and n+1 (the next panel) and convert the
      # pair into full 128-byte rows (one deal per row pair); converted alone, a tile's half rows were predicated stores, ~10 us
      # of attention's P V per head (HMX_OUTPAIR_RAW)
      if not (w in span and span[w][7] == "raw" and HMX_DEFER and getenv("HMX_OUTPAIR_RAW", 1)): return None
      ab, bb, kt_, o_, i_, on_, in_ = span[w][:7]
      if (m:=re.search(r"\)\*(\d+)$", bb)) is None: return None
      lp, nl, NT = (o_, on_, span[w][10]) if on_ in bb else (i_, in_, span[w][12])
      if NT < 2 or not _hmx_ptr_pairable(rowptr, lp, ranges): return None
      n0, n1 = "{%d}" % len(rowptr), "{%d}" % (len(rowptr)+1)
      ab, bb = ab.replace(on_, n0).replace(in_, n1), bb.replace(on_, n0).replace(in_, n1)
      nv = n0 if nl == on_ else n1
      mac0 = f" __hmx_mac_span_raw(__hmx_ca({ab}), {bb}, {kt_});"
      mac1 = f" __hmx_mac_span_raw(__hmx_ca({ab}), {bb}+{m.group(1)}, {kt_});"
      deferred.append(True)
      return (f"{{{{ if (({nv})%2==0 && ({nv})+1<{NT}) {{{{{_hmx_deferred(mac0, mac1)} }}}}"
              f" else if (({nv})%2==0) {{{{{_hmx_deferred(mac0, None)} }}}} }}}}", (o_, i_))
    def pair_inner(rowptr:list[UOp]) -> tuple[str, tuple]|None:
      # every B tile cached, indexed by the inner tile loop (attention's S^T = K Q^T: one K tile, 30 x 30 output tiles): on
      # even inner tiles compute tiles n, n+1 (B's next slot) and write full 128-byte rows (__hmx_outp); odd ones have nothing
      # left to do. The first outer pass packs B tile n+1 only in iteration n+1, so it stores tile by tile
      if not (w in span and span[w][11] and bool(getenv("HMX_OUTPAIR", 1)) and _hmx_ptr_pairable(rowptr, span[w][4], ranges)):
        return None
      ab, bb, kt_, o_, i_, on_, in_, bacc, st_ = span[w][:9]
      n0, n1 = "{%d}" % len(rowptr), "{%d}" % (len(rowptr)+1)
      ab, bb = ab.replace(on_, n0).replace(in_, n1), bb.replace(on_, n0).replace(in_, n1)
      mac0 = f" __hmx_mac_span(__hmx_ca({ab}), __hmx_{bacc}({bb}), {kt_});"
      mac1 = f" __hmx_mac_span(__hmx_ca({ab}), __hmx_{bacc}({bb}+{st_}), {kt_});"
      pp = "".join(f" __hmx_outp({{{2*q}}}, {{{2*q+1}}}, _p+{64*q}, _q+{64*q});" for q in range(16))
      one = f"{{{{{mac0} const __fp16* _p = __hmx_store();" + "".join(f" __hmx_out2({{{2*q}}}, {{{2*q+1}}}, _p+{64*q});" for q in range(16)) + " }}"
      if HMX_DEFER:
        deferred.append(True)
        two, one = _hmx_deferred(mac0, mac1), "{{" + _hmx_deferred(mac0, None) + " }}"
        return (f"{{{{ if (({n0})>0) {{{{ if (({n1})%2==0 && ({n1})+1<{span[w][12]}) {{{{{two} }}}} else if (({n1})%2==0) {one} }}}}"
                f" else {one} }}}}", (o_, i_))
      return (f"{{{{ if (({n0})>0) {{{{ if (({n1})%2==0 && ({n1})+1<{span[w][12]}) {{{{{mac0} const __fp16* _p = __hmx_store();{mac1}"
              f" const __fp16* _q = __hmx_store2();{pp} }}}} else if (({n1})%2==0) {one} }}}} else {one} }}}}", (o_, i_))
    if (direct:=_hmx_direct_out(uops, pos, users, end_at, stores)) is not None:
      # the accumulator array is only copied to an output buffer after the loop: write the tile rows there directly
      rowptr, gone = direct
      drop |= gone
      if raw_store(rowptr, max(pos[g] for g in gone if g.op is Ops.STORE)): continue
      pairs = "".join(f" __hmx_out2({{{2*q}}}, {{{2*q+1}}}, _p+{64*q});" for q in range(16))
      if getenv("HMX_DEBUG"): print("outpair:", w in span, w in span and span[w][9], w in span and span[w][1], [(p.op, len(p.src)) for p in rowptr[:2]],
                                    w in span and _hmx_ptr_pairable(rowptr, span[w][3], ranges))
      if w in span and span[w][9] and bool(getenv("HMX_OUTPAIR", 1)) and _hmx_ptr_pairable(rowptr, span[w][3], ranges):
        # B tiles n, n+1 are packed together on even n: compute both output tiles there (two spanning load pairs, two
        # stores to VTCM) and write full 128-byte rows; odd n has nothing left to do; an unpaired last tile stores alone
        ab, bb, kt_, o_, i_, on_, in_, bacc, st_, _, ON = span[w][:11]
        n0, n1 = "{%d}" % len(rowptr), "{%d}" % (len(rowptr)+1)
        ab, bb = ab.replace(on_, n0).replace(in_, n1), bb.replace(on_, n0).replace(in_, n1)
        mac0 = f" __hmx_mac_span(__hmx_ca({ab}), __hmx_{bacc}({bb}), {kt_});"
        mac1 = f" __hmx_mac_span(__hmx_ca({ab}), __hmx_{bacc}({bb}+{st_}), {kt_});"
        pp = "".join(f" __hmx_outp({{{2*q}}}, {{{2*q+1}}}, _p+{64*q}, _q+{64*q});" for q in range(16))
        code = (f"{{{{ if (({n0})%2==0 && ({n0})+1<{ON}) {{{{{mac0} const __fp16* _p = __hmx_store();{mac1} const __fp16* _q = __hmx_store2();{pp} }}}}"
                f" else if (({n0})%2==0) {{{{{mac0} const __fp16* _p = __hmx_store();{pairs} }}}} }}}}")
        if HMX_DEFER:
          deferred.append(True)
          code = (f"{{{{ if (({n0})%2==0 && ({n0})+1<{ON}) {{{{{_hmx_deferred(mac0, mac1)} }}}}"
                  f" else if (({n0})%2==0) {{{{{_hmx_deferred(mac0, None)} }}}} }}}}")
        at = max(pos[g] for g in gone if g.op is Ops.STORE)
        after.setdefault(at, []).extend([u for u in dict.fromkeys(rowptr) if u not in pos] +
                                        [UOp(Ops.CUSTOM, dtypes.void, tuple(rowptr)+(o_, i_), code)])
        continue
      if (pc:=pair_raw(rowptr) or pair_inner(rowptr)) is not None:
        at = max(pos[g] for g in gone if g.op is Ops.STORE)
        after.setdefault(at, []).extend([u for u in dict.fromkeys(rowptr) if u not in pos] +
                                        [UOp(Ops.CUSTOM, dtypes.void, tuple(rowptr)+pc[1], pc[0])])
        continue
      # where the last replaced store was: every row pointer expression is rendered by then
      at = max(pos[g] for g in gone if g.op is Ops.STORE)
      sm, sx = span_mac(tuple(rowptr))
      after.setdefault(at, []).extend([u for u in dict.fromkeys(rowptr) if u not in pos] +
                                      [UOp(Ops.CUSTOM, dtypes.void, tuple(rowptr)+sx, one_tile(sm, pairs))])
      continue
    row_of = {}
    for so in stores:  # stores that are exactly the tile's 32 rows (IDX(i, 0..31)): the HVX row-pair output
      lanes = [l[1] for x in so.src[1].src if (l:=_hmx_lane(x)) is not None]
      i = 2 * (lanes[0] // 64) + lanes[0] % 2 if lanes else -1
      if len(lanes) != 32 or lanes != [64*(i//2) + 2*j + i%2 for j in range(32)] or i in row_of: break
      row_of[i] = so.src[0]
    if sorted(row_of) == list(range(32)):
      rowptr = [row_of[i] for i in range(32)]
      if raw_store(rowptr, end_at): continue
      if (pc:=pair_raw(rowptr) or pair_inner(rowptr)) is not None:
        after.setdefault(end_at, []).append(UOp(Ops.CUSTOM, dtypes.void, tuple(rowptr)+pc[1], pc[0]))
        continue
      pairs = "".join(f" __hmx_out2({{{2*q}}}, {{{2*q+1}}}, _p+{64*q});" for q in range(16))
      sm, sx = span_mac(tuple(rowptr))
      after.setdefault(end_at, []).append(UOp(Ops.CUSTOM, dtypes.void, tuple(rowptr)+sx, one_tile(sm, pairs)))
      continue
    sm, sx = span_mac(tuple(so.src[0] for so in stores))
    after.setdefault(end_at, []).append(UOp(Ops.CUSTOM, dtypes.void, tuple(so.src[0] for so in stores)+sx,
      "{{"+sm+" __fp16* _p = __hmx_store(); __hmx_h128* _o = (__hmx_h128*)_p; (void)_o;"+"".join(outs)+" }}"))
  if any(w.op is Ops.WMMA and w.arg[1] == dtypes.uint8 for w in uops) and getenv("HMX_RQ", 1):
    nrq = _hmx_rq_rows(uops, users, drop, before, replace, pos)
    if getenv("HMX_DEBUG"): print(f"hmx requant rows: {nrq}")
  if not replace: return _hmx_bail(uops, 9)
  if call_start: before.setdefault(0, []).insert(0, UOp(Ops.CUSTOM, dtypes.void, (), "__hmx_call_start();"))
  out = []
  for i, u in enumerate(uops):
    out += before.get(i, [])
    if u in replace: out.append(replace[u])
    elif u not in drop: out.append(u)
    out += after.get(i, [])
  if deferred:
    fl = UOp(Ops.CUSTOM, dtypes.void, (), "__hmx_flush();")
    out = out[:-1] + [fl, out[-1]] if out and out[-1].op is Ops.SINK else out + [fl]
  if loops is not None and (swap_out[0] if swap_out else loops[2]): out = _hmx_interchange(out, loops[0], loops[1])
  return out, True

_HMX_EVAL = {Ops.ADD: lambda a,b: a+b, Ops.SUB: lambda a,b: a-b, Ops.MUL: lambda a,b: a*b, Ops.SHL: lambda a,b: a<<b,
             Ops.SHR: lambda a,b: a>>b, Ops.AND: lambda a,b: a&b, Ops.OR: lambda a,b: a|b, Ops.XOR: lambda a,b: a^b,
             Ops.CDIV: lambda a,b: int(a/b), Ops.CMOD: lambda a,b: a-b*int(a/b), Ops.MAX: max}
def _hmx_eval(u:UOp, env:dict):
  # integer value of an index expression with the loops in env set, or None
  if u.op is Ops.CONST: return u.arg
  if u.op is Ops.RANGE: return env.get(u)
  if u.op is Ops.CAST: return _hmx_eval(u.src[0], env)
  if u.op in _HMX_EVAL and len(u.src) == 2:
    a, b = _hmx_eval(u.src[0], env), _hmx_eval(u.src[1], env)
    return None if a is None or b is None else _HMX_EVAL[u.op](a, b)
  return None

def _hmx_const_delta(f, ranges:list[UOp]):
  # f(env) at a few sample points of the loops -> the one constant it always equals, else None
  vals = set()
  for smp in range(4):
    env = {r: (smp * 7 + 3 * n) % max(1, int(r.vmax)) for n, r in enumerate(ranges)}
    vals.add(f(env))
  return vals.pop() if len(vals) == 1 and None not in vals else None

def _hmx_pairable(rows, outer:UOp, ranges:list[UOp]) -> bool:
  # 32-lane row loads whose row stride is a multiple of 64 elements (128 bytes) and whose next outer tile is the next 32
  # columns: tile n (even) and n+1 then share each aligned 128-byte row line (buffers are 128-byte aligned)
  if any(b or v.max_numel() != 32 or len(v.src[0].src) < 2 for v, b in rows): return False
  i0, i1 = rows[0][0].src[0].src[1], rows[1][0].src[0].src[1]
  def diff(f):
    def g(env):
      a, b = f(env), _hmx_eval(i0, env)
      return None if a is None or b is None else a - b
    return _hmx_const_delta(g, ranges)
  stride, nxt = diff(lambda env: _hmx_eval(i1, env)), diff(lambda env: _hmx_eval(i0, {**env, outer: env[outer] + 1}))
  return stride is not None and stride % 64 == 0 and nxt == 32

def _hmx_kpairable(rows, kr:UOp, ranges:list[UOp]) -> bool:
  # A's next K tile is its next 32 columns on the same rows, and the even K tiles start on a 128-byte line (row 0 and the row
  # stride both multiples of 64 elements; buffers are 128-byte aligned): K tiles k, k+1 share each aligned row line
  if not _hmx_pairable(rows, kr, ranges): return False
  i0 = rows[0][0].src[0].src[1]
  return _hmx_const_delta(lambda env: None if (v:=_hmx_eval(i0, {**env, kr: 0})) is None else v % 64, ranges) == 0

def _hmx_quad_rows(rows, n:UOp, ranges:list[UOp]) -> bool:
  # 32-byte row windows whose row stride is a multiple of 128 bytes and whose next N tile (loop n) is the next 32 bytes: tiles
  # 4j .. 4j+3 share each aligned 128-byte row line (buffers are 128-byte aligned)
  if any(b or v.max_numel() != 32 or len(v.src[0].src) < 2 for v, b in rows): return False
  i0, i1 = rows[0][0].src[0].src[1], rows[1][0].src[0].src[1]
  def diff(f):
    def g(env):
      a, b = f(env), _hmx_eval(i0, env)
      return None if a is None or b is None else a - b
    return _hmx_const_delta(g, ranges)
  stride, nxt = diff(lambda env: _hmx_eval(i1, env)), diff(lambda env: _hmx_eval(i0, {**env, n: env[n] + 1}))
  return stride is not None and stride % 128 == 0 and nxt == 32

def _hmx_contig_rows(rows, ranges:list[UOp]) -> bool:
  # the operand's rows at a 32-byte stride from row 0, for any loop values: one contiguous 2 KB tile
  def addr(v, b):
    ix = v.src[0].src[1] if len(v.src) >= 1 and v.src[0].op in (Ops.INDEX, Ops.SHRINK) and len(v.src[0].src) >= 2 else None
    return (lambda env: None if ix is None or (a:=_hmx_eval(ix, env)) is None else a + b), (v.src[0].src[0] if ix is not None else None)
  a0, base0 = addr(*rows[0])
  if base0 is None: return False
  for r, (v, b) in enumerate(rows[1:], start=1):
    ar, base = addr(v, b)
    if base is not base0 or _hmx_const_delta(lambda env: None if (x:=ar(env)) is None or (y:=a0(env)) is None else x - y, ranges) != 32 * r:
      return False
  return True

def _hmx_quad_k_rows(rows, k:UOp, ranges:list[UOp]) -> bool:
  # 32-byte row windows (their own loads) that move 32 bytes on per K block (loop k) and sit 128-byte aligned at k % 4 == 0: K
  # blocks 4j .. 4j+3 read the same aligned 128-byte lines (NHWC activations with 128 | C, K = (.., C) with C innermost)
  if (int(k.vmax) + 1) % 4 or any(b or v.max_numel() != 32 or len(v.src[0].src) < 2 for v, b in rows): return False
  for v, _ in rows:
    ix = v.src[0].src[1]
    nxt = _hmx_const_delta(lambda env: None if (a:=_hmx_eval(ix, {**env, k: 4 * (env[k] // 4) + 1})) is None or
                           (z:=_hmx_eval(ix, {**env, k: 4 * (env[k] // 4)})) is None else a - z, ranges)
    al = _hmx_const_delta(lambda env: None if (a:=_hmx_eval(ix, {**env, k: 4 * (env[k] // 4)})) is None else a % 128, ranges)
    if nxt != 32 or al != 0: return False
  return True

def _hmx_uniform_rows(rows, ranges:list[UOp]) -> bool:
  # the 32 rows of an operand sit at one constant stride from row 0 (so a helper can walk them from two pointers)
  if any(b or len(v.src[0].src) < 2 for v, b in rows): return False
  i0 = rows[0][0].src[0].src[1]
  d = [_hmx_const_delta(lambda env, ii=v.src[0].src[1]: None if (a:=_hmx_eval(ii, env)) is None or (z:=_hmx_eval(i0, env)) is None
                        else a - z, ranges) for v, _ in rows]
  return d[1] is not None and all(x == k * d[1] for k, x in enumerate(d))

def _hmx_ptr_pairable(rowptr:list[UOp], outer:UOp, ranges:list[UOp]) -> bool:
  # output rows at a row stride that is a multiple of 64 elements, the next outer tile 32 columns on: tiles n (even), n+1
  # fill every aligned 128-byte row line together
  if any(p.op not in (Ops.INDEX, Ops.SHRINK) or len(p.src) < 2 for p in rowptr[:2]): return False
  i0, i1 = rowptr[0].src[1], rowptr[1].src[1]
  def diff(f):
    def g(env):
      a, b = f(env), _hmx_eval(i0, env)
      return None if a is None or b is None else a - b
    return _hmx_const_delta(g, ranges)
  stride, nxt = diff(lambda env: _hmx_eval(i1, env)), diff(lambda env: _hmx_eval(i0, {**env, outer: env[outer] + 1}))
  return stride is not None and stride % 64 == 0 and nxt == 32

def _hmx_uses(x:UOp, r:UOp) -> bool:
  # does x's value depend on loop r (data dependence only: a RANGE's own srcs just order it after its enclosing ranges)
  return x is r or any(r in u.src for u in x.toposort(lambda u: u.op is not Ops.RANGE))

def _hmx_tile_loops(uops:list[UOp], at:int):
  # the two innermost output-tile loops open at uops[at] -> (o, i, swap, legal): legal = they can be interchanged (nothing
  # between the loop heads depends on i, nothing between their ENDs), swap = legal and the one with more iterations is inner
  pos = {u:k for k,u in enumerate(uops)}
  end_of = {e.src[1]: e for e in uops if e.op is Ops.END and len(e.src) > 1 and e.src[1].op is Ops.RANGE}
  open_: list[UOp] = []
  for u in uops[:at]:
    if u.op is Ops.RANGE: open_.append(u)
    elif u.op is Ops.END and len(u.src) > 1 and u.src[1] in open_: open_.remove(u.src[1])
  loops = [r for r in open_ if r in end_of and r.arg[-1] != AxisType.REDUCE]
  red_pair = None
  if len(loops) < 2:
    # Only one output-tile loop - the shape where a whole layer's output fits a single tile (ResNet-18's
    # layer4 3x3s: 16 channels = Lidx4<16 and nothing else). There is no second tile axis to index the
    # VTCM pool by, so this used to return None and skip caching entirely, which is why the cache was
    # worth 7.8 ms on every other conv and 34 us on the three that are a third of the graph.
    # Pair the single tile loop with the innermost *reduce* loop. plan() only asks which of (outer,
    # inner) an operand is indexed by, and with one tile loop the operand is indexed by the tile, so
    # (reduce, tile) gives the same dependency answer the two-tile case gives. The pair is reported
    # separately (red_pair) so only the int8 path opts in - the fp16 path must not treat a reduce loop
    # as a tile loop, and it does not have this problem because it bails earlier anyway.
    reds_open = [r for r in open_ if r in end_of and r.arg[-1] == AxisType.REDUCE]
    if len(loops) != 1 or not reds_open: return None
    o, i, red_pair = reds_open[-1], loops[-1], reds_open[-1]
  else:
    o, i = loops[-2], loops[-1]
  mid = uops[pos[o]+1:pos[i]]
  between_ends = [u for u in uops[pos[end_of[i]]+1:pos[end_of[o]]] if u.op not in (Ops.GROUP, Ops.NOOP)]
  legal = red_pair is None and bool(getenv("HMX_INTERCHANGE", 1)) and not between_ends and not any(_hmx_uses(x, i) for x in mid)
  return o, i, legal and o.vmax < i.vmax, legal, red_pair

def _hmx_interchange(uops:list[UOp], o:UOp, i:UOp) -> list[UOp]:
  pos = {u:k for k,u in enumerate(uops)}
  return uops[:pos[o]] + [i, o] + uops[pos[o]+1:pos[i]] + uops[pos[i]+1:]

def _dsp_cint(u:UOp):
  while u.op is Ops.CAST: u = u.src[0]
  return u.arg if u.op is Ops.CONST and isinstance(u.arg, int) else None

def _dsp_align(u:UOp, depth:int=0) -> int:
  # the largest power of two (up to 2^20) that is sure to divide the integer index u; 1 when unknown
  CAP = 1 << 20
  if depth > 32: return 1
  if (c:=_dsp_cint(u)) is not None: return CAP if c == 0 else min(CAP, c & -c)
  if u.op is Ops.CAST: return _dsp_align(u.src[0], depth + 1)
  if u.op in (Ops.ADD, Ops.SUB, Ops.MAX): return min(_dsp_align(x, depth + 1) for x in u.src)
  if u.op is Ops.MUL: return min(CAP, _dsp_align(u.src[0], depth + 1) * _dsp_align(u.src[1], depth + 1))
  if u.op is Ops.SHL and (c:=_dsp_cint(u.src[1])) is not None: return min(CAP, _dsp_align(u.src[0], depth + 1) << c)
  if u.op is Ops.AND and (c:=_dsp_cint(u.src[1])) is not None: return max(_dsp_align(u.src[0], depth + 1), min(CAP, c & -c) if c else CAP)
  return 1

class DSPRenderer(ClangRenderer):
  # DSP_THREADS=N splits a kernel's outer global loop over a `core_id` argument, as the CPU backend does. The cDSP has
  # several hardware threads (4 on the SDM845's v65) but one caller thread runs every kernel, and v65's float math is
  # scalar, so this is where its parallelism is. Each output keeps its reduction order, so results are unchanged.
  has_threads = DSP_THREADS > 1
  # v65 float is scalar and each element costs tens to hundreds of cycles: a 64K-element kernel is worth four threads
  thread_min_elems = 16 << 10
  # v65: one 128-byte HVX register bounds a useful upcast (see hand_coded_optimizations)
  @property
  def upcast_max_bytes(self): return 128 if _v65_hw() else None
  # the pool runs a kernel's slices strided over its DSP_THREADS threads, so a kernel may take more slices than threads: an axis
  # no thread count divides (625 = 5^4 rows) can still be split, 25 slices over 4 threads (apply_threads)
  # (v68+ only, like the arithmetic-weighted thread threshold: the v65 programs are tuned and checked without them)
  @property
  def global_max(self): return (DSP_THREADS * (1 if _v65_hw() else 8), 0, 0) if DSP_THREADS > 1 else None  # type: ignore[override]
  pool_threads = DSP_THREADS
  @property
  def thread_work_weighted(self) -> bool: return not _v65_hw()  # apply_threads weighs elements by the kernel's arithmetic
  def inline_load(self, u:UOp) -> bool: return _inline_vector_load(self, u)
  buffer_suffix = " restrict __attribute__((align_value(128)))"
  kernel_typedef = "__attribute__((noinline)) void"
  string_rewrite = dsp_string+ClangRenderer.string_rewrite
  type_map = { **ClangRenderer.type_map, dtypes.uint64: "unsigned long long", dtypes.int64: "long long" }
  code_for_op = {**{k:v for k,v in ClangRenderer.code_for_op.items() if k != Ops.SQRT},
                 # native integer max (HVX vmax*); floats keep tinygrad's own (a<b)?b:a semantics, which differ from the
                 # builtin's IEEE maxNum on NaN. The statement expression evaluates each operand once: a plain ternary
                 # repeats both, and since single-use ALU results are inlined, a chain of maxes (argmax) grows exponentially.
                 Ops.MAX: lambda a,b,dtype: f"({{__auto_type _a=({a}); __auto_type _b=({b}); _a<_b?_b:_a;}})" if dtypes.is_float(dtype) else
                   f"__builtin_elementwise_max({a},{b})",
                 }
  # QF_MATH (set per renderer instance, see __init__): float32 a / b renders as a * reciprocal(b) -- v68/v69 HVX has no float
  # divide (LLVM scalarizes a vector one), and a lane stack whose top op is a division would keep the whole expression, EXP2s
  # included, scalar
  qf_code_for_op = {Ops.EXP2: lambda x,dtype: f"__TG_EXP2({x})", Ops.RECIPROCAL: lambda x,dtype: f"__TG_RECIP({x})",
                    Ops.SQRT: lambda x,dtype: f"__TG_SQRT({x})", Ops.LOG2: lambda x,dtype: f"__TG_LOG2({x})",
                    Ops.FDIV: lambda a,b,dtype: f"({a}*__TG_RECIP({b}))" if dtype == dtypes.float32 else f"({a}/{b})"}
  extra_matcher = (ClangRenderer.extra_matcher + pm_hvx_revectorize) if getenv("HVX_REVEC", 1) else ClangRenderer.extra_matcher
  qf_matcher = PatternMatcher([(UPat((Ops.EXP2, Ops.RECIPROCAL, Ops.SQRT, Ops.LOG2), name="x"), _qf_math_half)])

  def __init__(self, target:Target):
    self.target, self.compiler, self.tensor_cores = target, DSPCompiler(), _dsp_tcs()
    self._qf_math_on()

  def _qf_math_on(self):
    # the qfloat exp2 / reciprocal helpers: EXP2 / RECIPROCAL stay ops (not decomposed) and render as the helpers
    if QF_MATH:
      qf = {k:v for k,v in self.qf_code_for_op.items() if k is not Ops.LOG2 or HVX_QF_LOG2}
      self.code_for_op, self.extra_matcher = {**type(self).code_for_op, **qf}, self.qf_matcher + type(self).extra_matcher

  # HMX_ACC=0 keeps the plain per-K-block tile op (C round trip, 2 KB values) for comparison
  hmx_acc = bool(getenv("HMX_ACC", 1))
  def render(self, uops:list[UOp]) -> str:
    self._hmx_acc = False
    if self.hmx_acc: uops, self._hmx_acc = _hmx_acc_rewrite(uops)
    uops = _transpose_groups(self, _hoist_splat_recip(uops))
    self._l2 = _l2_plan(uops)
    # (vector compares exist only where re-vectorization made them: render them as such, see _CMP_SCOPE)
    _CMP_SCOPE[0] = any(u.op in _CMP and u.dtype == dtypes.bool and u._shape is not None and u.max_numel() > 1 for u in uops)
    # (an HVX_GATHER_MATH kernel: its stores' lanes were rebuilt into one named vector, _gather_stores)
    self._gathers, self._gm_kernel = {}, any(u.op is Ops.CUSTOM and u.arg == "{0}" and len(u.src) == 1 for u in uops)
    # _lane_window: uop positions and (position, buffer) of every store
    self._pos = {u:i for i,u in enumerate(uops)}
    self._stores = [(i, _hmx_param(u.src[0])) for i,u in enumerate(uops) if u.op is Ops.STORE]
    self._users: dict[UOp, list[UOp]] = {}
    for u in uops:
      for s in u.src: self._users.setdefault(s, []).append(u)
    self._scopes = [i for i,u in enumerate(uops) if u.op in (Ops.RANGE, Ops.END, Ops.IF, Ops.ENDIF)]
    from tinygrad.codegen import _staged_buf
    self._qacc_upd, self._qacc_fin = _qacc_find(uops, self._users) if HVX_QFLOAT and \
      (q:=getenv("HVX_QACC", -1)) and (q > 0 or any(u.op is Ops.BUFFER and _staged_buf(u) for u in uops)) else (set(), set())
    try: return self.render_kernel(*self._render(uops), uops)
    finally: _CMP_SCOPE[0] = False

  # V6_vrmpyub/V6_vrmpybusv (HVX): D(int32x32) = C(int32x32) + dot4(A(u8x4 broadcast scalar), B(u8x128, 32
  # groups of 4)) in one instruction -- no warp/lane cooperation needed (tensor_cores' threads=1), unlike
  # every other backend's WMMA. The accumulator-add form always needs a real HVX_Vector C; a plain (not
  # "_acc") vrmpy variant only exists for the from-zero case, so we always pass C through.
  #
  # KNOWN PERFORMANCE ISSUE: correct but currently slower than plain scalar code on real hardware,
  # because devectorizer2's do_stack_wmma (codegen/__init__.py) unconditionally decomposes every WMMA's
  # accumulator into per-element scalar loads/stores before rendering -- the right behavior for every
  # other backend (each GPU thread only ever holds a few scalar elements of a warp-distributed
  # fragment), but wrong here: Hexagon's "32 elements" is one HVX vector register that a single thread
  # (threads=1, no warp) processes atomically, and it should stay vector-resident across the reduction
  # loop instead of being rebuilt from 32 scalar reads on every accumulate call. A real fix needs the
  # generic devectorizer (or the accumulator's axis-ordering/layout in postrange.py's _apply_tc_opt) to
  # recognize single-thread/vector-native tensor cores as a distinct case -- out of scope here.
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    prefix = list(prefix or [])
    b_dtypes = {_wmma_name(u): u.src[1].dtype for u in uops if u.op is Ops.WMMA}
    for name, _, dtype_in, dtype_out, _, _, upcast_sizes in wmma_args(uops):
      if dtype_in == dtypes.half:
        prefix.append(_hmx_wmma_helper(name, self._render_dtype(dtypes.half, 1024, AddrSpace.REG)))
        continue
      dtype_b = b_dtypes[name]
      if dtype_out == dtypes.int32 and upcast_sizes[2] == 2048:
        prefix.append(_hmx_i8_wmma_helper(name, *(self._render_dtype(dt, sz, AddrSpace.REG) for dt, sz in
                                                  zip([dtype_in, dtype_b, dtype_out], upcast_sizes))))
        continue
      dstr_a, dstr_b, dstr_c = (self._render_dtype(dt, sz, AddrSpace.REG) for dt, sz in
                                 zip([dtype_in, dtype_b, dtype_out], upcast_sizes))
      # u8 x u8: Vx.uw += vrmpy(Vu.ub, Rt.ub) takes A as a scalar. The signed forms have no scalar-A variant with B in the
      # vector, so A (4 bytes) is splat: u8 x s8 = Vx.w += vrmpy(Vu.ub, Vv.b) (vrmpybusv), s8 x s8 = vrmpy(Vu.b, Vv.b) (vrmpybv).
      if dtype_in == dtypes.uint8 and dtype_b == dtypes.uint8: call = "__builtin_HEXAGON_V6_vrmpyub_acc_128B(c, b, a_scalar)"
      else:
        vv = "__builtin_HEXAGON_V6_vrmpybusv_acc_128B" if dtype_in == dtypes.uint8 else "__builtin_HEXAGON_V6_vrmpybv_acc_128B"
        call = f"{vv}(c, __builtin_HEXAGON_V6_lvsplatw_128B(a_scalar), b)"
      prefix.append(f"""static inline {dstr_c} __{name}({dstr_a} a, {dstr_b} b, {dstr_c} c) {{
  unsigned int a_scalar; __builtin_memcpy(&a_scalar, &a, 4);
  return {call};
}}""")
    prefix += _qf_helpers(uops, lambda n: self._render_dtype(dtypes.float32, n, AddrSpace.REG))
    qm = _qf_math_helpers(uops, lambda dt, n: self._render_dtype(dt, n, AddrSpace.REG))
    if qm and not any("typedef float __hvx_f " in p for p in prefix): prefix += qm
    elif qm: prefix += [h for h in qm if not h.startswith(("typedef float __hvx_f", "static inline __hvx_f __hvx_mulsf",
                                                           "static inline __hvx_f __hvx_bar"))]
    prefix += _hf_exp2_helpers(uops, lambda dt, n: self._render_dtype(dt, n, AddrSpace.REG))
    prefix += _cmp_helpers(uops)
    if any(_scalar_h2f(u) for u in uops): prefix.append(_H2F)
    if self._qacc_upd: prefix.append(_QACC)
    if HVX_QFLOAT and _revec_bitcast() and any(u.op is Ops.BITCAST and u.dtype in (dtypes.int32, dtypes.uint32) and
                                               u.src[0].dtype == dtypes.float32 and u._shape is not None and u.max_numel() >= 16 and
                                               _hvx_chunkable(u.max_numel()) for u in uops): prefix.append(_SF_BARRIER)
    prefix += [_transpose_helper(t, n) for t, n in sorted(getattr(self, '_tr_types', ()))]
    if getattr(self, "_gathers", None):
      prefix += ["typedef float __tg_gv __attribute__((ext_vector_type(32)));",
                 "typedef float __tg_gvu __attribute__((ext_vector_type(32), aligned(4)));"]
      prefix += [_gather_helper(n, rel, *v) for (n, rel), v in self._gathers.items()]
    if getattr(self, '_hmx_acc', False): prefix.append(_HMX_ACC_HELPERS)
    if getattr(self, '_l2', None): prefix.append(_L2BOX)
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__hmx_qadd_chunk(") for u in uops): prefix.append(_HMX_QADD_HELPERS)
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith(("__dw_hvx(", "__dw_prep")) for u in uops): prefix.append(_DW_HVX_HELPERS)
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and "__msda_call(" in u.arg for u in uops): prefix.append(_msda_helpers())
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__rowcopy(") for u in uops): prefix.append(_ROWCOPY)
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__softmax_h16(") for u in uops): prefix.append(_SOFTMAX_H16)
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__softmax_grp(") for u in uops): prefix.append(_SOFTMAX_GRP)
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__hmx_q4_gemm(") for u in uops): prefix.append(_q4_helpers())
    if any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__hmx_attn") for u in uops): prefix.append(_attn_helpers(True))
    elif any(u.op is Ops.CUSTOM and isinstance(u.arg, str) and u.arg.startswith("__attn_sm_vtcm(") for u in uops): prefix.append(_attn_helpers(False))
    # the parameters this kernel gathers from (an address computed from a loaded value): the graph emitter gives them VTCM first,
    # as it does a hand kernel's declared ones -- from DDR each gathered row is a cache miss (the generated MSDA's value rows)
    if (gs:=sorted({p.arg.slot for u in uops if u.op is Ops.LOAD and u.src and u.src[0].op in (Ops.INDEX, Ops.SHRINK) and _gathered(u.src[0])
                    for p in [u.src[0].src[0]] if p.op is Ops.PARAM and getattr(p.arg, "slot", -1) >= 0})):
      prefix.append(f"/* vtcm-gathered: {','.join(map(str, gs))} */")
    # the raw-tile parameters, for the graph emitter (2 KB-aligned VTCM placement, pull_raw_tile_readers)
    if (rs:=sorted({u.arg.slot for u in uops if u.op is Ops.PARAM and u.layout == HMX_TILE})):
      prefix.append(f"/* hmx-tile: {','.join(map(str, rs))} */")
    # the parameters whose buffers the model asked to keep on chip (Tensor.empty(..., resident=p)): the emitter's VTCM priorities
    if (rp:=sorted({(u.arg.slot, u.resident) for u in uops if u.op is Ops.PARAM and u.resident and u.arg.slot >= 0})):
      prefix.append(f"/* vtcm-resident: {','.join(f'{j}={p}' for j, p in rp)} */")
    return super().render_kernel(function_name, kernel, bufs, uops, prefix)

  # register arrays get HVX alignment: memory_coalescing merges their accesses into vector loads/stores (see coalesce.py),
  # whose ext_vector_types assume natural alignment up to one 128-byte HVX register
  def render_buffer(self, x:UOp):
    ret = super().render_buffer(x)
    if x.addrspace != AddrSpace.REG or x.max_numel() == 1 or "aligned(128)" in ret: return ret
    return ret[:-1] + " __attribute__((aligned(128)));"

  # a vector access through the natural-alignment typedef assumes an address aligned to min(vector bytes, 128): HVX vmem drops the
  # low address bits, so a misaligned one silently reads / writes the aligned vector around it. An index not provably aligned
  # (buffers are 128-byte aligned) goes through the type's unaligned twin (<type>_u, element alignment) instead
  def render_access(self, u:UOp):
    ret = super().render_access(u)
    n = u.max_numel()
    if n > 1 and u.op in (Ops.INDEX, Ops.SHRINK) and len(u.src) >= 2:
      need = min(128, 2 ** int(math.log2(u.dtype.itemsize * n)))
      if _dsp_align(u.src[1]) * u.dtype.itemsize < need:
        vec = self._render_dtype(u.dtype, n, AddrSpace.REG)
        ret = ret.replace(f"(({self._render_dtype(u.dtype, n, u.addrspace, override_ptr=True, shape=u._shape)})", f"(({vec}_u*)", 1)
    return ret

  def render_vector_prefix(self, dt, count:int) -> str:
    if dtypes.is_bool(dt):
      # a clang ext_vector_type of _Bool is a *bit* vector (N bools packed into N bits in memory), so storing a
      # "_Bool8" writes one byte where tinygrad's bool buffer has eight, and a 128-lane one aborts the Hexagon backend
      # ("Cannot select: store (s128)"). A byte per lane, 0 or 1, is tinygrad's bool layout: keep the name, change the lane.
      vec = self._render_dtype(dt, count, AddrSpace.REG)
      return "\n".join(f"typedef unsigned char {v} __attribute__((aligned(1),ext_vector_type({count})));" for v in (vec, vec+"_u"))
    ret = super().render_vector_prefix(dt, count)
    vec = self._render_dtype(dt, count, AddrSpace.REG)
    return ret + f"\ntypedef {self.render_dtype(dt)} {vec}_u __attribute__((aligned({dt.itemsize}),ext_vector_type({count})));"

  def _render_defines(self, uops) -> list[str]:
    return ['''/* DSP boilerplate */ struct dcvs_v2_req { int type; int _pad; _Bool dcvs_enable; char dcvs_option; _Bool set_latency; int latency;
      _Bool set_dcvs_params; short _pad2; char target_corner; char min_corner; char max_corner; int _pad3[3];};''','int HAP_power_set(void*, void*);',
      'typedef union { struct { void *pv; unsigned int len; } buf; struct { int fd; unsigned int offset; } dma; } remote_arg;',
      'void* HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset);', 'int HAP_munmap(void *addr, int len);',
      'unsigned long long HAP_perf_get_time_us(void);'] + super()._render_defines(uops)

  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    msrc = ['int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) {',
            'struct dcvs_v2_req req = {.type=7, .dcvs_enable=0, .set_latency=1, .latency=100, .set_dcvs_params=1, .target_corner = 6 /* TURBO */};',
            'HAP_power_set((void*)handle, (void*)&req);']
    msrc += ['if ((sc>>24) != 2) return 0;']
    msrc += [f'{self._render_dtype(b[1][0].dtype) if b[1][0].addrspace == AddrSpace.ALU else "int"} sz_or_val_{i} = '
             f'*({self._render_dtype(b[1][0].dtype) if b[1][0].addrspace == AddrSpace.ALU else "int"}*)((char*)pra[0].buf.pv+{i*8});'
             for i,b in enumerate(bufs)]
    msrc += [f'int off{i} = ((int*)pra[1].buf.pv)[{i}];' for i,b in enumerate(bufs) if b[1][0].addrspace == AddrSpace.GLOBAL]
    msrc += [f'void *buf_{i} = HAP_mmap(0,sz_or_val_{i},3,0,pra[{i+3}].dma.fd,0)+off{i};'
             for i,b in enumerate(bufs) if b[1][0].addrspace == AddrSpace.GLOBAL]
    msrc += ["unsigned long long start = HAP_perf_get_time_us();"]
    fbufs = [(f'buf_{i}' if b[1][0].addrspace == AddrSpace.GLOBAL else f'sz_or_val_{i}') for i,b in enumerate(bufs)]
    msrc += [f"{function_name}({', '.join(fbufs)});"]
    msrc += ["*(unsigned long long *)(pra[2].buf.pv) = HAP_perf_get_time_us() - start;"]
    msrc += [f'HAP_munmap(buf_{i}, sz_or_val_{i});' for i,b in enumerate(bufs) if b[1][0].addrspace == AddrSpace.GLOBAL]
    msrc += ["return 0; }"]
    return '\n'.join(msrc)

  # with DSP_V65_HW=1, half is emulated (stored as fp16 bits, computed in float32; codegen/decomp/dtype.py): __fp16 is storage-only on
  # Hexagon without _Float16 support (V65 HVX has no half float), and clang miscompiles it here -- vector conversions become
  # uitofp of the raw bits (1.5h -> 15872.0f), and the scalar __extendhfsf2/__truncsfhf2 libcalls resolve to the
  # toolchain libgcc.a's copies, which use a different calling convention. openpilot's fp16 ONNX graphs hit both.
  def supported_dtypes(self):
    return {d for d in super().supported_dtypes() if d not in dtypes.fp8s+(dtypes.bfloat16,)+((dtypes.half,) if _v65_hw() else ())}

def rpc_sc(method=0, ins=0, outs=0, fds=0): return (method << 24) | (ins << 16) | (outs << 8) | fds
def rpc_prep_args(ins=None, outs=None, in_fds=None):
  ins, outs, in_fds = ins or list(), outs or list(), in_fds or list()

  pra = (qcom_dsp.union_remote_arg * (len(ins) + len(outs) + len(in_fds)))()
  fds = (ctypes.c_int32 * (len(ins) + len(outs) + len(in_fds)))(*([-1] * (len(ins) + len(outs))), *in_fds)
  attrs = (ctypes.c_uint32 * (len(ins) + len(outs) + len(in_fds)))(*([0] * (len(ins) + len(outs))), *([1] * (len(in_fds))))

  for i, mv in enumerate(ins + outs): pra[i].buf.pv, pra[i].buf.len = ctypes.c_void_p(mv_address(mv) if mv.nbytes > 0 else 0), mv.nbytes
  return pra, fds, attrs, (ins, outs)

class DSPProgram(Program['DSPDevice']):
  def __init__(self, dev:DSPDevice, obj:TinyELF): self.dev, self.lib, self.signature = dev, obj.lib, obj.signature

  def __call__(self, *bufs, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), vals:tuple[int, ...]=(), wait=False, **kw):
    if len(bufs) >= 16: raise RuntimeError(f"Too many buffers to execute: {len(bufs)}")

    pra, fds, attrs, _ = rpc_prep_args(ins=[var_vals_mv:=memoryview(bytearray((len(bufs)+len(vals))*8)), off_mv:=memoryview(bytearray(len(bufs)*4))],
                                       outs=[timer:=memoryview(bytearray(8)).cast('Q')], in_fds=[b.share_info.fd for b in bufs])
    for i,b in enumerate(bufs): struct.pack_into('i', var_vals_mv, i*8, b.alloc_size)
    for i,(v,(_,_,dt,_)) in enumerate(zip(vals, self.signature[len(bufs):]), start=len(bufs)):
      struct.pack_into(unwrap(dt.fmt), var_vals_mv, i*8, v or 0)
    off_mv.cast('I')[:] = array.array('I', tuple(b.offset for b in bufs))
    total = 0
    core = next((i for i,(name,*_) in enumerate(self.signature[len(bufs):], start=len(bufs)) if name == 'core_id'), None)
    # this runner calls the kernel once per core_id, serially; a graph runner can run the slices on separate threads
    for tid in range(global_size[0] if core is not None else 1):
      if core is not None: struct.pack_into('i', var_vals_mv, core*8, tid)
      self.dev.exec_lib(self.lib, rpc_sc(method=2, ins=2, outs=1, fds=len(bufs)), pra, fds, attrs)
      total += timer[0]
    return total / 1e6

class DSPBuffer:
  def __init__(self, va_addr:int, size:int, share_info, offset:int=0, alloc_size:int|None=None):
    self.va_addr, self.size, self.share_info, self.offset = va_addr, size, share_info, offset
    self.alloc_size = alloc_size if alloc_size is not None else size

class DSPAllocator(Allocator['DSPDevice']):
  def _alloc(self, size:int, options:BufferSpec):
    alloc_size = round_up(size+128, 0x1000)
    if getenv("MOCKDSP") or getenv("HEXSIM"): fd, share_info, flags = -1, None, mmap.MAP_SHARED|mmap.MAP_ANONYMOUS
    else:
      b = qcom_dsp.ION_IOC_ALLOC(self.dev.ion_fd, len=alloc_size, align=0x200, heap_id_mask=1<<qcom_dsp.ION_SYSTEM_HEAP_ID,
                                 flags=qcom_dsp.ION_FLAG_CACHED)
      fd, flags = (share_info:=qcom_dsp.ION_IOC_SHARE(self.dev.ion_fd, handle=b.handle)).fd, mmap.MAP_SHARED
    return DSPBuffer(libc.mmap(0, alloc_size, mmap.PROT_READ|mmap.PROT_WRITE, flags, fd, 0), size, share_info, offset=0, alloc_size=alloc_size)

  @suppress_finalizing
  def _free(self, opaque:DSPBuffer, options:BufferSpec):
    libc.munmap(opaque.va_addr, opaque.alloc_size)
    if opaque.share_info is not None:
      os.close(opaque.share_info.fd)
      qcom_dsp.ION_IOC_FREE(self.dev.ion_fd, handle=opaque.share_info.handle)

  def _as_buffer(self, src:DSPBuffer) -> memoryview: return to_mv(src.va_addr, src.size)
  def _copyin(self, dest:DSPBuffer, src:memoryview): ctypes.memmove(dest.va_addr, mv_address(src), src.nbytes)
  def _copyout(self, dest:memoryview, src:DSPBuffer): ctypes.memmove(mv_address(dest), src.va_addr, dest.nbytes)
  def _offset(self, buf, size:int, offset:int):
    return DSPBuffer(buf.va_addr+offset, size, buf.share_info, buf.offset+offset, max(size, buf.alloc_size-offset))

def _find_libgcc() -> str:
  # Every kernel this backend has ever compiled before HEXSIM/float32 support (uint8/int8/int32
  # GEMM/conv/elementwise) never needed a real scalar float divide, so this was never hit: DSPCompiler's
  # `-nostdlib -ffreestanding` build has no libc or compiler-rt at all. Scalar Hexagon float division
  # (`float / float`, and transitively anything sigmoid/softmax-shaped that needs it) is NOT always a
  # native instruction sequence -- it depends on the clang/LLVM version: clang>=19 inlines a native
  # Newton-Raphson sequence (sfrecipa/sffixupn/sffixupd/sfmpy:lib), but clang 15/17 emit a call to
  # `__hexagon_divsf3` instead, which then fails to link (`undefined symbol`) with nothing providing it.
  # Hexagon's own toolchain ships these soft-float routines in libgcc.a (a plain static archive -- only
  # symbols actually referenced get pulled in, so this is a costless no-op for every kernel that doesn't
  # need it, uint8/int8/int32 or otherwise). Best-effort: silently skip if the SDK isn't discoverable,
  # so environments without HEXAGON_TOOLCHAIN/HEXAGON_SDK_ROOT set see no behavior change.
  root = getenv("HEXAGON_TOOLCHAIN", "") or getenv("HEXAGON_SDK_ROOT", "")
  if not root: return ""
  libdir = pathlib.Path(root) / "target" / "hexagon" / "lib"
  if not libdir.is_dir(): return ""
  # No v65-specific archive is shipped in some SDK snapshots (oldest available may be v68+); the
  # Hexagon scalar ISA these soft-float routines target has been stable across v65-v81, so the
  # lowest available version is used as a compatible fallback. Not verified on real v65 hardware here
  # (only under MOCKDSP=1/qemu) -- flagged in the README as a caveat for whoever verifies this next.
  for arch in ["v65", "v66", "v67", "v68", "v69", "v71", "v73", "v75", "v77", "v79", "v81"]:
    candidate = libdir / arch / "libgcc.a"
    if candidate.exists(): return str(candidate)
  return ""

# fp16 conversions for the MOCKDSP link: v65 has no fp16 instructions, so clang lowers _Float16 casts to libgcc calls that the
# freestanding link (-nostdlib) doesn't have. The helpers are compiled into the kernel only when it uses them, and only under
# the mock (the device links libgcc, which has them on the real arch). Round to nearest even, like the hardware conversions.
_FP16_HELPERS = r"""
float __extendhfsf2(unsigned short h) {
  unsigned int s = (h >> 15) & 1u, e = (h >> 10) & 31u, f = h & 1023u, u;
  if (e == 0) {
    if (f == 0) u = s << 31;
    else { int k = 0; while (!(f & 0x400u)) { f <<= 1; k++; } f &= 0x3ffu; u = (s << 31) | ((unsigned)(113 - k) << 23) | (f << 13); }
  } else if (e == 31) u = (s << 31) | 0x7f800000u | (f << 13);
  else u = (s << 31) | ((e + 112u) << 23) | (f << 13);
  union { unsigned int u; float f; } v; v.u = u; return v.f;
}
unsigned short __truncsfhf2(float x) {
  union { unsigned int u; float f; } v; v.f = x; unsigned int u = v.u;
  unsigned int s = (u >> 16) & 0x8000u, be = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  if (be == 0xffu) return (unsigned short)(s | 0x7c00u | (m ? 0x200u : 0u));
  int e = (int)be - 127 + 15;
  if (e >= 31) return (unsigned short)(s | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return (unsigned short)s;
    m |= 0x800000u; int sh = 14 - e;
    unsigned int half = m >> sh, rem = m & ((1u << sh) - 1u), mid = 1u << (sh - 1);
    if (rem > mid || (rem == mid && (half & 1u))) half++;
    return (unsigned short)(s | half);
  }
  unsigned int h = ((unsigned)e << 10) | (m >> 13), rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
  return (unsigned short)(s | h);
}
"""

class DSPCompiler(Compiler):
  def __init__(self, mock:bool=False):
    self.mock, compiler_args = mock, f"--target=hexagon -mcpu=hexagon{HVX_ARCH} -fuse-ld=lld -nostdlib -mhvx={HVX_ARCH} -mhvx-length=128b"
    self.libgcc = _find_libgcc()
    # qemu cannot run HMX: MOCKDSP builds the hexagon_hmx TC as its scalar reference on the same tile layout
    if mock: self.args = f"-static -DHMX_REF {compiler_args}"
    else:
      # Generate link script to pass into clang. Aligning all used sections to 4k fixes invoke problem.
      sections = ['text', 'rela.plt', 'rela.dyn', 'plt', 'data', 'bss', 'hash', 'dynamic',
                  'got', 'got.plt', 'dynsym', 'dynstr', 'symtab', 'shstrtab', 'strtab']
      sections_link = '\n'.join([f'.{n} : ALIGN(4096) {{ *(.{n}) }}' for n in sections])
      with tempfile.NamedTemporaryFile(delete=False) as self.link_ld:
        self.link_ld.write(f"SECTIONS {{ . = 0x0; {sections_link}\n /DISCARD/ : {{ *(.note .note.* .gnu.hash .comment) }} }}".encode())
        self.link_ld.flush()

      self.args = f"-shared {compiler_args} -T{self.link_ld.name}"

    # the mock (qemu) build is cached too, keyed on its flags and compiler: a recompile of a model after a small codegen change, or
    # a second model sharing kernels, only builds the kernels whose source changed (the capture of a large model is mostly this)
    import hashlib
    mock_key = hashlib.sha256(f"{getenv('CC','clang')}|{self.args}|{self.libgcc}".encode()).hexdigest()[:16]
    super().__init__(f"compile_mockdsp_{mock_key}" if mock else "compile_dsp")

  def __del__(self):
    if not self.mock: os.unlink(self.link_ld.name)

  def compile(self, src:str) -> bytes:
    if self.mock and any(t in src for t in ("__fp16", "_Float16", "__extendhfsf2", "__truncsfhf2")) and "float __extendhfsf2(" not in src:
      src = _FP16_HELPERS + src
    # TODO: remove file write. sadly clang doesn't like the use of /dev/stdout here
    with tempfile.NamedTemporaryFile(delete=True) as f:
      # -Wno-unused-variable: _splat_of_loaded_lane re-reads a splatted lane as a scalar, which can leave the vector load it
      # replaced declared but unused (dead at -O2, but -Werror rejects the kernel)
      system(f"{getenv('CC','clang')} {self.args} -O2 -Wall -Werror -Wno-unused-variable -Wno-unused-function -fno-stack-protector -x c -fPIC " +
             f"-ffreestanding -nostdlib - -o {f.name}" + (f" -x none {self.libgcc}" if self.libgcc else ""), input=src.encode())
      return pathlib.Path(f.name).read_bytes()

  def disassemble(self, lib:bytes): return cpu_objdump(lib, "llvm-objdump")


class DSPDevice(Compiled):
  def __init__(self, device:str=""):
    if getenv("HEXSIM"): super().__init__(device, DSPAllocator(self), [HexagonSimRenderer], HexagonSimProgram)
    elif getenv("MOCKDSP"): super().__init__(device, DSPAllocator(self), [MockDSPRenderer], MockDSPProgram)
    else:
      self.ion_fd = os.open('/dev/ion', os.O_RDONLY)
      super().__init__(device, DSPAllocator(self), [DSPRenderer], DSPProgram)
      fastrpc_shell = memoryview(bytearray(pathlib.Path('/dsp/cdsp/fastrpc_shell_3').read_bytes()))
      self.shell_buf = self.allocator.alloc(round_up(fastrpc_shell.nbytes, 0x1000), BufferSpec(nolru=True))
      ctypes.memmove(self.shell_buf.va_addr, mv_address(fastrpc_shell), fastrpc_shell.nbytes)

      self.init_dsp()
      RPCListener(self).start()

  def open_lib(self, lib):
    self.binded_lib, self.binded_lib_off = lib, 0
    fp = "file:///tinylib?entry&_modver=1.0&_dom=cdsp\0"
    pra, _, _, _ = rpc_prep_args(ins=[memoryview(array.array('I', [len(fp), 0xff])), memoryview(bytearray(fp.encode()))],
                                 outs=[o1:=memoryview(bytearray(0x8)), o2:=memoryview(bytearray(0xff))])
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0, sc=rpc_sc(method=0, ins=2, outs=2), pra=pra)
    if o1.cast('i')[1] < 0: raise RuntimeError(f"Cannot open lib: {o2.tobytes().decode()}")
    return o1.cast('I')[0]

  def close_lib(self, handle):
    pra, _, _, _ = rpc_prep_args(ins=[memoryview(array.array('I', [handle, 0xff]))], outs=[memoryview(bytearray(0x8)), memoryview(bytearray(0xff))])
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0, sc=rpc_sc(method=1, ins=1, outs=2), pra=pra)

  def exec_lib(self, lib, sc, args, fds, attrs):
    def _exec_lib():
      handle = self.open_lib(lib)
      qcom_dsp.FASTRPC_IOCTL_INVOKE_ATTRS(self.rpc_fd, fds=fds, attrs=attrs, inv=qcom_dsp.struct_fastrpc_ioctl_invoke(handle=handle, sc=sc, pra=args))
      self.close_lib(handle)
    try: _exec_lib()
    except (OSError, PermissionError):
      # DSP might ask for a connection reset or just fail with operation not permitted, try to reset connection.
      self.init_dsp()
      try: _exec_lib()
      except (OSError, PermissionError) as e: raise RuntimeError(e)

  def init_dsp(self):
    if hasattr(self, 'rpc_fd'):
      with contextlib.suppress(OSError):
        qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=4, sc=rpc_sc(method=2, ins=0, outs=0)) # pylint: disable=access-member-before-definition
      os.close(self.rpc_fd) # pylint: disable=access-member-before-definition

    self.rpc_fd: int = os.open('/dev/adsprpc-smd', os.O_RDONLY | os.O_NONBLOCK)
    qcom_dsp.FASTRPC_IOCTL_GETINFO(self.rpc_fd, 3)
    qcom_dsp.FASTRPC_IOCTL_CONTROL(self.rpc_fd, req=0x3)
    qcom_dsp.FASTRPC_IOCTL_INIT(self.rpc_fd, flags=0x1, file=self.shell_buf.va_addr, filelen=self.shell_buf.size, filefd=self.shell_buf.share_info.fd)
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=3, sc=rpc_sc(method=3, ins=0, outs=0))

class RPCListener(threading.Thread):
  def __init__(self, device:DSPDevice):
    super().__init__()
    self.device, self.daemon = device, True

  def run(self):
    # Setup initial request arguments.
    context, status, TINYFD = 0, 0xffffffff, 0xffff
    req_args, _, _, _ = rpc_prep_args(ins=[msg_send:=memoryview(bytearray(0x10)).cast('I'), out_buf:=memoryview(bytearray(0x10000)).cast('I')],
                                      outs=[msg_recv:=memoryview(bytearray(0x10)).cast('I'), in_buf:=memoryview(bytearray(0x10000)).cast('I')])
    req_args[1].buf.len = 0

    while True:
      # Update message request and send it.
      msg_send[:] = array.array('I', [context, status, req_args[1].buf.len, in_buf.nbytes])

      try: qcom_dsp.FASTRPC_IOCTL_INVOKE(self.device.rpc_fd, handle=0x3, sc=0x04020200, pra=req_args)
      except OSError: continue # retry

      context, inbufs, outbufs = msg_recv[0], ((sc:=msg_recv[2]) >> 16) & 0xff, (msg_recv[2] >> 8) & 0xff

      in_ptr, out_ptr, objs = mv_address(in_buf), mv_address(out_buf), []
      for i in range(inbufs + outbufs):
        obj_ptr = round_up(in_ptr + 4, 8) if i < inbufs else round_up(out_ptr + 4, 8)
        objs.append(to_mv(obj_ptr, obj_size:=to_mv(in_ptr, 4).cast('I')[0]))
        if i < inbufs: in_ptr = obj_ptr + obj_size
        else:
          to_mv(out_ptr, 4).cast('I')[0] = obj_size
          out_ptr = obj_ptr + obj_size
          in_ptr += 4

      in_args, out_args = objs[:inbufs], objs[inbufs:]
      req_args[1].buf.len = out_ptr - mv_address(out_buf)

      status = 0 # reset status, will set if error
      if sc == 0x20200: pass # greating
      elif sc == 0x13050100: # open
        try: out_args[0].cast('I')[0] = TINYFD if (name:=in_args[3].tobytes()[:-1].decode()) == "tinylib" else os.open(name, os.O_RDONLY)
        except OSError: status = 1
      elif sc == 0x3010000:
        if (fd:=in_args[0].cast('I')[0]) != TINYFD: os.close(fd)
      elif sc == 0x9010000: # seek
        if (fd:=in_args[0].cast('I')[0]) == TINYFD:
          assert in_args[0].cast('I')[2] == qcom_dsp.APPS_STD_SEEK_SET, "Supported only SEEK_SET"
          res, self.device.binded_lib_off = 0, in_args[0].cast('I')[1]
        else: res = os.lseek(fd, in_args[0].cast('I')[1], in_args[0].cast('I')[2])
        status = 0 if res >= 0 else res
      elif sc == 0x4010200: # read
        if (fd:=in_args[0].cast('I')[0]) == TINYFD:
          buf = self.device.binded_lib[self.device.binded_lib_off:self.device.binded_lib_off+in_args[0].cast('I')[1]]
          self.device.binded_lib_off += len(buf)
        else: buf = os.read(fd, in_args[0].cast('I')[1])
        out_args[1][:len(buf)] = buf
        out_args[0].cast('I')[0:2] = array.array('I', [len(buf), int(len(buf) == 0)])
      elif sc == 0x1f020100: # stat
        stat = os.stat(in_args[1].tobytes()[:-1].decode())
        out_stat = qcom_dsp.struct_apps_std_STAT.from_address(mv_address(out_args[0]))
        for f in out_stat._real_fields_: out_stat.__setattr__(f[0], int(getattr(stat, f"st_{f[0]}", 0)))
      elif sc == 0x2010100: # mmap
        st = qcom_dsp.FASTRPC_IOCTL_MMAP(self.device.rpc_fd, fd=-1, flags=in_args[0].cast('I')[2], vaddrin=0, size=in_args[0].cast('Q')[3])
        out_args[0].cast('Q')[0:2] = array.array('Q', [0, st.vaddrout])
      else: raise RuntimeError(f"Unknown op: {sc=:X}")

# ***** mock DSP *****

mockdsp_boilerplate = '''/* DSP boilerplate */ static long syscall(long r0, long r1, long r2, long r3, long r4, long r5, long r6) {
long retval; __asm__ volatile("r0 = %1; r1 = %2; r2 = %3; r3 = %4; r4 = %5; r5 = %6; r6 = %7; trap0(#1); %0 = r0" : "=r" (retval)
  : "r" (r0), "r" (r1), "r" (r2), "r" (r3), "r" (r4), "r" (r5), "r" (r6) : "r0", "r1", "r2", "r3", "r4", "r5", "r6"); return retval; }
static int read(int fd, void* buf, int len) {{ return syscall(fd, (long)buf, len, 0, 0, 0, 63); }}
static int write(int fd, void* buf, int len) {{ return syscall(fd, (long)buf, len, 0, 0, 0, 64); }}
static int exit(int ret) {{ return syscall(ret, 0, 0, 0, 0, 0, 93); }}
static unsigned int inscount(void) {{ unsigned int ret; __asm__ volatile(".word 0x6a15c000; %0 = R0" : "=r" (ret) : : "r0"); return ret; }}
static void *mmap2(void *addr, unsigned int length, int prot, int flags, int fd, unsigned long offset) {{
return (void*)syscall((long)addr, length, prot, flags, fd, offset, 222); }}'''

# float32 trunc without libm: the freestanding qemu link (-nostdlib) has no truncf, which clang emits for
# __builtin_truncf on Hexagon (floor/ceil/round decompose to TRUNC). Exact for every input (clears the fraction bits;
# |x| < 1 keeps only the sign, so -0.5 -> -0.0; |x| >= 2^23, inf and NaN pass through).
_TRUNCF = "({union{float f;unsigned u;} _v={(%s)}; int _e=(int)((_v.u>>23)&255u)-127; " \
          "_v.u&=_e<0?0x80000000u:(_e<23?~((1u<<(23-_e))-1u):0xffffffffu); _v.f;})"

# LLVM 19's Hexagon backend aborts ("Cannot select: v8i8 = bitcast <v8i1 HexagonISD::V2Q>") when a few scalar float compares,
# ANDed with other bools, get packed into one small (4/8-lane) char/int vector -- a lane-stacked store of compare results,
# e.g. a pairwise IoU test. Without HVX float (v65/v66) the compares can't be vectorized profitably anyway: an empty asm on
# each scalar float compare result keeps it a scalar predicate and the backend never forms the v8i1. The Hexagon SDK's compiler
# aborts the same way for v69 code (BEVFormer's camera visibility, (bev_mask.sum(-1) > 0) stored as 8 uint8 lanes), so a v68+
# capture (rendered here, under MOCKDSP) keeps the barrier too; real vector compares (HVX_REVEC_CMP) are not scalar and unaffected
_FCMP = "({_Bool _c=(%s); __asm__(\"\" : \"+r\"(_c)); _c;})"
def _scalar_fcmp(ctx, x:UOp) -> str|None:
  if x.max_numel() != 1 or x.src[0].max_numel() != 1 or not dtypes.is_float(x.src[0].dtype): return None
  return _FCMP % ctx.code_for_op[x.op](*[ctx[s] for s in x.src], x.src[0].dtype)
mock_dsp_string = PatternMatcher([(UPat((Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ), name="x"), _scalar_fcmp)])

class MockDSPRenderer(DSPRenderer):
  string_rewrite = mock_dsp_string+DSPRenderer.string_rewrite
  code_for_op = {**DSPRenderer.code_for_op,
                 Ops.TRUNC: lambda x,dtype: _TRUNCF % x if dtype == dtypes.float32 else ClangRenderer.code_for_op[Ops.TRUNC](x, dtype)}
  def __init__(self, target:Target):
    self.target, self.compiler, self.tensor_cores = target, DSPCompiler(mock=True), _dsp_tcs()
    self._qf_math_on()
  def _render_defines(self, uops) -> list[str]: return ClangRenderer._render_defines(self, uops)
  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    # https://gpages.juszkiewicz.com.pl/syscalls-table/syscalls.html
    # control register 21 is HEX_REG_QEMU_INSN_CNT, 0x6a15c000 loads it
    msrc = [mockdsp_boilerplate, 'void _start(void) {']
    for i,b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL:
        sz = b[1][0].max_numel()*b[1][0].dtype.itemsize
        # LLVM can issue a full 128-byte HVX load for a 64-byte half vector. Keep the
        # logical input size unchanged, but map a guarded tail so final vector loads stay valid.
        map_sz = round_up(sz+128, 4096)
        # for loop for big reads
        msrc.append(f"void *buf{i} = mmap2(0, {map_sz}, 3, 0x21, -1, 0); for(int rd = 0; rd < {sz}; rd += read(0, buf{i}+rd, {sz}-rd));")
      else:
        msrc.append(f"{self._render_dtype(b[1][0].dtype)} val{i}; read(0, &val{i}, {b[1][0].dtype.itemsize});")
    msrc.append("unsigned int st = inscount();")
    params = [(f'(void*)buf{i}' if b[1][0].addrspace == AddrSpace.GLOBAL else f'val{i}') for i,b in enumerate(bufs)]
    call = f"{function_name}({', '.join(params)});"
    # a threaded kernel runs every core_id slice in turn (the caller's core_id value is read and ignored)
    for i,b in enumerate(bufs):
      if b[1][0].op is Ops.PARAM and b[1][0].addrspace != AddrSpace.GLOBAL and b[1][0].expr == 'core_id':
        call = f"for (val{i} = 0; val{i} <= {int(b[1][0].vmax)}; val{i}++) {{ {call} }}"
    msrc.append(call)
    msrc.append("unsigned int et = inscount() - st; write(1, &et, sizeof(et));")
    for i,b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL: msrc.append(f"write(1, buf{i}, {b[1][0].max_numel()*b[1][0].dtype.itemsize});")
    msrc.append('exit(0); }')
    return '\n'.join(msrc)

class MockDSPProgram(Program[DSPDevice]):
  def __init__(self, dev:DSPDevice, obj:TinyELF): self.lib, self.signature = obj.lib, obj.signature
  def __call__(self, *bufs, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), vals:tuple[int, ...]=(), wait=False, **kw):
    with tempfile.NamedTemporaryFile(suffix=".out") as dsp_lib:
      dsp_lib.write(self.lib)
      dsp_lib.flush()
      os.chmod(dsp_lib.name, 0o0777)
      proc = subprocess.run(["qemu-hexagon-static", *(['-strace'] if DEBUG >= 5 else []), dsp_lib.name],
        input=b''.join([bytes(to_mv(x.va_addr, x.size)) for x in bufs] +
                       [struct.pack(unwrap(dt.fmt), x or 0) for x,(_,_,dt,_) in zip(vals, self.signature[len(bufs):])]),
        stdout=subprocess.PIPE, check=True)
    offset = 4
    for x in bufs:
      to_mv(x.va_addr, x.size)[:] = proc.stdout[offset:offset+x.size]
      offset += x.size
    assert offset == len(proc.stdout)
    return struct.unpack("I", proc.stdout[0:4])[0] / 1e9  # pretend it's 1 Ghz, but this is an inscount, not a time

# ***** hexagon-sim DSP (BEAM-search timing via Qualcomm's own instruction-set simulator) *****
#
# MOCKDSP's qemu-hexagon-static path times candidates via QEMU's inscount() pseudo-register --
# a raw instruction count, not remotely cycle-accurate, and blind to Hexagon-specific pipeline,
# vector-unit, or memory-hierarchy effects (see scripts/android/tinygrad_hexagon_bridge/README.md
# in the onnx-simplifier repo's "Removing TVM as a transport dependency"/qemu-vs-hexagon-sim note
# for the motivating case: real-hardware speed for a fixed kernel *shape* flipped between faster
# and slower than a baseline purely from cache/channel-count effects instruction count can't see).
#
# hexagon-sim is Qualcomm's own instruction-set simulator (ships in the Hexagon SDK's
# HEXAGON_Tools/*/Tools/bin/hexagon-sim) with a PMU-derived total-cycle count ("Pcycles=", printed
# once at process exit). Its default mode is a fast functional-only estimate not meaningfully
# better than instruction counting, but its `--timing` mode (used below) is a real
# pipeline/dual-issue/cache-hierarchy model: confirmed empirically (see the README section this
# lands with) to report an ~28x cycle difference between two kernels with the IDENTICAL
# instruction count, differing only in whether their memory access pattern stays cache-resident
# or not -- exactly the class of effect raw instruction counting is structurally blind to.
#
# Reading a cycle-counter register live from inside a standalone-sim binary doesn't work (the
# PCYCLE control register pair reads back 0 in this mode -- confirmed empirically in this
# project's separate hexagon_sim_harness.py work), so cycles are measured the same way that
# harness does: compile the SAME kernel wrapper twice, once calling the kernel body once and once
# calling it twice (REPEAT=1 vs REPEAT=2), run both under hexagon-sim, and take the *difference*
# in each run's total Pcycles. The simulator is deterministic, so this exactly isolates the cost
# of one kernel invocation and cancels the fixed process-startup/tear-down overhead.
#
# Kernel *inputs* are zero-initialized static buffers, not real data copied from the caller's
# DSPBuffers: cycle count for a fixed-control-flow kernel (no data-dependent branches -- true of
# every kernel this project generates, conv/gemm with static loop bounds) doesn't depend on the
# data values, only on the shapes/loop-bounds already baked into the generated source. This lets
# HexagonSimCompiler.compile() do the (expensive, ~1s) real hexagon-clang + hexagon-sim round trip
# once per distinct kernel source and cache it via the normal Compiler.compile_cached() path,
# instead of re-running the simulator on every __call__.

HEXSIM_ARCH = getenv("HEXSIM_ARCH", "v73")  # matches this project's real device (Snapdragon/Hexagon v73), not DSPCompiler's v65 baseline
HEXSIM_CLOCK_HZ = 1_000_000_000  # placeholder nominal clock (Hexagon v73 cDSP is close to 1 GHz) -- only the *relative* ranking of
                                  # returned times matters for BEAM; this scales Pcycles into a plausible-looking float, nothing more.

class HexagonSimRenderer(DSPRenderer):
  def __init__(self, target:Target):
    self.target, self.compiler, self.tensor_cores = target, HexagonSimCompiler(), _dsp_tcs()
    self._qf_math_on()
  def _render_defines(self, uops) -> list[str]: return ClangRenderer._render_defines(self, uops)
  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    # Plain hosted main() (hexagon-sim's standalone-OS mode has real libc) -- no raw trap0 dance
    # needed, unlike MockDSPRenderer's qemu-bare-metal entry. Buffers are static, zero-filled,
    # 128B-aligned (HVX vector width) arrays sized from the UOp shapes the renderer already knows
    # at render time; see the module docstring above for why real data isn't needed here.
    # `write()`-ing one byte of each output buffer at the end forces the compiler to treat the
    # whole kernel body as having an externally-observable side effect -- without this, -O1 sees
    # no consumer of the static buffers this synthetic main() writes and dead-code-eliminates the
    # entire kernel call (confirmed empirically: timings came back as exactly 0 without it).
    msrc = ['#include <unistd.h>', '#ifndef REPEAT\n#define REPEAT 1\n#endif', 'int main(void) {']
    global_idxs = []
    for i,b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL:
        sz = max(b[1][0].max_numel()*b[1][0].dtype.itemsize, 1)
        msrc.append(f"static unsigned char buf{i}[{sz}] __attribute__((aligned(128)));")
        global_idxs.append(i)
      else:
        msrc.append(f"{self._render_dtype(b[1][0].dtype)} val{i} = 0;")
    params = [(f'(void*)buf{i}' if b[1][0].addrspace == AddrSpace.GLOBAL else f'val{i}') for i,b in enumerate(bufs)]
    msrc.append(f"for (int r = 0; r < REPEAT; r++) {{ {function_name}({', '.join(params)}); }}")
    for i in global_idxs: msrc.append(f"write(1, buf{i}, 1);")
    msrc.append('return 0; }')
    return '\n'.join(msrc)

def _hexsim_tools_dir() -> pathlib.Path:
  root = getenv("HEXAGON_TOOLS", "") or getenv("HEXAGON_TOOLCHAIN", "")
  if not root: raise RuntimeError("HEXSIM=1 needs HEXAGON_TOOLS (or HEXAGON_TOOLCHAIN) set to a Hexagon SDK Tools/ dir with hexagon-sim")
  path = pathlib.Path(root)
  if not (path/"bin"/"hexagon-clang").exists() or not (path/"bin"/"hexagon-sim").exists():
    raise RuntimeError(f"{path} does not look like a Hexagon Tools dir (missing bin/hexagon-clang or bin/hexagon-sim)")
  return path

def _hexsim_env(tools:pathlib.Path, workdir:pathlib.Path) -> dict[str,str]:
  # hexagon-sim links libncurses.so.5, which modern distros only ship as .so.6 (same ABI for
  # this use) -- symlink a shim dir onto LD_LIBRARY_PATH, matching hexagon_sim_harness.py's fix.
  env = dict(os.environ)
  sim = tools/"bin"/"hexagon-sim"
  probe = subprocess.run(["ldd", str(sim)], capture_output=True, text=True, check=False)
  if "not found" not in probe.stdout: return env
  shim = workdir/"shim"
  shim.mkdir(exist_ok=True)
  for name in ("ncurses", "tinfo"):
    link = shim/f"lib{name}.so.5"
    if link.exists(): continue
    for lib_dir in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
      source = pathlib.Path(lib_dir)/f"lib{name}.so.6"
      if source.exists():
        with contextlib.suppress(FileExistsError): link.symlink_to(source)  # benign race under parallel BEAM workers
        break
  env["LD_LIBRARY_PATH"] = f"{shim}:{env.get('LD_LIBRARY_PATH', '')}"
  return env

class HexagonSimCompiler(Compiler):
  def __init__(self): super().__init__("compile_hexsim")

  def _compile_one(self, tools:pathlib.Path, src:str, repeat:int) -> bytes:
    with tempfile.TemporaryDirectory() as d:
      workdir = pathlib.Path(d)
      (workdir/"k.c").write_text(src)
      elf = workdir/"k.elf"
      cmd = [str(tools/"bin"/"hexagon-clang"), f"-m{HEXSIM_ARCH}", "-mhvx", "-mhvx-length=128B", "-O1",
             f"-DREPEAT={repeat}", str(workdir/"k.c"), "-o", str(elf), "-lm"]
      result = subprocess.run(cmd, capture_output=True, text=True, check=False)
      if result.returncode: raise CompileError(f"hexagon-clang failed:\n{result.stderr}")
      return elf.read_bytes()

  def compile(self, src:str) -> bytes:
    tools = _hexsim_tools_dir()
    elf1, elf2 = self._compile_one(tools, src, 1), self._compile_one(tools, src, 2)
    return struct.pack("<Q", len(elf1)) + elf1 + elf2

class HexagonSimProgram(Program[DSPDevice]):
  def __init__(self, dev:DSPDevice, obj:TinyELF):
    n = struct.unpack("<Q", obj.lib[:8])[0]
    self.elf1, self.elf2 = obj.lib[8:8+n], obj.lib[8+n:]

  def _run_pcycles(self, tools:pathlib.Path, elf_bytes:bytes) -> int:
    with tempfile.NamedTemporaryFile(suffix=".elf") as f:
      f.write(elf_bytes)
      f.flush()
      os.chmod(f.name, 0o755)
      env = _hexsim_env(tools, pathlib.Path(f.name).parent)
      # --timing enables hexagon-sim's cycle-accurate pipeline/dual-issue/cache-hierarchy model
      # (confirmed to change the reported Pcycles vs. the default fast functional-only mode --
      # see the README section this lands with); the default mode's Pcycles is a coarser,
      # instruction-scheduling-blind estimate much closer to plain instruction counting.
      result = subprocess.run(
        [str(tools/"bin"/"hexagon-sim"), f"-m{HEXSIM_ARCH}", "--timing", "--simulated_returnval", f.name],
        capture_output=True, text=True, env=env, timeout=900, check=False)
      output = result.stdout + result.stderr
      if result.returncode != 0: raise RuntimeError(f"hexagon-sim exit {result.returncode}:\n{output}")
      m = re.search(r"Pcycles=(\d+)", output)
      if m is None: raise RuntimeError(f"hexagon-sim output has no Pcycles= line:\n{output}")
      return int(m.group(1))

  def __call__(self, *bufs, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), vals:tuple[int, ...]=(), wait=False, **kw):
    tools = _hexsim_tools_dir()
    base, twice = self._run_pcycles(tools, self.elf1), self._run_pcycles(tools, self.elf2)
    return max(twice - base, 0) / HEXSIM_CLOCK_HZ
