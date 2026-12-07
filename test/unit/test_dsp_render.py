import unittest
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Target, Context, getenv
from tinygrad.codegen import to_program
from tinygrad.runtime import ops_dsp
from tinygrad.runtime.ops_dsp import MockDSPRenderer
from tinygrad.codegen.opt import tc

class _NoCompile:
  def compile_cached(self, src:str) -> bytes: return b""
  def compile(self, src:str) -> bytes: return b""

def dsp_source(t:Tensor, tensor_cores=None) -> str:
  ast = t.schedule_linear().src[-1].src[0]
  ren = MockDSPRenderer(Target(device="DSP"))
  if tensor_cores is not None: ren.tensor_cores = tensor_cores
  ren.compiler = _NoCompile()  # render only: the point is the source text, and a bad source shouldn't cost a compile
  return to_program(ast, ren).src[2].arg

def max_chain(n:int, dtype) -> Tensor:
  x = Tensor.empty(4096, dtype=dtype)
  for _ in range(n): x = x.maximum(Tensor.empty(4096, dtype=dtype))
  return x

class TestDSPRender(unittest.TestCase):
  def test_float_max_chain_source_is_linear(self):
    # a float MAX rendered as a ternary names each operand twice, and single-use ALU results are inlined into their
    # consumer, so a chain of n maxes grew as 2**n in source text (>6 GB host memory for one test_ops case)
    for dt in (dtypes.float32, dtypes.int32):
      with self.subTest(dtype=dt):
        s8, s16 = len(dsp_source(max_chain(8, dt))), len(dsp_source(max_chain(16, dt)))
        self.assertLess(s16, 3 * s8, f"{dt}: source grew {s8} -> {s16} chars for 8 -> 16 chained maxes")

  def test_reduce_upcasts_contiguous_output_axis(self):
    # a per-element dot product (nothing broadcasts): the 128 contiguous outputs become one vector accumulator instead of the
    # reduce being unrolled over scalar gathers
    a, b = Tensor.empty(32, 1024, dtype=dtypes.half), Tensor.empty(32, 1024, dtype=dtypes.half)
    src = dsp_source((a.float() * b.float()).sum(axis=0))
    self.assertIn("float128", src)

  def test_upcast_odd_width(self):
    # HVX_UPCAST_ODD: an axis no power-of-two vector width divides (attention's 900 keys) takes its largest divisor up to the lane
    # budget (100: three HVX vectors and a 4-lane tail), not a 4-lane upcast -- only where every buffer reads it at unit stride
    from tinygrad.codegen.opt import heuristic
    old = heuristic.HVX_UPCAST_ODD
    try:
      heuristic.HVX_UPCAST_ODD = 1
      src = dsp_source(Tensor.empty(1800, 900).softmax(-1))     # the row reduction keeps the 900 axis apart
    finally: heuristic.HVX_UPCAST_ODD = old
    self.assertIn("E_1800_9_100", src)

  def test_rope_rotate_half_is_vector(self):
    # Qwen3's q RoPE on [rows, heads, hd], then the transpose to [heads, rows, hd]: the rotate-half's Concat masks the two halves.
    # Upcast, they mixed lanes i and i+64, the rows took the rest as gathers and every lane was scalar code (491 us on the V68).
    # With HVX_EW_DROP_MASKED the halves are a loop and each is one whole-vector select under the math (nested splat WHERE): 29 us
    from tinygrad.codegen.opt import heuristic
    def rope(rows:int) -> Tensor:
      x, cos, sin = Tensor.empty(rows, 16, 128), Tensor.empty(rows, 1, 128), Tensor.empty(rows, 1, 128)
      return (x * cos + Tensor.cat(-x[..., 64:], x[..., :64], dim=-1) * sin).permute(1, 0, 2).contiguous()
    old = heuristic.HVX_EW_DROP_MASKED
    try:  # (two row counts: a kernel's program is cached by its AST, whatever the flag)
      heuristic.HVX_EW_DROP_MASKED = 0
      self.assertNotIn("ext_vector_type", dsp_source(rope(16)), "the masked-upcast default changed: update this test")
      heuristic.HVX_EW_DROP_MASKED = 1
      src = dsp_source(rope(32))
    finally: heuristic.HVX_EW_DROP_MASKED = old
    self.assertNotRegex(src, r"\bfloat (alu|val)\d+ = ", "RoPE lanes rendered as scalar code")
    self.assertIn("(Lidx2_0!=0)?val0:", src)

  def test_odd_width_qf_helpers_are_vector(self):
    # an odd-width (100-lane) qfloat exp is the 32-lane vector helper on padded registers, not 100 scalar calls
    out = ops_dsp._hvx_chunked(100, lambda c: f"__tg_exp2_v({c})", ["x"])
    self.assertEqual(out.count("__tg_exp2_v("), 4)
    self.assertIn(",".join(map(str, range(100))) + ")", out)

  def test_gathered_row_loads_whole(self):
    # a row gather (a loaded row index * 256 + lane) whose rows are split into two 128-lane chunks: lane 0's index renders
    # as row + chunk and the other lanes' as (chunk + row) + k, the same sum in another order. memory_coalescing keyed its
    # groups on the exact UOp, so lane 0 was its own group and the row came out as 1 + 64 + 32 + 16 + 8 + 4 + 1 + 1 + 1
    # misaligned pieces (BEVFormer's sparse SCA reduce: 8.5 -> 0.7 ms on the phone once it is one load per chunk)
    rows, idx = Tensor.empty(64 * 256), Tensor.empty(6, 16, dtype=dtypes.int32)
    ok = idx < 64
    elems = (idx * ok.cast(dtypes.int32)).reshape(-1, 1) * 256 + Tensor.arange(256, dtype=dtypes.int32).reshape(1, 256)
    g = Tensor(rows.uop.index(elems.reshape(-1).uop)).reshape(6, 16, 256)
    src = dsp_source((g * ok.cast(dtypes.float32).reshape(6, 16, 1)).sum(0))
    self.assertNotRegex(src, r"\bfloat(64|32|16|8|4)_u\b", "a gathered row was split into narrower unaligned loads")
    self.assertIn("float128", src)

  def test_splat_where_fp16(self):
    # a row pad of fp16 (BEVFormer's can-bus row padded to 64 rows for the HMX): the select's condition is the row, one scalar for
    # all 128 lanes, so it is one whole-vector select; per lane it was 128 scalar fp16 selects per row (0.68 ms on the V69)
    src = dsp_source(Tensor.empty(1, 128, dtype=dtypes.half).pad(((0, 63), (0, 0))).contiguous())
    self.assertIn("((Lidx0<1)?val0:", src)
    self.assertNotIn("val0[1]", src)

  def test_revec_cmp_floor_cast_where(self):
    # HVX_REVEC_CMP: floor (TRUNC + compare + select), float -> int32 and a bounds-gated select become vector code (the integer
    # trunc / f2i helpers and an int-mask bit select) instead of one scalar statement per lane; off, they stay per lane
    def graph(n):  # a different size per render: the same kernel would come back from the program cache
      fl = Tensor.empty(n).floor()
      return ((fl >= 0) & (fl < 25)).where(fl.cast(dtypes.int32) * 8 + 3, 0)
    old = ops_dsp.HVX_REVEC_CMP
    try:
      ops_dsp.HVX_REVEC_CMP = 1
      src = dsp_source(graph(4096))
    finally: ops_dsp.HVX_REVEC_CMP = old
    for helper in ("__hvx_trunc128(", "__hvx_f2i128(", "__hvx_m128 _m"): self.assertIn(helper, src)
    self.assertNotIn("union{float f;unsigned u;}", src, "a lane still went through the scalar trunc")
    self.assertIn("union{float f;unsigned u;}", dsp_source(graph(8192)))

  def test_revec_cmp_keeps_splats_scalar(self):
    # a splat of one scalar compare / select (a per-sample weight broadcast over 32 channel lanes) stays scalar + one splat
    rows, w = Tensor.empty(64, 32), Tensor.empty(64)
    out = (rows * ((w >= 0) & (w < 1)).where(w, 0.0).reshape(64, 1)).sum(0)
    old = ops_dsp.HVX_REVEC_CMP
    try:
      ops_dsp.HVX_REVEC_CMP = 1
      src = dsp_source(out)
    finally: ops_dsp.HVX_REVEC_CMP = old
    self.assertNotIn("__hvx_m32 _m", src)

  def test_splat_scalar_keeps_float_weights_scalar(self):
    # HVX_SPLAT_SCALAR: a splat of one scalar float op (the generated MSDA's bilinear tap weight, broadcast over a head's 32
    # channels) stays that scalar op + one vsplat instead of a vector op on splatted operands
    from tinygrad.uop.ops import UOp
    buf = UOp.placeholder((4,), dtypes.float32, 0)
    a, b = buf.index(UOp.const(0, dtypes.int32)).load(), buf.index(UOp.const(1, dtypes.int32)).load()
    x = UOp.stack(*[a * b + a] * 32)
    old = ops_dsp.HVX_SPLAT_SCALAR
    try:
      ops_dsp.HVX_SPLAT_SCALAR = 0
      self.assertIsNotNone(ops_dsp.hvx_revectorize(x))
      ops_dsp.HVX_SPLAT_SCALAR = 1
      self.assertIsNone(ops_dsp.hvx_revectorize(x))
    finally: ops_dsp.HVX_SPLAT_SCALAR = old

  def test_strided_reduce_prefetches_rows_ahead(self):
    # a reduction down the rows of a row-major (512, 1024) half matrix: the load moves 2 KB per reduce step, so it prefetches
    # HVX_PREFETCH_STRIDES (4) rows ahead, not HVX_PREFETCH bytes (one row)
    src = dsp_source(Tensor.empty(512, 1024, dtype=dtypes.half).float().sum(0))
    self.assertIn("+8192)", src)

  def test_int_add_is_one_vector_op(self):
    src = dsp_source(Tensor.empty(4096, dtype=dtypes.int32) + Tensor.empty(4096, dtype=dtypes.int32))
    self.assertRegex(src, r"\*\(\(int128\*\)\(\(data1_4096\+alu0\)\)\)\)\+\(")  # one int128 + int128 (loads rendered inline)
    self.assertNotIn("val0[1]", src)  # no per-lane constructor

  def test_float_depthwise_conv_upcast_fits_hvx_vector(self):
    # v65 has 128-byte HVX vectors. A 64-lane f32 upcast creates an invalid 256-byte vector and
    # miscomputes depthwise Conv; the heuristic must cap this reduction at 32 f32 lanes.
    x = Tensor.empty(1, 64, 64, 128)
    w = Tensor.empty(64, 1, 3, 3, dtype=dtypes.float16)
    b = Tensor.empty(64, dtype=dtypes.float16)
    with Context(DSP_V65_HW=1): src = dsp_source(x.conv2d(w, b, stride=2, groups=64, padding=1))
    self.assertNotIn("float64", src)
    self.assertNotIn("float128", src)

  @unittest.skipUnless(getenv("MOCKDSP"), "requires MOCKDSP=1")
  def test_float_depthwise_conv_matches_cpu(self):
    rng = np.random.default_rng(7)
    x = rng.normal(0, 2, (1, 64, 64, 128)).astype(np.float32)
    w = rng.normal(0, 0.15, (64, 1, 3, 3)).astype(np.float16)
    b = rng.normal(0, 0.15, (64,)).astype(np.float16)
    with Context(PARALLEL=0, DSP_V65_HW=1):
      dsp = Tensor(x, device="DSP").conv2d(Tensor(w, device="DSP"), Tensor(b, device="DSP"),
                                             stride=2, groups=64, padding=1).numpy()
      cpu = Tensor(x, device="CPU").conv2d(Tensor(w, device="CPU"), Tensor(b, device="CPU"),
                                             stride=2, groups=64, padding=1).numpy()
    np.testing.assert_allclose(dsp, cpu, atol=1e-4, rtol=1e-4)

  @unittest.skipUnless(getenv("MOCKDSP"), "requires MOCKDSP=1")
  def test_float_1x1_conv_matches_cpu(self):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(1, 64, 32, 64)).astype(np.float32)
    w = rng.normal(size=(64, 64, 1, 1)).astype(np.float16)
    b = rng.normal(size=(64,)).astype(np.float16)
    with Context(PARALLEL=0, DSP_V65_HW=1):
      dsp = Tensor(x, device="DSP").conv2d(Tensor(w, device="DSP"), Tensor(b, device="DSP")).numpy()
      cpu = Tensor(x, device="CPU").conv2d(Tensor(w, device="CPU"), Tensor(b, device="CPU")).numpy()
    np.testing.assert_allclose(dsp, cpu, atol=1e-4, rtol=1e-4)

class TestDSPHalf(unittest.TestCase):
  # __fp16 is storage-only on Hexagon and clang miscompiles it (vector converts become uitofp of the bits), so half is
  # emulated: fp16 bits in memory, float32 math, no __fp16 anywhere in the kernel source
  def test_half_is_emulated(self):
    x = Tensor.empty(256, dtype=dtypes.half)
    with Context(DSP_V65_HW=1): src = dsp_source((x.sigmoid() * x).cast(dtypes.half))
    self.assertNotIn("__fp16", src)
    self.assertIn("float", src)

  def test_fp16_exp_four_vectors(self):
    # an fp16 exp2 (the qf16 polynomial, ~20 dependent ops per vector) runs four vectors' chains at once: 128 lanes, then 2 more
    # (HVX_EW_EXP_LANES=256; the attention's exp over raw tiles 117 -> 74 us per head on the V69)
    x, m = Tensor.empty(30, 30, 1024, dtype=dtypes.half), Tensor.empty(30, 1, 1024, dtype=dtypes.half)
    self.assertRegex(dsp_source((x - m).exp2()), r"void E_\w*_128_2\(")

  def test_thread_balance_slices(self):
    # 30 rows of vectors on a pool of 4: 15 slices over the 4 threads (94%), not 3 threads (75%) -- HVX_THREAD_BALANCE
    R = ops_dsp.MockDSPRenderer
    old = R.has_threads, R.pool_threads, R.global_max
    R.has_threads, R.pool_threads, R.global_max = True, 4, property(lambda self: (32, 0, 0))
    try: src = dsp_source(Tensor.empty(30, 450, 64, dtype=dtypes.half).max(1))
    finally: R.has_threads, R.pool_threads, R.global_max = old
    self.assertIn("void r_2_15_64_450(", src)

  def test_scalar_kernel_threads(self):
    # a sigmoid over a 2-wide slice of 900 rows (the decoder's reference points) stays scalar (its rows gather); it does a vector's
    # work per element, so it takes the thread pool (one thread before: 0.15-0.3 ms per call on the V69)
    R = ops_dsp.MockDSPRenderer
    attrs = ("has_threads", "pool_threads", "global_max", "thread_min_elems", "thread_work_weighted")
    old = {a: R.__dict__.get(a) for a in attrs}
    R.has_threads, R.pool_threads, R.global_max = True, 4, property(lambda self: (32, 0, 0))
    R.thread_min_elems, R.thread_work_weighted = 16 << 10, True
    try: src = dsp_source((Tensor.empty(900, 10)[:, :2] + Tensor.empty(900, 2)).sigmoid())
    finally:
      for a, v in old.items():
        if v is None: delattr(R, a)
        else: setattr(R, a, v)
    self.assertIn("void E_225_2_4(", src)

  def test_gated_reduce(self):
    # a sum over a loop of where(mask, term, 0) with the mask per loop step (BEVFormer's per-(camera, query) visibility): the
    # accumulate is conditional and the term's loads and math are inside the if (codegen GATED_REDUCE, sink_into_ifs), its
    # accumulate one vector add
    m, a = Tensor.empty(6, 100, dtype=dtypes.uint8), Tensor.empty(6, 100, 8, 32)
    k = dsp_source((m != 0).reshape(6, 100, 1, 1).where(a * a + a, 0.0).sum((0, 2))).split("/* DSP boilerplate")[0]
    body = k.split("for (int Ridx0 = 0; Ridx0 < 6; Ridx0++) {", 1)[1]
    self.assertRegex(body.lstrip(), r"^unsigned char val0 = [^;]*;\s*if \(\(val0!=")
    inside = body.split("if ((val0!=", 1)[1]
    self.assertIn("float32 val", inside)                    # the term's loads moved in
    self.assertRegex(inside, r"\*\(\(float32\*\)\(\(buf0\+0\)\)\) = ")

  def test_gathered_params_marked(self):
    # a load at an address computed from a loaded value (rows gathered by index) marks its parameter for the graph emitter's VTCM
    # priority (/* vtcm-gathered: j */): from DDR every gathered row is a cache miss (the generated MSDA's value rows)
    rows, idx = Tensor.empty(1000 * 32), Tensor.empty(64, dtype=dtypes.int32)
    el = (idx.reshape(64, 1) * 32 + Tensor.arange(32, dtype=dtypes.int32).reshape(1, 32)).reshape(-1)
    self.assertIn("/* vtcm-gathered: 1 */", dsp_source(Tensor(rows.uop.index(el.uop)).reshape(64, 32) * 2))

class TestDSPQfloat(unittest.TestCase):
  # HVX_ARCH>=v68 turns on qfloat lowering; flip the module flag directly so this runs without a v68 toolchain
  def setUp(self): self.prev, ops_dsp.HVX_QFLOAT = ops_dsp.HVX_QFLOAT, True
  def tearDown(self): ops_dsp.HVX_QFLOAT = self.prev

  def test_product_of_computed_values_is_renormalized(self):
    # qf32 x qf32 without renormalizing is the badly inaccurate case (21% worst-case relative error on hardware):
    # both operands of such a multiply must go through the sf barrier helper
    a, b, c, d = (Tensor.empty(4096) for _ in range(4))
    src = dsp_source((a - b) * (c + d))
    self.assertIn("__hvx_mul_f", src)
    # (HVX_QF_BAR_VOR: the barrier is an integer identity on the bits, which the scheduler can interleave; else an empty asm)
    self.assertIn("a = __hvx_bar(a); b = __hvx_bar(b);" if ops_dsp.HVX_QF_BAR_VOR else '__asm__("" : "+v"', src)
    if ops_dsp.HVX_QF_BAR_VOR: self.assertIn("__builtin_HEXAGON_V6_vor_128B(b, b)", src)

  def test_widened_half_times_constant_is_renormalized(self):
    # half widened to float is qf32 in LLVM's hands, so even a multiply by a constant goes through the sf barrier helper (a
    # MatMul -> scale -> head transpose: the scale fused into the fp16 product's cast back was cos 0.007 on the V69 phone)
    self.assertIn("__hvx_mul_f", dsp_source(Tensor.empty(4096, dtype=dtypes.half).float() * 0.25))

  def test_plain_arithmetic_is_left_to_llvm(self):
    # a multiply with a loaded operand, and adds of products, are accurate as LLVM lowers them: no helper
    a, b, w = Tensor.empty(4096), Tensor.empty(4096), Tensor.empty(4096)
    src = dsp_source(a * w + b * w)
    self.assertNotIn("__hvx_", src)

  def test_float_max_is_a_vector_op(self):
    # a row max (softmax) stays scalar as the (a<b)?b:a statement expression; on qfloat targets it is HVX's vmax
    src = dsp_source(Tensor.empty(48, 2048, dtype=dtypes.half).max(axis=0))
    self.assertIn("__builtin_elementwise_max(", src)

  def test_off_below_v68(self):
    ops_dsp.HVX_QFLOAT = False
    a, b, c, d = (Tensor.empty(2048) for _ in range(4))
    self.assertNotIn("__hvx_", dsp_source((a - b) * (c + d)))

class TestDSPQfMath(unittest.TestCase):
  # QF_MATH (v68+): EXP2 / RECIPROCAL are not decomposed (tinygrad's decomposition needs vector int<->float conversion, v73+)
  # but rendered as conversion-free HVX helpers, and float division as a * reciprocal(b), so they vectorize
  def setUp(self): self.prev, ops_dsp.QF_MATH = ops_dsp.QF_MATH, True
  def tearDown(self): ops_dsp.QF_MATH = self.prev

  def test_exp_is_a_vector_helper(self):
    src = dsp_source(Tensor.empty(4096).exp())
    self.assertIn("__TG_EXP2(", src)
    self.assertIn("__tg_exp2_v(", src)  # a whole-HVX-register width is used
    self.assertIn("0x4B400000", src)    # magic-number rounding, no float->int conversion

  def test_sqrt_is_a_vector_helper(self):
    src = dsp_source(Tensor.empty(4096).sqrt())
    self.assertIn("__TG_SQRT(", src)
    self.assertIn("0x5F3759DF", src)

  def test_half_exp_is_an_hf_helper(self):
    # a half exp (float EXP2 cast back to half) at a 64-lane multiple: the hf helper, 64 lanes per register
    src = dsp_source(Tensor.empty(48, 1024, dtype=dtypes.half).exp())
    self.assertIn("__tg_exp2_h128(", src)
    self.assertIn("static inline __hvx_h __tg_exp2_h(", src)

  def test_half_division_is_reciprocal(self):
    # a vector hf division (scalarized by clang) renders as a * (1 / b), the reciprocal through the float helper
    src = dsp_source(Tensor.empty(48, 1024, dtype=dtypes.half) / Tensor.empty(48, 1024, dtype=dtypes.half))
    self.assertIn("__TG_RECIP(__builtin_convertvector(", src)
    self.assertNotRegex(src, r"val\d+/")

  def test_helper_macro_takes_a_lane_constructor(self):
    # an operand built from two half-width loads is a lane constructor with commas: the dispatch macro must be variadic
    src = dsp_source(Tensor.empty(4096).exp())
    self.assertIn("#define __TG_EXP2(...)", src)

  def test_division_is_reciprocal(self):
    src = dsp_source(Tensor.empty(4096) / (Tensor.empty(4096) + 1))
    self.assertIn("__TG_RECIP(", src)
    self.assertNotIn(")/(", src)

  def test_off(self):
    ops_dsp.QF_MATH = False
    self.assertNotIn("__TG_EXP2", dsp_source(Tensor.empty(2048).exp()))

  def test_log_is_a_vector_helper(self):
    # LOG2 is the conversion-free helper, not xlog2's compare chain (scalar on v69: float <-> int both ways)
    src = dsp_source(Tensor.empty(4096).log())
    self.assertIn("__TG_LOG2(", src)
    self.assertIn("__tg_log2_v(", src)
    self.assertNotIn("__builtin_inff()", src.split("noinline")[-1], "a special case of xlog2 is still in the kernel")

  def test_scalar_helpers_exact_on_host(self):
    # the scalar log2 against numpy (1 ulp-level), and the inline half -> float cast bit-exact for all 65536 halves, built with the
    # host compiler (the vector forms need HVX: checked on the phone)
    import shutil, subprocess, tempfile, pathlib, os
    cc = (os.environ.get("CC") or "clang").split()[0]
    if shutil.which(cc) is None: self.skipTest("no host C compiler")
    pre = [l for l in dsp_source(Tensor.empty(64).log()).splitlines() if l.startswith("static inline float __tg_")]
    xs = np.concatenate([np.geomspace(1e-38, 1e38, 20000, dtype=np.float32), np.linspace(0.5, 2, 20001, dtype=np.float32),
                         np.array([1e-40, 3e-39, 0, -0.0, -1, np.inf, np.nan], dtype=np.float32)])
    c = "\n".join(["#include <stdio.h>", *pre, ops_dsp._H2F, "int main(void) { float x; unsigned short u;",
      " while (scanf(\"%a\", &x) == 1) printf(\"%a\\n\", __tg_log2_s(x));",
      " for (unsigned i = 0; i < 65536; i++) { u = i; float f = __tg_h2f(u); unsigned b; __builtin_memcpy(&b, &f, 4); printf(\"%u\\n\", b); }",
      " return 0; }"])
    with tempfile.TemporaryDirectory() as d:
      (pathlib.Path(d) / "t.c").write_text(c)
      subprocess.run([cc, "-O2", "-o", f"{d}/t", f"{d}/t.c"], check=True)
      out = subprocess.run([f"{d}/t"], input="\n".join(float(x).hex() for x in xs), capture_output=True, text=True, check=True).stdout.split()
    got = np.array([float.fromhex(v) if "nan" not in v and "inf" not in v else float(v) for v in out[:len(xs)]], dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"): ref = np.log2(xs.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=3e-7, atol=3e-7)
    h2f = np.array(out[len(xs):], dtype=np.uint64).astype(np.uint32)
    ref16 = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32).view(np.uint32)
    ok = (h2f == ref16) | (np.isnan(h2f.view(np.float32)) & np.isnan(ref16.view(np.float32)))
    self.assertTrue(ok.all(), f"{(~ok).sum()} halves widened wrong")

  def test_scalar_half_to_float_is_inline(self):
    # a scalar half -> float cast is the inline bit widening, not clang's __extendhfsf2 call (the decoder's fp16 GEMM rows of 10
    # widened for the bias add: 70-85 -> 39-49 us a call on the V69)
    prev, ops_dsp.HVX_QFLOAT = ops_dsp.HVX_QFLOAT, True
    try: src = dsp_source(Tensor.empty(10, dtype=dtypes.half).float() + Tensor.empty(10))
    finally: ops_dsp.HVX_QFLOAT = prev
    self.assertIn("__tg_h2f(__builtin_bit_cast(unsigned short, val", src)

  def test_gather_math_rows_are_lanes(self):
    # HVX_GATHER_MATH: the decoder's reference-point update (inverse sigmoid of 3 columns of a 900 x 10 regression, + sigmoid):
    # 30 rows as the lanes through stride-10 / stride-3 gathers, the clip's compare + select as int masks, the strided stores
    # lanes of one named vector. Off, it stays one scalar statement per value
    from tinygrad.codegen.opt import heuristic
    def graph(n):
      reg, ref = Tensor.empty(n, 10), Tensor.empty(n, 3)
      x = ref.clip(0, 1)
      return (reg[:, 0:3] + (x.maximum(1e-5) / (1 - x).maximum(1e-5)).log()).sigmoid()
    prev, ops_dsp.HVX_QFLOAT = ops_dsp.HVX_QFLOAT, True
    old = heuristic.HVX_GATHER_MATH
    try:
      heuristic.HVX_GATHER_MATH = 3
      src = dsp_source(graph(900))
      heuristic.HVX_GATHER_MATH = 0
      off = dsp_source(graph(1800))
    finally: ops_dsp.HVX_QFLOAT, heuristic.HVX_GATHER_MATH = prev, old
    for frag in ("float30 ", "__tg_log2_v(", "__hvx_m30 _m", "[29];", "static inline float30 __tg_gather30_"): self.assertIn(frag, src)
    self.assertNotIn("float30 ", off)
    self.assertFalse(ops_dsp._CMP_SCOPE[0], "the compare scope leaked out of the render")

class TestDSPL2Stream(unittest.TestCase):
  # HVX_L2STREAM_KB (v68+): an input stream whose per-iteration footprint is one 2-D box gets one l2fetch box per chunk, issued
  # from a strip-mined outer loop; contiguous whole-vector streams keep their dcfetches
  def setUp(self): self.prev, ops_dsp.HVX_QFLOAT, ops_dsp.HVX_L2STREAM_KB = (ops_dsp.HVX_QFLOAT, ops_dsp.HVX_L2STREAM_KB), True, 16
  def tearDown(self): ops_dsp.HVX_QFLOAT, ops_dsp.HVX_L2STREAM_KB = self.prev

  def test_subline_rows_strip_mined(self):
    # row sums of a (900, 32) float matrix read as float4s (BEVFormer's LayerNorm statistics): 128 rows of 128 bytes per chunk,
    # the first chunk fetching itself and the next, then only the next; the hot loop has no branch
    src = dsp_source(Tensor.empty(900, 32).sum(1)).split("/* DSP boilerplate")[0]
    self.assertIn("for (int Lidx1_c = 0; Lidx1_c < 900; Lidx1_c += 128) {", src)
    self.assertIn("int _o = Lidx1_c ? Lidx1_c+128 : 0, _n = Lidx1_c+256 < 900 ? Lidx1_c+256 : 900; _n -= _o;", src)
    self.assertRegex(src, r"__tg_l2box\(\(const char\*\)\(data1_28800\+\(\(_o<<5\)\+4\)\)\+-16, 128u, 128, _n\)")
    self.assertIn("for (int Lidx1 = Lidx1_c; Lidx1 < (Lidx1_c+128 < 900 ? Lidx1_c+128 : 900); Lidx1++) {", src)
    self.assertIn("}}", src)

  def test_transpose_columns_box(self):
    # a transpose reads 32 rows per output tile, the next tile 128 bytes on: "cols" boxes of 32 rows at the row stride, and no
    # dcfetches (theirs were a whole outer step ahead: the attention's transposes 251 -> 169 us per call on the V69)
    src = dsp_source(Tensor.empty(32, 2048).T.contiguous()).split("/* DSP boilerplate")[0]
    self.assertRegex(src, r"__tg_l2box\([^;]*, 8192u, _n\*128, 32\)")
    self.assertNotIn("dcfetch", src)

  def test_contiguous_vectors_keep_dcfetch(self):
    src = dsp_source(Tensor.empty(900, 256).cast(dtypes.half)).split("/* DSP boilerplate")[0]
    self.assertNotIn("__tg_l2box(", src)
    self.assertIn("__builtin_HEXAGON_Y2_dcfetch(", src)

  def test_off(self):
    ops_dsp.HVX_L2STREAM_KB = 0
    self.assertNotIn("__tg_l2box(", dsp_source(Tensor.empty(800, 32).sum(1)))

  def test_box_fit(self):
    self.assertEqual(ops_dsp._l2_box([(0, 64), (512, 640)]), None)                  # rows of different widths
    self.assertEqual(ops_dsp._l2_box([(1024, 1152), (0, 128), (512, 640)]), (0, 128, 512, 3))
    self.assertEqual(ops_dsp._l2_box([(0, 16), (16, 32), (32, 128)]), (0, 128, 128, 1))

class TestDSPSplatRecip(unittest.TestCase):
  # a reciprocal of a splat: one scalar reciprocal, or (a lane of a vector) one vector reciprocal for every lane
  def setUp(self): self.prev, ops_dsp.HVX_QFLOAT, ops_dsp.QF_MATH = (ops_dsp.HVX_QFLOAT, ops_dsp.QF_MATH), True, True
  def tearDown(self): ops_dsp.HVX_QFLOAT, ops_dsp.QF_MATH = self.prev

  def test_scalar_divisor(self):
    src = dsp_source(Tensor.empty(64, 32) / Tensor.empty(64).reshape(64, 1)).split("/* DSP boilerplate")[0].split("void E_")[1]
    self.assertIn("((float32)(1.0f/val0))", src)
    self.assertNotIn("__TG_RECIP(", src)

  def test_lane_divisors_hoisted(self):
    # x / splat(v[k]) for lanes k of one loaded vector v (the attention's transposed P / row sums): one RECIPROCAL(v), right
    # after v, and multiplies by splats of its lanes
    from tinygrad.uop.ops import UOp, Ops
    seen: list = []
    orig = ops_dsp._transpose_groups
    ops_dsp._transpose_groups = lambda ren, uops: seen.append(uops) or orig(ren, uops)
    try: dsp_source(Tensor.empty(4096) * 3)
    finally: ops_dsp._transpose_groups = orig
    v = next(u for u in seen[0] if u.op is Ops.LOAD and u.max_numel() > 1)
    n = v.max_numel()
    lanes = [UOp(Ops.INDEX, dtypes.float32, (v, UOp(Ops.CONST, dtypes.int, (), k))) for k in range(3)]
    divs = [UOp(Ops.FDIV, dtypes.float32, (v, UOp(Ops.STACK, dtypes.float32, (lane,) * n))) for lane in lanes]
    out = ops_dsp._hoist_splat_recip([v, *divs])
    self.assertEqual([u.op for u in out], [Ops.LOAD, Ops.RECIPROCAL] + [Ops.INDEX, Ops.STACK, Ops.MUL] * 3)
    self.assertTrue(all(u.src[0] is out[1] for u in out if u.op is Ops.INDEX))

class TestDSPVrmpyGemv(unittest.TestCase):
  # a W8A8 decode GEMV: one uint8 activation row times int8 weights, int32 accumulation -- exactly vrmpybusv (u8 x s8 dot4)
  K, N = 576, 1536

  def test_rowmajor_gemv_uses_vrmpybusv(self):
    # M=1 (no range of its own on the activation side) and mixed u8 x s8 dtypes both used to keep the TC from matching
    src = dsp_source(Tensor.empty(1, self.K, dtype=dtypes.uint8).matmul(Tensor.empty(self.K, self.N, dtype=dtypes.int8), dtype=dtypes.int32))
    self.assertIn("__builtin_HEXAGON_V6_vrmpybusv_acc_128B", src)

  def test_packed_gemv_is_one_weight_vector_per_vrmpy(self):
    # over Wp[N/32][K/4][32][4] each vrmpy's weights are one contiguous 128-byte load, and the 32-lane int32 accumulator
    # stays one HVX register (an aligned register array accessed as a vector, not 32 scalar loads/stores per step)
    x = Tensor.empty(1, self.K, dtype=dtypes.uint8).reshape(1, self.K//4, 1, 4)
    wp = Tensor.empty(self.N//32, self.K//4, 32, 4, dtype=dtypes.int8)
    with Context(TC_OPT=1): src = dsp_source((x * wp).sum((1, 3), dtype=dtypes.int32).reshape(self.N))
    self.assertIn("__builtin_HEXAGON_V6_vrmpybusv_acc_128B", src)
    self.assertIn("*((signed_char128*)((data2_", src)
    self.assertNotIn("signed_char32 ", src)
    self.assertIn("__attribute__((aligned(128)))", src)
    self.assertIn("*((int32*)((buf0+0)))", src)
    self.assertNotIn("*(buf0+1)", src)

class TestDSPHmx(unittest.TestCase):
  # the V69 HMX fp16 TensorCore: whole 32x32 tiles in the HMX tile layout. By default the renderer keeps the accumulator
  # inside HMX across the reduce loop (rows packed straight into VTCM with HVX, one load pair per K block, one store per
  # output tile); hmx_acc=False keeps the plain tile op. MOCKDSP builds the scalar reference (-DHMX_REF) of either.
  def src(self, M, K, N, dtype=dtypes.half, acc=True):
    t = Tensor.empty(M, K, dtype=dtype).matmul(Tensor.empty(K, N, dtype=dtype), dtype=dtype)
    old, MockDSPRenderer.hmx_acc = MockDSPRenderer.hmx_acc, acc
    try: return dsp_source(t, tc.hexagon_hmx + tc.hexagon_v65)
    finally: MockDSPRenderer.hmx_acc = old

  def test_half_matmul_keeps_accumulator_in_hmx(self):
    src = self.src(64, 64, 64)
    kernel = src[src.index("__attribute__((noinline)) void"):]
    self.assertIn("activation.hf = mxmem(%0,%1):deep", src)
    self.assertIn("weight.hf = mxmem(%2,%3)", src)
    self.assertIn("mxmem(%0,%1):after.hf = acc", src)
    self.assertIn("#ifdef HMX_REF", src)
    # begin before the reduce loop; inside it only packing into loop-indexed VTCM slots; after it one spanning load pair
    # over all K tiles, then the store
    loop = kernel.index("for (int Ridx0")
    self.assertLess(kernel.index("__hmx_begin();"), loop)
    self.assertIn("= __hmx_ca(", kernel)
    self.assertNotIn("__hmx_mac(_a, _b)", kernel)
    # (B's two N tiles cached by the inner loop: the paired output's two spans, and the single tile's in its two branches)
    self.assertEqual(kernel.count("__hmx_mac_span("), 4)
    self.assertLess(loop, kernel.index("__hmx_mac_span("))
    self.assertLess(kernel.index("__hmx_mac_span("), kernel.index("__hmx_store_d(0)" if ops_dsp.HMX_DEFER else "__hmx_store()"))
    # no 2 KB tile values, no per-K accumulator round trip
    self.assertNotIn("__WMMA_32_32_32_half_half(", kernel)
    self.assertNotIn("__fp161024", kernel)

  def test_rows_packed_with_hvx(self):
    kernel = self.src(64, 64, 64).split("__attribute__((noinline)) void", 1)[1]
    self.assertEqual(kernel.count("__hmx_pack2("), 16)  # 16 row pairs of B per K block
    # A's two K blocks together from whole 128-byte row lines (HMX_PACK_K2), its slot sets alternating by row tile (HMX_A_DBL)
    self.assertEqual(kernel.count("__hmx_pack2x2_blk(_a, _a+1024, "), 1)
    self.assertIn("_a = __hmx_ca((Lidx1)%2*2+(Ridx0));", kernel)

  def test_interchange_and_paired_b(self):
    # N has more tiles than M: the N-tile loop goes outermost, A stays in loop-indexed VTCM slots, and B tiles n, n+1 are
    # packed together from full 128-byte row lines on even n
    kernel = self.src(128, 576, 256).split("__attribute__((noinline)) void", 1)[1]
    self.assertLess(kernel.index("for (int Lidx2"), kernel.index("for (int Lidx1"))
    self.assertIn("_a = __hmx_ca((Lidx1)*18+(Ridx0)); if ((Lidx2)==0)", kernel)
    self.assertIn("_b = __hmx_cb((Lidx2)%2*18+(Ridx0)); if ((Lidx1)==0 && (Lidx2)%2==0)", kernel)
    # uniform row strides: one batched pack of the whole pair (16 row pairs of each tile), not 16 calls -- for B's N tiles and
    # A's K tiles
    self.assertEqual(kernel.count("__hmx_pack2x2_blk("), 2)
    # B pairs stream from DDR: the next pair's 128-byte panel is L2-prefetched while this one packs
    self.assertIn("(Lidx2)+2<8 ? ((Lidx2)==0 ? 1 : 2) : 0", kernel)

  def test_output_pairing(self):
    # adjacent N tiles n, n+1 (paired B) are computed together on even n: two spanning load pairs, both accumulators stored
    # (n+1 at the second store slot), full 64-column output rows written from the pair; odd n does no work
    kernel = self.src(128, 576, 384).split("__attribute__((noinline)) void", 1)[1]
    self.assertIn("__hmx_mac_span(__hmx_ca((Lidx1)*18), __hmx_cb((Lidx2)%2*18), 18);", kernel)
    self.assertIn("__hmx_mac_span(__hmx_ca((Lidx1)*18), __hmx_cb((Lidx2)%2*18+18), 18);", kernel)  # tile n+1
    self.assertIn("__hmx_store_d(1)" if ops_dsp.HMX_DEFER else "__hmx_store2()", kernel)
    self.assertIn("__hmx_pend(2," if ops_dsp.HMX_DEFER else "__hmx_outp(", kernel)

  def test_output_pairing_inner(self):
    # every B tile cached and indexed by the inner tile loop (attention's S^T = K Q^T, one K tile, M = N): even inner tiles
    # compute n and n+1 (B's next slot) and write full 128-byte rows; the first outer pass, which packs B tile n+1 only in
    # iteration n+1, stores tile by tile
    kernel = self.src(960, 32, 960).split("__attribute__((noinline)) void", 1)[1]
    self.assertIn("__hmx_mac_span(__hmx_ca((Lidx1)%2*1), __hmx_cb((Lidx2)*1+1), 1);", kernel)  # (A: two slots by row tile)
    self.assertIn("__hmx_store_d(1)" if ops_dsp.HMX_DEFER else "__hmx_store2()", kernel)
    self.assertIn("__hmx_pend(2," if ops_dsp.HMX_DEFER else "__hmx_outp(", kernel)
    self.assertIn("if ((Lidx1)>0) { if ((Lidx2)%2==0 && (Lidx2)+1<30)", kernel)

  def test_raw_tile_buffers(self):
    # a fp16 buffer in layout hmx_tile holds raw HMX tiles (nn/onnx.py's attention S^T and P): tinygrad's row-major (rows,
    # LD) view is only how it indexes them. The product goes out tile by tile at its raw place, (column tile x row tiles + row
    # tile) x 1024, and a raw B operand is read in place, its K panel being consecutive tiles
    hm = tc.hexagon_hmx + tc.hexagon_v65
    st = Tensor.empty(64, 32, dtype=dtypes.half).matmul(Tensor.empty(32, 96, dtype=dtypes.half), dtype=dtypes.half)
    sb = Tensor.empty(64, 96, dtype=dtypes.half, layout=ops_dsp.HMX_TILE).assign(st)
    src = dsp_source(sb, hm)
    self.assertIn("/* hmx-tile: 0 */", src)   # listed for the graph emitter (2 KB-aligned VTCM placement, pull_raw_tile_readers)
    kernel = src.split("__attribute__((noinline)) void", 1)[1]
    # (row tile Lidx1, column tile Lidx2 of 2 x 3: the place linear in the loops, the VTCM test once per call)
    self.assertIn("const int __hmx_rv = __hmx_vt(data0_6144, 12288u);", kernel)
    self.assertIn("__hmx_store_rawv((__fp16*)data0_6144 + 0+(Lidx1)*1024+(Lidx2)*2048, __hmx_rv);", kernel)
    self.assertEqual(kernel.count("__hmx_begin();"), 1)  # once per call, not per output tile
    self.assertNotIn("__hmx_out2(", kernel)
    eb = Tensor.empty(64 * 96, dtype=dtypes.half, layout=ops_dsp.HMX_TILE)
    pv = Tensor.empty(32, 64, dtype=dtypes.half).matmul(eb.reshape(64, 96), dtype=dtypes.half)
    kernel = dsp_source(pv, hm).split("__attribute__((noinline)) void", 1)[1]
    self.assertIn("__hmx_rawb = (__fp16*)data2_6144;", kernel)
    self.assertRegex(kernel, r"__hmx_mac_span_raw\(__hmx_ca\(0\), __hmx_rawb\+\(Lidx\d\)\*2048, 2\);")
    self.assertNotIn("__hmx_pack2(_b", kernel)
    # A (one row of tiles, packed on the first output tile) L2-prefetched there; the output tile converted after the next one's
    # load pair (HMX_DEFER)
    self.assertRegex(kernel, r"if \(\(Ridx0\)==0\) __hmx_prefetch_rows\(")
    # two N tiles: computed as a pair from adjacent K panels and converted to full rows together (HMX_OUTPAIR_RAW)
    eb = Tensor.empty(64 * 128, dtype=dtypes.half, layout=ops_dsp.HMX_TILE)
    pv = Tensor.empty(64, 64, dtype=dtypes.half).matmul(eb.reshape(64, 128), dtype=dtypes.half)
    kernel = dsp_source(pv, hm).split("__attribute__((noinline)) void", 1)[1]
    self.assertRegex(kernel, r"__hmx_rawb\+\(Lidx\d\)\*2048\+2048, 2\);")
    self.assertIn("__hmx_pend(2, _p, _q);", kernel)
    self.assertIn("__hmx_pend(1, _p, 0);" if ops_dsp.HMX_DEFER else "__hmx_store();", kernel)

  def test_resident_listing(self):
    # a buffer made with Tensor.empty(..., resident=p) is listed for the graph emitter in every kernel that touches it
    a = Tensor.empty(64, 32, resident=2).assign(Tensor.empty(64, 32) + 1)
    self.assertIn("/* vtcm-resident: 0=2 */", dsp_source(a))
    self.assertIn("/* vtcm-resident: 1=2 */", dsp_source(a * 2))
    self.assertNotIn("vtcm-resident", dsp_source(Tensor.empty(64, 32) * 2))

  def test_raw_lin(self):
    # a raw output tile's place from its first row's index: 32 LD a + 32 b -> (b row tiles + a) 1024, per loop
    from tinygrad.uop.ops import UOp
    a, b = UOp.range(4, 0), UOp.range(3, 1)
    i0 = a * (32 * 96) + b * 32
    base, coef = ops_dsp._hmx_raw_lin(i0, (96, 4), [a, b])
    self.assertEqual((base, dict(coef)), (0, {a: 1024, b: 4 * 1024}))
    self.assertIsNone(ops_dsp._hmx_raw_lin(a * (32 * 96) + b * 48, (96, 4), [a, b]))   # b's step not a whole column tile
    self.assertIsNone(ops_dsp._hmx_raw_lin(a * (32 * 96) + b * 64, (96, 4), [a, b]))   # columns carry into the next row tile

  def test_deferred_output(self):
    # HMX_DEFER: a paired output tile goes to the free VTCM slot pair and is converted to rows after the next one's load pair
    self.assertTrue(ops_dsp.HMX_DEFER)
    kernel = self.src(960, 32, 960).split("__attribute__((noinline)) void", 1)[1]
    self.assertIn("__hmx_store_d(1);", kernel)
    self.assertIn("__hmx_pend(2, _p, _q);", kernel)
    self.assertTrue(kernel.rstrip().endswith("__hmx_flush();\n}") or "__hmx_flush();\n}" in kernel)

  def test_large_vtcm_pool(self):
    # HMX_VTCM_KB > 256: A and B share one pool of loop-indexed slots, B after A's from a 32-slot boundary, K panels at a
    # window-safe stride (18 K tiles -> 32 slots), so B (inner-indexed after the interchange) no longer goes through the
    # tag cache
    old = ops_dsp.HMX_VTCM_KB, ops_dsp._HMX_CA, ops_dsp._HMX_CB
    ops_dsp.HMX_VTCM_KB, ops_dsp._HMX_CA, ops_dsp._HMX_CB = 4096, 1792, 128
    try: kernel = self.src(384, 576, 64).split("__attribute__((noinline)) void", 1)[1]
    finally: ops_dsp.HMX_VTCM_KB, ops_dsp._HMX_CA, ops_dsp._HMX_CB = old
    # after A's two slot sets (18 slots each at a window-safe stride of 32), 32 per panel
    self.assertIn("_a = __hmx_ca((Lidx1)%2*32+(Ridx0))", kernel)
    self.assertIn("_b = __hmx_ca(64+(Lidx2)*32+(Ridx0))", kernel)
    self.assertNotIn("__hmx_lookup(", kernel)
    self.assertEqual(kernel.count("__hmx_mac_span("), 4)  # inner-paired output (test_output_pairing_inner)

  def test_epilogue_single_m_tile(self):
    # an epilogue (bias + residual) on an HMX output with a single M tile: the accumulator array follows the output's memory
    # order (expanded axes sorted by store stride, not toposort -- that came out column-major, every element a lane gather),
    # its vectors are one vdealh per register, rows are read back as 32-lane loads and the bias as a scalar reload + splat
    a, b = Tensor.empty(32, 224, dtype=dtypes.half), Tensor.empty(224, 512, dtype=dtypes.half)
    bias, res = Tensor.empty(32, 1, dtype=dtypes.half), Tensor.empty(32, 512, dtype=dtypes.half)
    src = dsp_source(a.matmul(b, dtype=dtypes.half) + bias + res, tc.hexagon_hmx + tc.hexagon_v65)
    kernel = src[src.index("__attribute__((noinline)) void"):]
    self.assertEqual(kernel.count("__hmx_deal2("), 8)
    self.assertNotIn("_p[1]", kernel)  # no per-lane accumulator gather
    self.assertIn("(*((__fp1632*)((__fp16*)(buf0+", kernel)
    self.assertNotIn("__builtin_shufflevector(val", kernel)
    self.assertRegex(kernel, r"\(\(__fp1632\)\(\(\(__fp16\*\)\(data\d+_32\+?[^)]*\)\)\[\d+\]\)\)")

  def test_plain_tile_op(self):
    src = self.src(64, 96, 64, acc=False)  # a shape not rendered above (to_program caches by AST)
    self.assertIn("__WMMA_32_32_32_half_half(", src)
    self.assertIn("*(__fp161024*)(v + 1024) = a;", src)
    self.assertNotIn("__builtin_memcpy(v", src)

  def test_single_k_tile_matmul(self):
    # K = 32 (an attention score q . k^T with head_dim 32): no reduce loop, so the tile op is begun right before it and stored
    # right after -- an enclosing output-tile loop is not the reduction -- and the output rows go out with the row-pair store
    kernel = self.src(64, 32, 96).split("__attribute__((noinline)) void", 1)[1]
    self.assertNotIn("for (int Ridx", kernel)
    self.assertEqual(kernel.count("__hmx_begin();"), 1)
    st = "__hmx_store_d(0)" if ops_dsp.HMX_DEFER else "__hmx_store()"  # (deferred: rows converted at the next tile / the flush)
    self.assertLess(kernel.index("__hmx_begin();"), kernel.index(st))
    self.assertIn("__hmx_pr[0] = " if ops_dsp.HMX_DEFER else "__hmx_out2(", kernel)
    self.assertNotIn("*(__hmx_h128*)", kernel)  # no 128-lane store over 32-element rows

  def test_a_panel_prefetch_is_rows(self):
    # A's K panel is 32 rows of K columns: __hmx_prefetch_rows; the 32*kt-row panel prefetch is B's shape only (on A it read
    # far past the operand and faulted the PD on the phone)
    kernel = self.src(64, 2048, 64).split("__attribute__((noinline)) void", 1)[1]
    for call in kernel.split("__hmx_prefetch_panel(")[1:]:
      self.assertNotIn("data1", call.split(")")[0])  # data1 = A

  def test_float_matmul_is_not_hmx(self):
    self.assertNotIn("mxmem", self.src(64, 64, 64, dtypes.float32))

class TestDSPHmxI8(unittest.TestCase):
  # the V69 HMX int8 TensorCore (uint8 activations x int8 weights -> int32): ":cm" activation tiles (64 rows x 32 bytes), weight
  # tiles 32 x 32 with four K rows per 32-bit column group, the exact int32 accumulator read back as four byte planes
  def src(self, M, K, N):
    t = Tensor.empty(M, K, dtype=dtypes.uint8).matmul(Tensor.empty(K, N, dtype=dtypes.int8), dtype=dtypes.int32)
    return dsp_source(t, tc.hexagon_hmx_i8 + tc.hexagon_hmx + tc.hexagon_v65)

  def test_i8_matmul_is_hmx_cm(self):
    src = self.src(128, 256, 256)
    kernel = src[src.index("__attribute__((noinline)) void"):]
    self.assertIn("activation.ub = mxmem(%0,%1):cm", src)
    self.assertIn(":deep", src)
    self.assertIn("#ifdef HMX_REF", src)
    self.assertEqual(kernel.count("__hmx_i8_begin();"), 1)
    self.assertNotIn("__WMMA_", kernel)
    # A: packed once per M tile into loop-indexed VTCM slots, four K blocks at a time (row-major A: consecutive K blocks are
    # the four 32-byte quarters of the same 128-byte row lines)
    self.assertEqual(kernel.count("__hmx_i8_pack_a4x4("), 16)
    self.assertIn("__hmx_ca(0+(Lidx1)*8+(Ridx0))", kernel)

  def test_i8_quad_b_deep_and_planes(self):
    # four adjacent N tiles share each 128-byte weight row line: packed together on n%4==0, one :deep weight load pair per K
    # block on even n drives both accumulators; n+1's byte planes go to spare slots and are summed into its output on odd n.
    # One slot pool: A at 0 (2 M tiles x 8 K), the planes at 16 (4 per M tile), B's pair slots at 24
    kernel = self.src(128, 256, 256).split("__attribute__((noinline)) void", 1)[1]
    self.assertEqual(kernel.count("__hmx_i8_pack_b4x4("), 8)
    self.assertIn("if ((Lidx2)%2==0) __hmx_i8_mac2(_a, __hmx_ca(24+((Lidx2)%4/2)*8+(Ridx0)));", kernel)
    self.assertIn("__hmx_i8_store2((unsigned char*)__hmx_ca(16+4*(Lidx1)))", kernel)
    self.assertEqual(kernel.count("__hmx_i8_addq("), 16)
    self.assertIn("((Lidx2))+4<8 ? (((Lidx2))==0 ? 1 : 2) : 0", kernel)

  def rq_src(self, M, K, N, zy=131.0, lo=0.0, bias=True):
    acc = Tensor.empty(M, K, dtype=dtypes.uint8).matmul(Tensor.empty(K, N, dtype=dtypes.int8), dtype=dtypes.int32)
    if bias: acc = acc + Tensor.empty(N, dtype=dtypes.int32)
    y = ((acc.cast(dtypes.float32) * Tensor.empty(N, dtype=dtypes.float32)).round() + zy).clip(lo, 255).cast(dtypes.uint8)
    return dsp_source(y, tc.hexagon_hmx_i8 + tc.hexagon_hmx + tc.hexagon_v65)

  def test_i8_requant_fused(self):
    # ORT's QLinearConv output, clip(round((acc + b).float() * m) + zy, lo, 255).cast(uint8), on the HMX accumulator: every
    # output row of 32 lanes is recognized (round()'s where/trunc expansion included) and the four rows of one accumulator
    # load go through one HVX __hmx_rq4f (fixed point; flagged lanes near a .5 redo their group exactly), the 16 groups of an
    # output tile as one C loop with one flag check after it -- nothing of tinygrad's lane-by-lane float epilogue is left
    src = self.rq_src(64, 128, 96)
    kernel = src[src.index("__attribute__((noinline)) void"):]
    self.assertEqual(kernel.count("__hmx_rq4f("), 1)
    self.assertIn("for (int _g = 0; _g < 16; _g++)", kernel)
    self.assertIn("__hmx_rq4x(", kernel)
    self.assertNotIn("__hmx_rq1(", kernel)
    self.assertNotIn("__builtin_truncf", kernel)
    self.assertIn(", 131, 0, &_rqg[_g]);", kernel)
    # integer HVX only: V69 HVX has no IEEE fp32 (sf encodings compute qf32 on the phone)
    self.assertNotIn("_sf_", src)

  def test_i8_requant_relu_no_bias(self):
    kernel = self.rq_src(64, 64, 64, zy=17.0, lo=17.0, bias=False).split("__attribute__((noinline)) void", 1)[1]
    self.assertIn("for (int _g = 0; _g < 16; _g++)", kernel)
    self.assertIn("(__hmx_i32x32)(0), ", kernel)
    self.assertIn(", 17, 17, &_rqg[_g]);", kernel)

  def test_i8_int32_out_has_no_requant(self):
    src = self.src(64, 64, 128)
    self.assertNotIn("__hmx_rq4f(", src.split("__attribute__((noinline)) void", 1)[1])

  def test_i8_conv3x3_grid_two_reduce_loops(self):
    # a 3x3 conv on the flat padded-image grid (row stride Wp): A(p, dy, dx, c) = x[p + dy*Wp + dx, c] as two dilated windows,
    # so the pixel axis is one axis; tinygrad splits K into dy (3) and dx*C + c. The accumulator spans both reduce loops (begun
    # before dy, stored after it) and cached tiles are keyed by the whole K index -- keyed by the inner loop alone, dy = 1, 2
    # reused dy = 0's tiles
    from tinygrad.helpers import Context
    C, N, Wp, P = 64, 64, 18, 320
    x, w = Tensor.empty(P + 2 * Wp + 2, C, dtype=dtypes.uint8), Tensor.empty(3, 3, C, N, dtype=dtypes.int8)
    v = x.permute(1, 0)._pool((3,), 1, Wp).permute(0, 2, 1)._pool((3,), 1, 1).shrink(((0, C), (0, 3), (0, P), (0, 3))).permute(2, 1, 3, 0)
    acc = (v.reshape(P, 1, 3, 3, C).cast(dtypes.int32) * w.permute(3, 0, 1, 2).reshape(1, N, 3, 3, C).cast(dtypes.int32)).sum((2, 3, 4))
    with Context(TC_OPT=1): src = dsp_source(acc, tc.hexagon_hmx_i8 + tc.hexagon_hmx + tc.hexagon_v65)
    kernel = src[src.index("__attribute__((noinline)) void"):]
    self.assertIn("__hmx_i8_mac(", kernel)
    self.assertEqual(kernel.count("__hmx_i8_begin();"), 1)
    self.assertLess(kernel.index("__hmx_i8_begin();"), kernel.index("for (int Ridx"))  # before the outer (dy) loop
    self.assertRegex(kernel, r"__hmx_ca\(\d+\+\(Lidx\d\)\*18\+\(\(Ridx\d\)\*6\+Ridx\d\)\)")  # slot: tile * 18 + dy * 6 + k

  def test_i8_conv3x3_quad_a_pack(self):
    # NHWC activations with C = 128: K blocks 4j .. 4j+3 are the four channel blocks of the same 128-byte pixel lines, so the
    # cached activation tiles are filled four at a time (each line loaded once, a 4x4 transpose of 32-byte blocks)
    from tinygrad.helpers import Context
    C, N, Wp, P = 128, 128, 18, 192
    x, w = Tensor.empty(P + 2 * Wp + 2, C, dtype=dtypes.uint8), Tensor.empty(3, 3, C, N, dtype=dtypes.int8)
    v = x.permute(1, 0)._pool((3,), 1, 1).permute(0, 2, 1)._pool((3,), 1, Wp).shrink(((0, C), (0, 3), (0, P), (0, 3))).permute(2, 3, 1, 0)
    acc = (v.reshape(P, 1, 3, 3, C).cast(dtypes.int32) * w.permute(3, 0, 1, 2).reshape(1, N, 3, 3, C).cast(dtypes.int32)).sum((2, 3, 4))
    with Context(TC_OPT=1): src = dsp_source(acc, tc.hexagon_hmx_i8 + tc.hexagon_hmx + tc.hexagon_v65)
    kernel = src[src.index("__attribute__((noinline)) void"):]
    self.assertEqual(kernel.count("__hmx_i8_pack_a4x4("), 16)
    self.assertNotIn("__hmx_i8_pack_a4(", kernel)
    self.assertRegex(kernel, r"%4==0\) \{ __hmx_i8_pack_a4x4")

  def test_i8_needs_signed_weights(self):
    # uint8 x uint8 has no HMX :cm form here: not the int8 TensorCore
    t = Tensor.empty(64, 64, dtype=dtypes.uint8).matmul(Tensor.empty(64, 64, dtype=dtypes.uint8), dtype=dtypes.int32)
    self.assertNotIn("__hmx_i8_", dsp_source(t, tc.hexagon_hmx_i8 + tc.hexagon_hmx + tc.hexagon_v65))

class TestDSPQLinearAdd(unittest.TestCase):
  # ORT's QLinearAdd as a custom kernel (tinygrad float ops would reassociate the adds): one helper call per 2 KB chunk with the
  # fixed-point constants rendered as immediates, the fp32 scales as exact hex floats
  def test_qadd_custom_kernel(self):
    import struct
    a, b = Tensor.empty(56 * 56 * 64, dtype=dtypes.uint8), Tensor.empty(56 * 56 * 64, dtype=dtypes.uint8)
    src = dsp_source(ops_dsp.hmx_qlinear_add(a, b, 0.6052, 0.8630, -120.4))
    kernel = src[src.index("void qadd_200704"):]
    self.assertIn("for (int Lidx0 = 0; Lidx0 < 98; Lidx0++)", kernel)
    self.assertIn("__hmx_qadd_chunk((data0_200704+alu0), (data1_200704+alu0), (data2_200704+alu0), 1568-16*Lidx0 < 16 ? ", kernel)
    self.assertIn(struct.unpack("f", struct.pack("f", 0.6052))[0].hex() + "f", kernel)  # the fp32 scale, exactly
    self.assertIn("static void __hmx_qadd_chunk(", src)

  def test_qadd_consts(self):
    # a * ra exactly as (a * ah << (12 - sa)) + (a * al >> sa) in 2^-F units (ra's 24-bit mantissa in 12-bit halves), the constant
    # at 2^-F, and F as large as fits the sum in 31 bits (<= 21)
    import math
    ra, rb, fixed = 0.6052000117301941, 0.8629999756813049, -120.4000015258789
    ah, al, bh, bl, sa, sb, fq, F, win = ops_dsp._hmx_qadd_consts(ra, rb, fixed)
    for m, h, l, sh, r in ((ah << 12 | al, ah, al, sa, ra), (bh << 12 | bl, bh, bl, sb, rb)):
      self.assertEqual(m, round(math.ldexp(math.frexp(r)[0], 24)))
      self.assertTrue(0 <= sh <= 12)
      for x in (1, 77, 255): self.assertEqual((x * h << (12 - sh)) + (x * l >> sh), math.floor(x * m / 2 ** sh))
    self.assertEqual(fq, round(fixed * 2 ** F))
    self.assertEqual(F, min(21, math.floor(math.log2(2 ** 30 / (255 * (ra + rb) + abs(fixed) + 1)))))
    self.assertGreater(win, 3)

if __name__ == '__main__':
  unittest.main()
