import itertools
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError, tc
from tinygrad.helpers import getenv, DEBUG, prod, NOLOCALS, TC_OPT, TC_SELECT, USE_TC, IMAGE
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops, GroupOp, resolve, AxisType
from tinygrad.dtype import dtypes
from tinygrad.codegen.late.coalesce import image_valid_dims
from tinygrad.codegen.opt.postrange import Scheduler

HVX_UPCAST_CONTIG = getenv("HVX_UPCAST_CONTIG", 1)
HVX_UPCAST_ELEMWISE = getenv("HVX_UPCAST_ELEMWISE", 0)
HVX_SMALL_REDUCE = getenv("HVX_SMALL_REDUCE", 1)
HVX_TRANSPOSE = getenv("HVX_TRANSPOSE", 1)
HVX_TRANSPOSE_B = getenv("HVX_TRANSPOSE_B", 32)
HVX_TRANSPOSE_NET = getenv("HVX_TRANSPOSE_NET", 1)
# HVX_UPCAST_ODD: an axis no power-of-two vector width divides (attention's 900 queries / keys) may take its largest divisor
# between 32 and the vector lane budget (900 -> 100: three HVX vectors and a 4-lane tail) instead of falling back to 4 lanes
HVX_UPCAST_ODD = getenv("HVX_UPCAST_ODD", 0)
# HVX_EW_DROP_MASKED: no small masked upcasts in an elementwise kernel that has a whole-vector unit-stride axis (see below)
HVX_EW_DROP_MASKED = getenv("HVX_EW_DROP_MASKED", 0)
# HVX_GATHER_MATH: the minimum transcendental op count for the gathering row upcast below (0: off)
HVX_GATHER_MATH = getenv("HVX_GATHER_MATH", 3)

def _unit_stride_bufs(k:Scheduler, axis:int) -> int:
  # how many buffers' indices have this axis's range as a bare term (stride 1): upcasting it gives them contiguous vector accesses
  rng = k.rngs[axis]
  return sum(any(c is rng for c in b.src[1].get_idx().split_uop(Ops.ADD)) for b in k.bufs)

def _unit_stride(k:Scheduler, axis:int) -> bool: return _unit_stride_bufs(k, axis) > 0

def _every_unit_stride(k:Scheduler, axis:int) -> bool:
  # every buffer indexed along this axis has its range as a bare term (stride 1), and at least one is: no gathers
  rng, hit = k.rngs[axis], False
  for b in k.bufs:
    idx = b.src[1].get_idx()
    if rng not in idx.backward_slice: continue
    if not any(c is rng for c in idx.split_uop(Ops.ADD)): return False
    hit = True
  return hit

def _contiguous_with_upcast(k:Scheduler, axis:int) -> bool:
  # every buffer indexed along this axis reads it at unit stride, or at a stride equal to the extent of an upcast axis it reads
  # at unit stride (the axis then continues that upcast's lanes contiguously: a softmax over groups of 4 with the 4 upcast takes
  # 32 groups as 128 contiguous lanes), and at least one buffer does
  rng, hit = k.rngs[axis], False
  ups = {k.rngs[a]: int(k.full_shape[a]) for a in k.axes_of(AxisType.UPCAST)}
  for b in k.bufs:
    idx = b.src[1].get_idx()
    if rng not in idx.backward_slice: continue
    terms = list(idx.split_uop(Ops.ADD))
    if not any(c is rng for c in terms):
      st = next((int(c.src[1].arg) for c in terms if c.op is Ops.MUL and c.src[0] is rng and c.src[1].op is Ops.CONST), None)
      if st is None or not any(u in ups and ups[u] == st for u in terms): return False
    hit = True
  return hit

def _stride_in_every(k:Scheduler, axis:int, st:int, inner) -> bool:
  # every buffer that reads `inner` (a range at unit stride) reads `axis` at stride st, and every other buffer reading `axis`
  # reads it at unit stride: the axis continues `inner`'s elements contiguously (groups of st one after another)
  rng, hit = k.rngs[axis], False
  for b in k.bufs:
    idx = b.src[1].get_idx()
    if rng not in idx.backward_slice: continue
    terms = list(idx.split_uop(Ops.ADD))
    want = st if inner in idx.backward_slice else 1
    if want == 1 and any(c is rng for c in terms): continue
    # (a buffer without `inner` may also read one fixed element of each group: a lane broadcast, rendered as a lane gather)
    if not any(c.op is Ops.MUL and c.src[0] is rng and c.src[1].op is Ops.CONST and c.src[1].arg in (want, st) for c in terms): return False
    hit = hit or want == st
  return hit

def _odd_upcasts(k, axis:int, cap:int) -> list[int]:
  # only on an axis every buffer reads at unit stride: an odd width on a strided axis is that many scalar gathers per step
  n = int(k.full_shape[axis])
  if not HVX_UPCAST_ODD or any(n % w == 0 for w in (32, 64, 128) if w <= cap) or not _every_unit_stride(k, axis): return []
  return [d for d in range(min(cap, n), 32, -1) if n % d == 0][:1]

def _reads_stage(k:Scheduler, axis:int) -> bool:
  # the axis indexes a register table (Tensor.stage)
  return any(b.src[0].op is Ops.STAGE and b.src[0].arg.addrspace is AddrSpace.REG and k.rngs[axis] in b.src[1].backward_slice_with_self
             for b in k.bufs)

def hand_coded_optimizations(k:Scheduler) -> Scheduler:
  # first try the tensor cores
  """ Attempts to apply a tensor core optimization to the kernel. If one exists and applies properly, return true, otherwise return false.
  Tensor cores are optimized instructions that matrix multiply-accumulate across a wave of threads: D(M, N) = A(M, K) * B(K, N) + C(M, N).

  Keyword arguments:
  use_tensor_cores -- controls how tensor cores are applied (default 1)
    0: will disable any tensor core matching
    1: enable tensor cores
    2: apply tensor core shape but don't use UOp.WMMA
  extra_opts -- additional Opt's to apply after the tensor core instead of the hand-coded additional Opt's (default None)
  tc_select -- specifies which tensor core(s) to use for optimization (default -1)
    -1: iterates through all available tensor cores in order and uses the first one that matches the requirements (dims and dtypes)
    [0-N]: uses only the n'th tensor core available; useful for search
  tc_opt -- controls which kinds of kernels may be eligible for tensor cores application (default 2 during BEAM, 0 otherwise)
    0: applies to only kernels with a single reduce axis and direct Ops.LOAD into Ops.MUL
    1: allows kernels with multiple reduce axes and also multiplication of Ops.CAST'd buffers
    2: allows kernels with M, N, K axes that are not multiples of the tensor core dimensions by applying padding those axes as needed
  """
  # under MOCKDSP (v65, no fp16 vector hardware), half-precision vector arithmetic is miscompiled by clang's v65 backend:
  # keep half kernels scalar (no upcast, no tensor core) so the mock only ever sees scalar fp16 ops, which the
  # fp16 helpers cover. The device path (real v69 codegen) is unchanged, and so is a v68+ capture under MOCKDSP (HVX_ARCH v68+:
  # its kernels are only traced for the device, never run by the mock), which needs the HMX tensor core for fp16 matmuls
  if k.ren is not None and k.ren.target.device == "DSP" and getenv("MOCKDSP") and int(str(getenv("HVX_ARCH", "v65")).lstrip("v")) < 68 and \
     any(b.dtype == dtypes.half for b in k.bufs):
    return k
  # NOTE: unless TC_OPT is > 0, we only trigger tensor cores if there's only one reduce axis
  if USE_TC > 0 and (len(k.axes_of(AxisType.GROUP_REDUCE, AxisType.REDUCE)) == 1 or (TC_OPT.value >= 1)):
    for axis in range(3):
      tk = k.copy()
      # check TC first and apply hand-coded opts if successful
      try: rngs = tk.apply_opt(Opt(OptOps.TC, axis, (TC_SELECT.value, TC_OPT.value, USE_TC.value)))
      except KernelOptError: continue
      for tc_dim in [1,0]: # attempt to upcast M and N
        if rngs[tc_dim] is None: continue # M=1 TC (a GEMV) has no M range
        # Hexagon's vrmpy TC is one vector instruction per thread: an extra M/N upcast lands *inside* its 32 accumulator
        # lanes (later upcasts are the faster axes of the register accumulator), so every WMMA's C becomes a strided gather.
        # One WMMA per 32-lane accumulator slice keeps it a single HVX register.
        if tk.ren is not None and tk.ren.target.device == "DSP":
          # DSP_TC_MUPCAST pixels per weight load (after the TC's own lanes, so no strided accumulator): each 128-byte weight vector
          # feeds that many vrmpys before it leaves the register file. 0 or 1 = off; with DSP_TC_PUPCAST=2, N4xP2 143 ms vs N8xP2 144 ms (driving hmix); N8 alone 154
          if tc_dim == 0 and getattr(tk, "tensor_core", None) is not None and tk.tensor_core.dims == (32, 1, 4) and \
              (mu:=getenv("DSP_TC_MUPCAST", 4)) > 1 and rngs[0] is not None and rngs[0].src[0].divides(mu) is not None:
            try: tk.apply_opt(Opt(OptOps.UPCAST, tk.rngs.index(rngs[0]), mu))
            except KernelOptError: pass
          # DSP_TC_PUPCAST pixels per weight vector loaded (the M axis, upcast after the TC's lanes like the N block above): the weight
          # vector is loaded once and feeds that many pixels' vrmpys. 1 = off; 2 measured best (4 stalls the compiler)
          if tc_dim == 1 and getattr(tk, "tensor_core", None) is not None and tk.tensor_core.dims == (32, 1, 4) and \
              (pu:=getenv("DSP_TC_PUPCAST", 2)) > 1 and rngs[1] is not None and rngs[1].src[0].divides(pu) is not None:
            try: tk.apply_opt(Opt(OptOps.UPCAST, tk.rngs.index(rngs[1]), pu))
            except KernelOptError: pass
          continue
        szs = [sz for sz in [5,4,3,2] if rngs[tc_dim].src[0].divides(sz) is not None]
        if szs:
          # set it to the replaced range
          rngs[tc_dim] = tk.apply_opt(Opt(OptOps.UPCAST, tk.rngs.index(rngs[tc_dim]), szs[0]))[0]
      # attempt to local N -- only for backends that support locals (e.g. Hexagon's vrmpy tensor core is a
      # single-instruction, single-thread op with no warp/lane cooperation, so it has no LOCAL axis to use)
      if tk.ren is not None and tk.ren.has_local and (szs := [sz for sz in [4,2] if rngs[0].src[0].divides(sz) is not None]):
        tk.apply_opt(Opt(OptOps.LOCAL, tk.rngs.index(rngs[0]), szs[0]))
      # the DSP's vrmpy TensorCore is one HVX thread's instruction: split its kernel over the hardware threads like any other. Not
      # an HMX one: the HMX unit is held by one thread (the graph skel's), and its fused int8 requant epilogue declares its flags
      # once per output run, which a split leaves undeclared in the other slices
      if tk.ren is not None and tk.ren.target.device == "DSP" and getattr(tk, "tensor_core", None) not in tc.hexagon_hmx + tc.hexagon_hmx_i8:
        return apply_threads(tk)
      return tk

  # make a copy so it does not mutate the input
  k = k.copy()
  is_dsp = k.ren is not None and k.ren.target.device == "DSP"
  # a register table (Tensor.stage) built inside a reduce: the output axes it doesn't depend on (up to STAGE_UPCAST_MAX lanes) are
  # upcast, so it is built once for all of them rather than once per iteration -- the generated MSDA's heads (MSDA_STAGE=2: its
  # cross-attention 4.0 -> 2.4 ms on the V69). STAGE_UPCAST_OUT=0: off
  stages = [u for u in k.ast.backward_slice if u.op is Ops.STAGE and u.arg.addrspace is AddrSpace.REG]
  if getenv("STAGE_UPCAST_OUT", 1) and stages:
    inner = [s for s in stages if any(r.arg[-1] is AxisType.REDUCE for r in s.src[0].ranges)]
    free = [k.rngs[a] for a in k.upcastable_dims if inner and all(k.rngs[a] not in s.src[0].ranges for s in inner)]
    if free and prod(r.vmax + 1 for r in free) <= getenv("STAGE_UPCAST_MAX", 256):
      try:
        for r in free: k.apply_opt(Opt(OptOps.UPCAST, k.rngs.index(r), 0))
      except KernelOptError: pass
  # a renderer can cap upcasts at one vector register: v65 HVX (128 bytes, no float vectors) sets upcast_max_bytes, so the
  # lane cap follows the reduction dtype (32 f32 lanes, 128 byte lanes). qfloat DSPs keep several-vector float accumulators
  max_bytes = getattr(k.ren, "upcast_max_bytes", None)
  dsp_vector_lanes = max_bytes // k.reduceop.dtype.itemsize if is_dsp and max_bytes and k.reduceop is not None else 128
  # ...and there float is scalar, so a float reduction wants register blocking (small upcasts on the axes whose loads are
  # reused, as on a CPU) rather than one contiguous vector-wide axis: it takes the non-DSP upcast rules below
  v65_float = is_dsp and max_bytes is not None and k.reduceop is not None and dtypes.is_float(k.reduceop.dtype)
  dsp_scalar_float = bool(getenv("DSP_SCALAR_BLOCK", 1)) and v65_float
  # blocking only pays with reuse in two directions (a conv: inputs shared across output channels, weights across pixels); a GEMV
  # has one, and blocking its output axis measured 10x slower on the phone than the contiguous vector-style upcast
  if dsp_scalar_float:
    reuse_axes = [a for a in k.upcastable_dims if k.full_shape[a] > 1 and any(k.rngs[a] not in b.src[1].get_idx().backward_slice for b in k.bufs)]
    dsp_scalar_float = len(reuse_axes) >= 2

  # on qfloat DSPs, a reduction over a small contiguous axis (softmax / max / sum over 2..8 floats: deformable attention's
  # sampling points) whose groups sit one after another: 32 groups as the vector lanes and the small axis unrolled, so its R
  # loads per step are the lanes of R contiguous vectors (memory_coalescing merges them; the shuffles that pick each group
  # element are register permutes). As the generic rules left it -- 128 groups as lanes, the R steps a loop -- every load was a
  # 128-lane stride-R gather: BEVFormer's encoder-layer softmax over 4 points, 5.7 M cycles for the max and sum vs 1 M by hand
  if is_dsp and HVX_SMALL_REDUCE and max_bytes is None and k.reduceop is not None and len(k.axes_of(AxisType.REDUCE)) == 1:
    r = k.axes_of(AxisType.REDUCE)[0]
    R = int(k.full_shape[r]) if isinstance(k.full_shape[r], int) else 0
    # (R = 32 with the transpose network: the 32 groups' rows are a 32 x 32 block, the sum is over its columns -- HVX_TRANSPOSE_NET)
    # (R a larger multiple of 32, up to HVX_ROW_REDUCE_MAX: the same 32 x 32 blocks, a loop over the R / 32 of them. The second
    # stage of a softmax's max and sum over 256 keys, 192 groups of 128: left to the generic rules, 64 groups as lanes, every
    # load a scalar 512 bytes from the last -- 434 us a call, 21 ms of PLaMo 3's 172 ms decode pass on the V68)
    wide = HVX_TRANSPOSE_NET and R > 32 and R % 32 == 0 and R <= getenv("HVX_ROW_REDUCE_MAX", 1024)
    if (2 <= R <= 8 or (R == 32 and HVX_TRANSPOSE_NET) or wide) and _every_unit_stride(k, r):
      for a in k.upcastable_dims[::-1]:
        if k.full_shape[a] % 32 == 0 and _stride_in_every(k, a, R, k.rngs[r]):
          k.apply_opt(Opt(OptOps.UPCAST, a, 32))
          k.apply_opt(Opt(OptOps.UNROLL, k.unrollable_dims.index(k.axes_of(AxisType.REDUCE)[0]), 32 if wide else 0))  # (the upcast moved it)
          return apply_threads(k)

  # ...and the elementwise kernels over such groups (the softmax's normalisation): the small axis whole and 128 / R groups, so
  # lanes are 128 contiguous floats (the generic rules took 128 groups as lanes with a 2-wide axis left a loop: stride-2 lanes)
  if is_dsp and HVX_SMALL_REDUCE and max_bytes is None and k.reduceop is None:
    for r in k.upcastable_dims[::-1]:
      R = int(k.full_shape[r]) if isinstance(k.full_shape[r], int) else 0
      if not (2 <= R <= 8 and 128 % R == 0 and _every_unit_stride(k, r)): continue
      a = next((a for a in k.upcastable_dims[::-1] if a != r and k.full_shape[a] % (128 // R) == 0 and _stride_in_every(k, a, R, k.rngs[r])), None)
      if a is None: continue
      rr = k.rngs[r]
      k.apply_opt(Opt(OptOps.UPCAST, a, 128 // R))
      k.apply_opt(Opt(OptOps.UPCAST, k.rngs.index(rr), 0))  # (the upcast above may have moved it)
      return apply_threads(k)

  # a transposing copy (an axis contiguous in one buffer is strided in another, and another axis the other way round): both axes
  # upcast by 32, so loads and stores are whole rows and the transpose happens in registers (lane gathers). Upcast on the output's
  # contiguous axis alone, every load was a strided scalar (attention's per-head 900 x 32 -> 32 x 960 copies: 45 cycles a value)
  if is_dsp and HVX_TRANSPOSE and max_bytes is None and k.reduceop is None and not k.axes_of(AxisType.UPCAST):
    def unit_in(a): return {i for i, b in enumerate(k.bufs) if any(c is k.rngs[a] for c in b.src[1].get_idx().split_uop(Ops.ADD))}
    def strided_in(a): return {i for i, b in enumerate(k.bufs) if k.rngs[a] in b.src[1].get_idx().backward_slice} - unit_in(a)
    dims = [a for a in k.upcastable_dims if isinstance(k.full_shape[a], int) and k.full_shape[a] % 32 == 0]
    pair = next(((a, b) for a in dims for b in dims if a != b and k.full_shape[b] % HVX_TRANSPOSE_B == 0 and
                 (unit_in(a) & strided_in(b)) and (unit_in(b) & strided_in(a))), None)
    if pair is not None:
      rb = k.rngs[pair[1]]
      k.apply_opt(Opt(OptOps.UPCAST, pair[0], 32))
      k.apply_opt(Opt(OptOps.UPCAST, k.rngs.index(rb), HVX_TRANSPOSE_B))
      return apply_threads(k)

  # HVX_GATHER_MATH: a float elementwise kernel heavy in transcendentals with no axis contiguous in every buffer (the decoder's
  # reference-point update: sigmoid / clip / inverse sigmoid over 3 columns of a 900 x 10 regression, ~100 dependent scalar ops
  # per value) is worth vectorizing even through gathers: its rows as the lanes (a divisor of the row count from 16 to 32 lanes,
  # padded to one HVX register), each column a 32-lane gather. Left scalar, it was latency-bound on the op chains. Rendering:
  # ops_dsp.hvx_group_stores (the scattered stores' lanes as one vector, compares included), _strided_gather (the loads). BEVFormer
  # decoder on the V69: 27.7 -> 26.6 ms (its five reference-point kernels 1.15 -> 0.27 ms; the LOG2 helper and inline half -> float
  # casts in that number too). Taking the 3 columns as lanes as well (90 lanes, contiguous stores) was slower: LLVM widens 90 to 128
  # lanes, and the last layer's 10-column output computed every column's math (14 K -> 51 K cycles per chunk in hexagon-sim)
  if is_dsp and HVX_GATHER_MATH and max_bytes is None and k.reduceop is None and not k.axes_of(AxisType.UPCAST) and \
      all(b.src[0].dtype.itemsize == 4 for b in k.bufs) and \
      sum(u.op in (Ops.EXP2, Ops.LOG2, Ops.RECIPROCAL, Ops.FDIV, Ops.SQRT) for u in k.ast.toposort()) >= HVX_GATHER_MATH and \
      not any(_every_unit_stride(k, a) and resolve(k.full_shape[a] >= 16) for a in k.upcastable_dims):
    for a in sorted(k.upcastable_dims, key=lambda a: -k.full_shape[a] if isinstance(k.full_shape[a], int) else 0):
      if not isinstance(n:=k.full_shape[a], int) or not (lanes:=[d for d in range(32, 15, -1) if n % d == 0]): continue
      k.apply_opt(Opt(OptOps.UPCAST, a, lanes[0]))
      # (each lane's gathered loads and scattered stores are scalar: weighed as ~8 lanes' work, a 1800-value update spreads over
      # the pool instead of running on one thread, 72 us)
      return apply_threads(k, weight=8)

  # upcast float4 images, this must be early so we don't accidentally add locals before the upcast
  if IMAGE:
    for buf_index,buf in enumerate(k.bufs):
      if image_valid_dims(buf.src[0].dtype, buf.src[0].max_numel(), k.ren.target.arch):
        idx = k.bufs[buf_index].src[1]
        # IMAGE upcasts require one validity shared by all four unit-stride lanes so memory_coalescing can combine them into one vector read.
        unit_stride_axes_mul_4 = [k.rngs.index(c) for c in idx.get_idx().split_uop(Ops.ADD) if
          c.op is Ops.RANGE and (c.vmax+1)%4 == 0 and c not in idx.get_valid().backward_slice]
        if len(unit_stride_axes_mul_4):
          if (axis:=unit_stride_axes_mul_4[0]) in k.upcastable_dims:
            k.apply_opt(Opt(OptOps.UPCAST, axis, 4))
          elif axis in k.unrollable_dims:
            k.apply_opt(Opt(OptOps.UNROLL, k.unrollable_dims.index(axis), 4))

  # should use matvec - TODO: adjust/tune based on the wide vs tall/large vs small mat
  MV_BLOCKSIZE, MV_THREADS_PER_ROW, MV_ROWS_PER_THREAD = getenv("MV_BLOCKSIZE", 4), getenv("MV_THREADS_PER_ROW", 8), getenv("MV_ROWS_PER_THREAD", 4)
  if k.ren.has_local and getenv("MV",1) != 0 and (MV_BLOCKSIZE > 1 or MV_THREADS_PER_ROW > 1 or MV_ROWS_PER_THREAD > 1) and  \
    k.reduceop is not None and k.reduceop.arg[0] is Ops.ADD and len(k.full_shape) >= 2 and k.ren.has_shared and \
    (mulop:=k.reduceop.src[0]).op is Ops.MUL and mulop.src[0].op is Ops.INDEX and mulop.src[1].op is Ops.INDEX:
    idx0, idx1 = mulop.src[0].src[1].get_idx(), mulop.src[1].src[1].get_idx()
    if k.ranges_of(AxisType.REDUCE):
      first_reduce_rng = k.ranges_of(AxisType.REDUCE)[0]
      if any(u is first_reduce_rng for u in idx0.split_uop(Ops.ADD)) and all(r in idx1.ranges for r in idx0.ranges):
        for global_idx in k.axes_of(AxisType.GLOBAL):
          if first_reduce_rng.src[0].divides(MV_THREADS_PER_ROW) is not None and k.full_shape[global_idx]%(MV_BLOCKSIZE*MV_ROWS_PER_THREAD) == 0:
            if DEBUG >= 3:
              print(f"MATVEC: {k.full_shape=} {first_reduce_rng.render()} {MV_BLOCKSIZE=} {MV_THREADS_PER_ROW=} {MV_ROWS_PER_THREAD=}")
            try:
              if MV_THREADS_PER_ROW > 1: k.apply_opt(Opt(OptOps.GROUP, 0, MV_THREADS_PER_ROW))
            except KernelOptError: pass
            if MV_BLOCKSIZE > 1: k.apply_opt(Opt(OptOps.LOCAL, global_idx, MV_BLOCKSIZE))
            if MV_ROWS_PER_THREAD > 1: k.apply_opt(Opt(OptOps.UPCAST, global_idx, MV_ROWS_PER_THREAD))
            return k

  # are we grouping? (requires local shape support)
  if resolve(prod(k.output_shape[i] for i in k.upcastable_dims) <= (240 if NOLOCALS else 2048), False):
    for axis, sz in itertools.product((0, 1, 2), (16,)):
      try:
        k.apply_opt(Opt(OptOps.GROUPTOP, axis, sz))
        break
      except KernelOptError: pass

  # no more opt if we are grouping
  if k.group_for_reduces: return k

  # **** below this line need to be optional and benchmarked ****

  # if there are small dims with lots of valid masks, upcast them (they might be from Tensor.stack)
  to_upcast: list[int] = []
  where_gate_rngs = {r for u in k.ast.backward_slice if u.op is Ops.WHERE for r in u.src[0].ranges}
  # upcast leading axes first (hack-ish for winograd; we actually want to upcast masked axes with low stride first)
  for axis in k.upcastable_dims:
    # for Schedule, we check if the range is used in INDEX gates or WHERE gates
    is_masked = k.rngs[axis] in where_gate_rngs
    max_masked_upcast = min(7 * 7, dsp_vector_lanes // k.upcast_size()) if is_dsp else 7 * 7
    if k.full_shape[axis] <= 7 and is_masked and prod(k.full_shape[j] for j in to_upcast) * k.full_shape[axis] <= max_masked_upcast:
      # upcasting a masked global axis moves that range out of the launch grid into each work-item
      # under IMAGE, skip the upcast unless enough global work-items remain after it to hide memory latency
      if IMAGE and k.axis_types[axis] is AxisType.GLOBAL:
        global_upcast = prod(k.full_shape[i] for i in to_upcast if k.axis_types[i] is AxisType.GLOBAL) * k.full_shape[axis]
        global_items_after = prod(k.full_shape[i] for i in k.axes_of(AxisType.GLOBAL)) // global_upcast
        if resolve(global_items_after < getenv("OCCUPANCY_FLOOR", 4096), False): continue
      if DEBUG >= 4: print(f"upcasting masked axis : {axis}")
      to_upcast.append(axis)
  is_dsp = k.ren is not None and k.ren.target.device == "DSP"
  # on the DSP, the full upcast of small masked axes (up to 7x7 = 49 lanes) fills the upcast budget below (< 32), so a
  # unit-stride axis never gets its 128-lane HVX vector -- a RoiAlign's 7x7 bins x 2x2 samples ended up 784 scalar
  # gathers per channel with the 256-channel loop scalar. Keep the masked upcasts only when no axis can take a
  # contiguous HVX-width upcast (HVX_UPCAST_CONTIG). Only for reductions: for elementwise kernels (a bitonic sort's
  # split/cat stages) the masked upcasts are what keep the cat's selects out of the inner loop, and dropping them doubled
  # a TopK's instructions
  if is_dsp and HVX_UPCAST_CONTIG and k.axes_of(AxisType.REDUCE) and to_upcast and any(
      k.full_shape[a] % w == 0 and a not in to_upcast and _unit_stride(k, a) for a in k.upcastable_dims for w in (128, 64, 32)):
    to_upcast = []
  # HVX_EW_DROP_MASKED=1: elementwise too, when another axis is unit-stride in every buffer and fills 32-lane vectors. A RoPE's
  # rotate-half (Slice/Neg/Concat) masks its 2 halves: upcast, they mixed lanes i and i+64 of one vector, and the rest of the
  # upcast budget went to the rows as 8 KB-strided gathers -- all scalar code. Kept as a loop, each half is one whole-vector
  # select (ops_dsp's nested splat WHERE): the Qwen3 q RoPE 491 -> 29 us on the V68. Off by default: the masked upcasts keep a
  # bitonic sort's cat selects out of the inner loop (see above)
  if is_dsp and HVX_EW_DROP_MASKED and not k.axes_of(AxisType.REDUCE) and to_upcast and any(
      a not in to_upcast and _every_unit_stride(k, a) and k.full_shape[a] % 32 == 0 for a in k.upcastable_dims):
    to_upcast = []
  for axis in to_upcast[::-1]: k.apply_opt(Opt(OptOps.UPCAST, axis, 0))

  # potentially do more upcasts of non reduce axes based on a heuristic
  upcasted_axis: set[int] = set()
  while resolve(prod(k.output_shape[i] for i in k.upcastable_dims) >= 1024) and (k.upcast_size() < 32):
    xb_choices = []
    # consider upcasts up to one HVX vector (the lane count depends on the reduction dtype); real shapes like ...x272
    # aren't multiples of 128 and would otherwise fall back to a 4-wide upcast for byte-sized reductions
    dsp_upcast_sizes = [s for s in [128,64,32,16,8,4] if s * k.upcast_size() <= dsp_vector_lanes]
    vector_dsp = is_dsp and not dsp_scalar_float
    for axis, upcast_amount in [(a, u) for a in k.upcastable_dims for u in
        ((dsp_upcast_sizes + _odd_upcasts(k, a, dsp_vector_lanes // k.upcast_size()) if not len(upcasted_axis) else [])
         if vector_dsp else [3,4])]:
      # if we haven't upcasted it, it mods, and buffer has stride 0 on axis while having no stride 0 in the upcasted axis already
      if axis in upcasted_axis or k.full_shape[axis]%upcast_amount != 0: continue
      rng = k.rngs[axis]
      if any(rng not in b.src[1].get_idx().backward_slice and all(r2 in b.src[1].get_idx().backward_slice
          for r2 in k.ranges_of(AxisType.UPCAST, AxisType.UNROLL)) for b in k.bufs):
        num_strides, sum_strides, gathers = 0, 0, 0
        for b in k.bufs:
          idx = b.src[1].get_idx()
          if rng in idx.backward_slice: num_strides += 1
          unit = False
          for c in idx.split_uop(Ops.ADD):
            if c is rng: sum_strides, unit = sum_strides + 1, True
            if c.op is Ops.MUL and c.src[0] is rng and c.src[1].op is Ops.CONST: sum_strides += c.src[1].val
            if c.op is Ops.MUL and c.src[1] is rng and c.src[0].op is Ops.CONST: sum_strides += c.src[0].val
          # a buffer indexed along the axis other than at unit stride: its vector access is a gather (scalar loads on HVX)
          if rng in idx.backward_slice and not unit: gathers += 1
        # on the DSP first avoid gathers (HVX_UPCAST_CONTIG=1), then prefer the widest vector for the same axis (both keys are 0
        # elsewhere, so ordering is unchanged)
        # v65 (upcast_max_bytes set): an upcast that makes a load a gather only costs -- float code there is scalar, and integer
        # vectors need unit stride. Such a kernel (a conv epilogue over 1350 pixels: only the channel axis divides) stays scalar
        # (integer reductions too: they are HVX vector code; only the scalar float register blocking gains from such upcasts)
        if is_dsp and max_bytes is not None and not dsp_scalar_float and gathers and getenv("DSP_V65_NO_GATHER_UPCAST", 1): continue
        # HVX: no gathering upcast for a broadcast's reuse while another axis is unit-stride in every buffer (HVX_UPCAST_CONTIG takes
        # it below). A per-key bias on attention scores made the rows the lanes: the max over 928 x 960 fp16 scores read 2-byte
        # gathers 960 apart, 27.5 M cycles vs 3.4 M for the sum next to it
        # (reductions only: an elementwise stack of per-head outputs got 3x slower without its row upcast)
        if vector_dsp and HVX_UPCAST_CONTIG and gathers and k.reduceop is not None and not k.axes_of(AxisType.UPCAST) and \
            any(a2 != axis and _every_unit_stride(k, a2) for a2 in k.upcastable_dims): continue
        # elementwise too when the unit-stride axis fills whole HVX vectors in every buffer (HVX_EW_NO_GATHER_UPCAST): the raw-tile
        # attention's exp (scores broadcast-shifted by a per-query max over 480 row pairs) and that max's broadcast went scalar.
        # Not for an axis a comparison reads (a stack of per-head outputs: a select chain on the head index, which the upcast folds)
        if vector_dsp and HVX_UPCAST_CONTIG and gathers and k.reduceop is None and not k.axes_of(AxisType.UPCAST) and \
            getenv("HVX_EW_NO_GATHER_UPCAST", 1) and \
            not any(u.op in (Ops.CMPNE, Ops.CMPLT, Ops.CMPEQ) and rng in u.backward_slice for u in k.ast.toposort()) and \
            any(a2 != axis and _every_unit_stride(k, a2) and isinstance(n2:=k.full_shape[a2], int) and
                all(n2 * b.src[0].dtype.itemsize % 128 == 0 for b in k.bufs) for a2 in k.upcastable_dims): continue
        xb_choices.append((gathers if vector_dsp and HVX_UPCAST_CONTIG else 0, num_strides, sum_strides, -upcast_amount if vector_dsp else 0,
                           axis, upcast_amount))
    if xb_choices:
      xb_choices = sorted(xb_choices)
      if DEBUG >= 4: print(f"more upcast axis : {xb_choices}")
      k.apply_opt(Opt(OptOps.UPCAST, xb_choices[0][-2], xb_choices[0][-1]))
      upcasted_axis.add(xb_choices[0][-2])
    else: break

  # on the DSP, an elementwise kernel whose small masked axes were upcast above (a stack of taps) keeps that narrow upcast and
  # nothing else: the loop above only widens axes some buffer broadcasts along, and the "nothing upcasted" fallback below no
  # longer fires, so a flat per-sample map ran 4 lanes wide. HVX_UPCAST_ELEMWISE widens a unit-stride axis to a 32-lane fp32
  # vector (up to 128 lanes in all) when every buffer reads it at unit stride
  if is_dsp and HVX_UPCAST_ELEMWISE and not k.axes_of(AxisType.REDUCE) and k.upcasted and k.upcast_size() < 32:
    for axis, w in itertools.product(k.upcastable_dims[::-1], (128, 64, 32)):
      if (w == 32 or k.upcast_size() * w <= 128) and k.full_shape[axis] % w == 0 and \
          (_every_unit_stride(k, axis) or _contiguous_with_upcast(k, axis)):
        k.apply_opt(Opt(OptOps.UPCAST, axis, w))
        break

  # on the DSP, a reduction nothing broadcasts into (a per-element dot product like q . k over a small head dim) got no upcast
  # above; the unroll below would then take every "nothing upcasted" case and leave it scalar. Upcast the innermost output
  # axis first instead: a vector accumulator per 128 outputs, the reduce stays a loop
  # (not for scalar float on v65: 128 accumulators live in memory, and a GEMV with [out, in] weights reads 128 rows per step)
  if is_dsp and HVX_UPCAST_CONTIG and not (v65_float and getenv("DSP_SCALAR_GEMV", 1)) and not k.axes_of(AxisType.UPCAST) and \
      k.axes_of(AxisType.REDUCE):
    # (on v65: the unit-stride axis, which needn't be the last -- a channel-blocked depthwise conv's is the 32 channels, its last
    # the image width -- and at most one register of lanes). The axis at unit stride in the most buffers first: a W16 depthwise conv
    # writing NCHW has its width at unit stride in the output only, and upcasting it made the input and weight loads 32-lane gathers
    axes = [k.upcastable_dims[-1]] if k.upcastable_dims else []
    if max_bytes is not None:
      axes = sorted([a for a in k.upcastable_dims if _unit_stride(k, a)][::-1], key=lambda a: -_unit_stride_bufs(k, a)) + axes
    for axis, splits in itertools.product(axes, [s for s in [128,64,32] if max_bytes is None or s <= dsp_vector_lanes]):
      if k.full_shape[axis] % splits == 0:
        k.apply_opt(Opt(OptOps.UPCAST, axis, splits))
        break

  # if last reduce dim is small(ish), loop unroll the reduce
  # NOTE: this can fail on multireduce with mismatching dimensions, this is okay
  try:
    # scalar float on v65: accumulators x unrolled taps must stay near the 32-register file, or the loop body is spills
    scalar_cap = getenv("DSP_SCALAR_UNROLL", 16) if dsp_scalar_float else None
    # a loop over a register table's entries (Tensor.stage) reads them as scalars: unrolled whole, the reads became one vector load
    # and a lane extraction per entry. STAGE_UNROLL entries a step (pairs of 64-bit loads; 1 -> 4: generated MSDA enc1 16.1 -> 14.9 ms)
    if k.unrollable_dims and _reads_stage(k, k.unrollable_dims[-1]):
      if (su:=getenv("STAGE_UNROLL", 4)) > 1 and k.full_shape[k.unrollable_dims[-1]] % su == 0:
        k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, su))
    elif k.unrollable_dims and (k.upcast_size() <= 4 or not k.axes_of(AxisType.UNROLL)) and (k.upcast_size() < 64) and \
        (scalar_cap is None or k.upcast_size() * k.full_shape[k.unrollable_dims[-1]] <= scalar_cap):
      if (s:=k.full_shape[k.unrollable_dims[-1]]) <= 32:
        k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, 0))
        # if it's small, upcast a second reduce dimension too
        if k.unrollable_dims and s <= 3 and k.full_shape[k.unrollable_dims[-1]] <= 3 and \
            (scalar_cap is None or k.upcast_size() * k.full_shape[k.unrollable_dims[-1]] <= scalar_cap):
          k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, 0))
      else:
        for splits in [4]:
          if k.full_shape[axis:=k.unrollable_dims[-1]]%splits == 0:
            k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, splits))
            break
  except KernelOptError: pass

  # v65 elementwise (a copy, a plane split, a layout change): the rules above only upcast an axis some buffer broadcasts along, and
  # a small masked/slot upcast (a queue's 5 slots) stops the fallback below, so a byte copy ran one byte at a time. Vectorize a
  # unit-stride axis: up to 128 lanes, and at most 8 registers live across the slots already upcast
  if is_dsp and max_bytes is not None and not k.axes_of(AxisType.REDUCE) and getenv("DSP_V65_COPY_VECTORIZE", 1) and \
      not any(_unit_stride(k, a) for a in k.axes_of(AxisType.UPCAST)):
    itemsize = max(b.src[0].dtype.itemsize for b in k.bufs)
    for axis in k.upcastable_dims[::-1]:
      # unit stride in every buffer that uses the axis (one strided buffer makes the vector a gather: DM's 345x3x64 kernels got slower)
      rng = k.rngs[axis]
      if not _unit_stride(k, axis) or any(rng in b.src[1].get_idx().backward_slice and
                                          not any(c is rng for c in b.src[1].get_idx().split_uop(Ops.ADD)) for b in k.bufs): continue
      if (s:=next((s for s in (128, 64, 32, 16) if k.full_shape[axis] % s == 0 and s * k.upcast_size() * itemsize <= 1024), None)):
        k.apply_opt(Opt(OptOps.UPCAST, axis, s))
        break

  # if nothing at all is upcasted and it's easy to, do an upcast (on the DSP, up to one HVX vector)
  for splits in ([s for s in [128,64,32,16,8,4] if s <= dsp_vector_lanes] if is_dsp and not (v65_float and getenv("DSP_SCALAR_GEMV", 1))
                 else [4]):
    if not k.upcasted and k.upcastable_dims and k.full_shape[k.upcastable_dims[-1]] % splits == 0:
      # an odd-width HVX upcast first, where it beats the power-of-two split this would take (900: 100 lanes, not 4)
      odd = _odd_upcasts(k, k.upcastable_dims[-1], dsp_vector_lanes) if is_dsp else []
      k.apply_opt(Opt(OptOps.UPCAST, k.upcastable_dims[-1], odd[0] if odd and odd[0] > splits else splits))
      break

  # on the DSP, an fp16 elementwise kernel with an exp2 (the qf16 polynomial: ~20 dependent ops per vector) at 128 lanes keeps
  # two vectors' chains in flight, one HVX op per packet. HVX_EW_EXP_LANES widens it: 256, four (the attention's exp over raw
  # tiles, 117 -> 74 us per head on the V69; 512 took 93)
  if is_dsp and (wl:=getenv("HVX_EW_EXP_LANES", 256)) > 128 and not k.axes_of(AxisType.REDUCE) and k.upcast_size() == 128 and \
      all(b.src[0].dtype.itemsize == 2 for b in k.bufs) and any(u.op is Ops.EXP2 for u in k.ast.backward_slice):
    for axis in k.upcastable_dims[::-1]:
      if k.full_shape[axis] % (wl // 128) == 0:
        k.apply_opt(Opt(OptOps.UPCAST, axis, wl // 128))
        break

  # **** local groups ****

  if k.ren.has_local:
    if NOLOCALS:
      k.apply_opt(Opt(OptOps.NOLOCALS))
    else:
      # prioritize making expand axes local
      local_axis_ranking = [(any(k.rngs[axis] not in b.src[1].get_idx().backward_slice for b in k.bufs), axis) \
                              for axis in k.axes_of(AxisType.GLOBAL, AxisType.WEAK) if k.rngs[axis].src[0].op is Ops.CONST]
      to_local: list[tuple[int, int]] = []
      for _, axis in sorted(local_axis_ranking, key=lambda x: (-x[0], -x[1])):
        local_size = prod(sz for _, sz in to_local)
        local_sz: int|None = next((x for x in ([32] * (axis == 0) + [16,8,4,3,2]) if k.full_shape[axis] % x == 0 and local_size * x <= 128), None)
        if local_sz is not None: to_local.append((axis, local_sz))
      deleted_shape = 0
      for axis, local_sz in sorted(to_local[:3]):
        axis = axis - deleted_shape
        will_delete_shape = local_sz == k.full_shape[axis]
        k.apply_opt(Opt(OptOps.LOCAL, axis, local_sz))
        if will_delete_shape: deleted_shape += 1

  return apply_threads(k)

def _work_per_elem(k:Scheduler) -> int:
  # a rough per-element cost of the kernel: its ALU ops, transcendentals / reciprocals 20 each (scalar float code on the DSP: an
  # inverse sigmoid of 2700 reference points, exp + two reciprocals + a log polynomial each, took 1.2 ms on one thread)
  heavy = (Ops.EXP2, Ops.LOG2, Ops.RECIPROCAL, Ops.SQRT, Ops.SIN, Ops.FDIV)
  return max(1, sum(20 if u.op in heavy else 1 for u in k.ast.toposort() if u.op in GroupOp.ALU and dtypes.is_float(u.dtype)) // 8)

def apply_threads(k:Scheduler, weight:int=1) -> Scheduler:
  if k.ren.has_threads and k.ren.global_max is not None:
    pool = getattr(k.ren, "pool_threads", k.ren.global_max[0])
    if getattr(k.ren, "thread_work_weighted", False):
      # (a kernel left scalar or a few lanes wide does a vector's work per element: the decoder's reference-point sigmoid /
      # inverse sigmoid, 1800 values of ~70 dependent scalar ops, ran on one thread for 0.15-0.3 ms -- HVX_SCALAR_THREAD_WEIGHT)
      w = weight * _work_per_elem(k) * (max(1, 32 // max(1, k.upcast_size())) if getenv("HVX_SCALAR_THREAD_WEIGHT", 1) else 1)
      def few(t:int) -> bool: return resolve(prod(k.full_shape) * w // getattr(k.ren, "thread_min_elems", 128 << 10) < t)
    else:
      def few(t:int) -> bool: return resolve(prod(k.full_shape) // getattr(k.ren, "thread_min_elems", 128 << 10) < t)
    def balance(t:int) -> float: return t / (pool * -(-t // pool))
    def balanced(axis:int) -> list[int]:
      n = k.full_shape[axis]
      return [t for t in range(pool + 1, k.ren.global_max[0] + 1) if isinstance(n, int) and n % t == 0 and balance(t) >= 0.85]
    for threads in [32,16,12,8,6,5,4,3,2]:
      # Skip if too many threads. Heuristic: use about 128K ops per thread (a renderer whose per-element cost is far higher, like
      # the DSP's scalar float, sets a lower thread_min_elems)
      if threads > pool or few(threads): continue
      # fewer threads than the pool where more slices than threads spread better (HVX_THREAD_BALANCE): 30 rows of vectors as 15
      # slices over 4 threads (94%) rather than 3 threads (75%) -- the attention softmax's reduces over raw tiles
      if threads < pool and getenv("HVX_THREAD_BALANCE", 1) and k.ren.global_max[0] > pool and not few(pool) and \
          any(balance(t) > threads / pool for a in k.axes_of(AxisType.WEAK) for t in balanced(a)): break
      for axis in k.axes_of(AxisType.WEAK):
        if k.full_shape[axis] % threads == 0:
          try: k.apply_opt(Opt(OptOps.THREAD, axis, threads))
          except KernelOptError: pass
          break
      if k.applied_opts and k.applied_opts[-1].op is OptOps.THREAD: break
    # no axis divides by a pool size (625 rows = 5^4): more slices than threads, when they spread evenly enough (25 slices over 4
    # threads: 89%). BEVFormer's LayerNorm second stage ran on one thread, 0.7 ms per call
    if pool > 1 and k.ren.global_max[0] > pool and not any(o.op is OptOps.THREAD for o in k.applied_opts) and not few(pool):
      for axis in k.axes_of(AxisType.WEAK):
        if cands:=balanced(axis):
          try: k.apply_opt(Opt(OptOps.THREAD, axis, min(cands)))
          except KernelOptError: continue
          break
  return k
