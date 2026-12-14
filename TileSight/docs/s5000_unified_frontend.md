# Unified S5000 TileSight frontend

TileSight models an MP31 kernel from its TileLang `PrimFunc`, MUSA lowering and launch metadata, the S5000 hardware profile, and optional offline MCC facts. Translation produces a `tilesight.Program`. TileSight schedules its work against finite L2, shared memory, occupancy, and compute resources. The seven-constant chip model prices the resulting per-launch service and CTA dispatch. Every kernel uses the same equation and chip constants. Operator names, family labels, benchmark IDs, and measured latency are absent from production feature extraction and prediction.

With MCC, the frontend uses compiled Temp registers and shared allocation for residency. It matches late-MIR loop components to repeated TIR loops when their structure agrees, including explicit producer/consumer roles with known widths. Scalar and SFU excess enters the matched loop or the once-per-CTA schedule. The compiler's address-space-5 transactions separate acyclic spills from recurrent private stack traffic. The base private traffic enters L2 service, with a separate multiplier for recurrent traffic. For a declared tensor-bearing async pipeline, async bookkeeping is excluded from extra blocking-sync cost and stage depth reduces occupancy exposure. Blocking sync remains priced.

## Quick start

Save this as `kernel.py` in the checkout.

```python
from tilelang import language as T

@T.prim_func
def add_one(A: T.Tensor((4096,), "float32"), B: T.Tensor((4096,), "float32")):
    with T.Kernel(32, threads=128) as bx:
        for i in T.Parallel(128):
            B[bx * 128 + i] = A[bx * 128 + i] + 1
```

Run the source profiler with offline MCC by default. Append `--no-mcc` for TIR-only analysis.

```bash
python -m tilesight.tilelang kernel.py:add_one --target mp_31 --arch S5000 \
  --arch-profile set_to_microbench --output s5000.json
```

Run the same command in the verified CPU-only image. The output directory is created in the checkout.

```bash
mkdir -p out
docker run --rm --network none --runtime runc --user "$(id -u):$(id -g)" \
  -e USER=tilesight -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/repo" -w /repo --entrypoint bash \
  tilelang-debugger:s5000-0.1.12-musa.5-tileops-e7eba93 \
  -c '/opt/tileops-ci-v012/bin/python3 -m tilesight.tilelang kernel.py:add_one --target mp_31 --arch S5000 --output out/s5000.json'
```

```python
from kernel import add_one
from tilesight.arch import S5000
from tilesight.tilelang import profile_primfunc, profile_source_file

arch = S5000().set_to_microbench()
options = dict(arch="S5000", target_arch="mp_31", arch_profile="set_to_microbench")
compiled = profile_primfunc(add_one, **options)
tir_only = profile_source_file("kernel.py", "add_one", use_mcc=False, **options)
for profile in (compiled, tir_only):
    if profile.status == "complete":
        print(profile.predicted_s, profile.payload()["estimate"]["kernel_body_s"])
        print(profile.compiler_refusal)
    else:
        print(profile.refusal)
```

`predicted_s` includes the chip model. The estimate's `kernel_body_s` is the scheduled TileSight body, before chip calibration and extra L2 service inferred from private MIR traffic. An MCC failure keeps a valid TIR-only estimate when one can be made and gives a `compiler_refusal`. The CLI exits 0 on completion, 3 on a modeling refusal, and 2 on a bad request or unexpected failure. For historical research replay, `s5000_static_precision=False` selects the prior promoted S5000 pricing path in Python.

## Hardware and compiler provenance

| Quantity | Specification or CPU-model rate | Provenance |
|---|---|---|
| MPs and issue width | 60 MPs, 4 warp schedulers/MP, 32 lanes/warp | S5000/MP31 architecture and MUSA occupancy data |
| Core clock | 1.50 GHz nominal, 1.75 GHz active | S5000 profile and measured MCU active clock |
| Memory and cache | 80 GiB DDR, 60 MiB L2, up to 192 KiB configurable shared memory per MP | Vendor S5000 specifications and MP31 configuration |
| Register file | 131,072 physical 32-bit registers/MP, 122,880 effective Temp registers for occupancy | Physical hardware profile and driver occupancy audit |
| FP32 vector | 23.04 TFLOP/s nominal, 26.88 TFLOP/s at active clock | 128 lanes/MP × FMA × chip clock |
| FP64 vector | 12.306 TFLOP/s in the active profile only | Card 6 FP64_DFMA measurement below |
| SFU | 0.720 / 0.840 trillion modeled SFU operations/s at nominal / active clocks | Eight units per MP in the S5000 architecture profile |
| FP16 MMA | 184.32 / 215.04 TFLOP/s historical nominal / active service and 153.4 TFLOP/s sustained | MP31 MMA geometry and archived efficiency |
| INT8 and FP8 MMA | 368.64 / 430.08 TOP/s or TFLOP/s nominal / active peak | Profile assumes twice the FP16 issue rate for these modes |
| DDR | 1,600 GB/s peak and 1,401.6 GB/s modeled sustained | S5000 profile and archived bandwidth efficiency of 87.6% |
| L2 | 7,168 GB/s peak and 2,451.456 GB/s modeled sustained | Archived L2 efficiency of 34.2% |
| Shared memory | 11.52 TB/s peak and 10.944 TB/s modeled sustained | 128 B per MP cycle at nominal clock and 95% efficiency |

For a CTA with `T` threads and `R` Temp registers per thread, set `W = ceil(T/32)` and `A = round_up(32R, 128)`. Let `B` be total static plus dynamic shared bytes rounded up to a 256-byte allocation. The hardware cap is `min(16, floor(64/W), floor(4 × floor(30720/A)/W), floor(196608/B))`. A zero-sized allocation contributes no register or shared cap. TileSight applies its additional program-storage constraints. The hardware rule exactly matched **190/192 valid driver queries (98.96%)** among 200 MCC captures. Eight captures lacked a successful query.

### Card 6 qualification, 2026-12-13

The active profile uses the measured FP64 rate. The nominal profile has no
qualified FP64 rate. Switching back to nominal clears the measured value.
The archived run used S5000 card 6, driver 3.3.5-server and MCC 5.2.

Each of 960 blocks had 256 threads and eight independent double accumulators.
For each accumulator, repeat `a = fma(a, 0.99991, 0.00013)` 512 times
without outer unrolling and write all results. Each FMA counts twice.
The late MCC listing and the ELF block boundaries agree on eight DFMA
instructions and a back edge per iteration. The bundled objdump did not
independently decode the MP31 mnemonics. Seven four-launch MUSA event times
in microseconds were 654.280007, 654.399991, 654.519975, 654.599965,
654.240012, 654.440045 and 649.800003. The rate is
`960 * 256 * 8 * 512 * 2 * 4 / (654.399991e-6)`, rounded to 12.306e12.
Unroll factors 8 and 16 added moves and yielded 8.80 and 10.38 TFLOP/s.

The independent 8192-cubed FP16 matrix multiply took 2556.61 microseconds
with the second operand transposed and 2550.56 microseconds without
transposition. Both results passed the constant-input check. A repeated
64-cubed FP16 SQMMA with FP32 accumulation yielded 413.30 TFLOP/s.
These results rule out the legacy 215.04 TFLOP/s as a physical ceiling.

See the [Moore Threads S5000 specifications](https://en.mthreads.com/product/S5000).

## Verification and calibration

Version 9.3 separates scheduled work from additional latency at low occupancy.
For a tensor schedule, async copies leave an L2 service floor. When tensor or
SFU work dominates, only memory service remaining after serialization and
async compute overlap contributes to the extra latency factor. Scalar-dominant
work retains its prior exposure.

The seven defaults were fitted to 187 fixed cases. Card 6 FP64 adds two fixed
cases and three shapes with matching launch geometry. Across the original
316 cases, all stage features match and relative prediction changes are at
most 1e-12. No shape timings entered training. Strict leave-one-family-out
(LOFO) uses 16 separate fits, each excluding the evaluated family from the
corresponding fixed cohort. The default column always uses the frozen 187-case
fit, including when evaluating the expanded cohort.

| Cohort | Comparable | Strict LOFO <20% | LOFO GM APE | Equal-family GM | LOFO MAPE | Default <20% | Default GM APE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Common fixed | 187/205 | 130/187 | 9.53% | 14.88% | 20.18% | 135/187 | 8.32% |
| Common shapes | 129/171 | 90/129 | 12.01% | 16.65% | 21.21% | 93/129 | 11.39% |
| Expanded fixed | 189/205 | 132/189 | 9.60% | 14.94% | 20.24% | 136/189 | 8.38% |
| Expanded shapes | 132/171 | 92/132 | 11.99% | 16.33% | 21.36% | 94/132 | 11.60% |

The fixed cohort retains its historical launch-geometry exceptions. All
shapes and both additional fixed cases require matching geometry. The
expanded replay excluded 16 fixed cases and 39 shapes.

| Replay diagnostic | Fixed | Shapes |
|---|---:|---:|
| `GEOMETRY_MISMATCH_OR_UNAVAILABLE` | 0 | 13 |
| `INCOMPATIBLE_BUILD` | 0 | 6 |
| `MULTI_KERNEL_OP` | 4 | 4 |
| `PRIMFUNC_EXTRACT_UNSUPPORTED` | 1 | 0 |
| `TRANSLATE_REFUSAL:INDEX_UNSUPPORTED` | 0 | 2 |
| `TRANSLATE_REFUSAL:OPERATION_UNSUPPORTED` | 1 | 1 |
| `TRANSLATE_REFUSAL:STATEMENT_UNSUPPORTED` | 2 | 2 |
| `TRANSLATE_REFUSAL:UNBOUND_SYMBOL` | 8 | 11 |
| `ok` | 189 | 132 |

The [chip model](../tilesight/tilelang/s5000_chip.py) defines the seven
production constants at full precision. Refitting to 189 fixed cases gives
8.04% in-sample GM APE. This experimental fit is excluded from deployment.

### Limits and test results

Static analysis can refuse unresolved data-dependent loop bounds, source incompatibilities, and incomplete multi-stage reconstructions. Finite L2 and private-traffic modeling use static working sets and compiler CFG estimates. Runtime sparsity, MoE load imbalance, transaction coalescing, and bank conflicts need S5000 MCU/MUPTI Joint measurements for a direct diagnosis. The runtime observation spine in the CLI is currently NCU-oriented.

Run the S5000 frontend tests with TileLang-MUSA in CPU-only Docker. The CUDA frontend examples require the upstream CUDA TileLang build. See the [TileLang frontend guide](../tilesight/tilelang/README.md) for the common API.
