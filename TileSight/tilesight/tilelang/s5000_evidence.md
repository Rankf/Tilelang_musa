# MP31 performance evidence

Use the unified checkout in the TileLang-MUSA environment. Keep the normal
static defaults. The optional evidence command consumes saved captures, it
does not allocate devices or enable a profiler. Use the online collector or
the MCU application replay procedure in s5000_joint_mcu.md first.

```bash
python -m tilesight.tilelang.evidence --model kernel.py:build_kernel --factory-args '{"N_total":4096}' --out model
python -m tilesight.tilelang.evidence --tiles "$SESSION" --out captured
python -m tilesight.tilelang.evidence --mcu-log batch.log --manifest kernels.json --out counters
python -m tilesight.tilelang.evidence --model kernel.py:build_kernel --factory-args '{"N_total":4096}' \
  --mcu-log batch.log --manifest kernels.json --timing receipt.json --out joint
```

Each directory must be new. The model command also emits report.json, HTML,
CSV and trace.perfetto.json. The trace visualizes the model. The additional
evidence.json preserves independent scopes. The same build can have different
launch shapes. kernels.json is a list of dataclasses.asdict(kernel_identity(profile))
from tilesight.tilelang.mcu_joint, in submission order. Retain batch.log and
batch.mcu-rep together. Only a single matching kernel is accepted. Repeated
identical submissions must be disambiguated before profiling. Bind the same
input fixture and compilation options across runs. A kernel identity alone
cannot distinguish the values of two runtime inputs.

A timing receipt has kernel (one of the same identity objects), status "ok",
optional case, positive us, and a meta object containing timing "mupti",
drop_counter_proven_live true, dropped_records 0 and all_iterations_attributed
true. Obtain this independently from a non-instrumented run. Compare static
and C0 APE only after pricing. C0 is diagnostic. The static bundle remains
unchanged. The Python build_report(profile, observations=..., timing=...)
API also supports kernels reconstructed directly from a PrimFunc.

--tiles accepts an audited online session with session_validation.json,
trace_enriched.jsonl and its kernels directory. For combined model and
tile runs, use both --model and --tiles. Every event retains its launch,
CTA, operation and lowered instance. Per-CTA min, max and mean describe
observed issue windows only. Never sum concurrent windows, extrapolate
unobserved blocks or compare clock cycles to modeled completion seconds.
MCU counters stay at kernel scope. Unique straight-line GEMM/reduction
matches require agreement on build, launch and operand geometry.
For separately reviewed cross-build comparisons only, --review accepts
model_sha256, capture_sha256, plan_sha256 and a paths dictionary mapping
collector op_id to model path. These entries carry reviewed_cross_build,
never same_build. No automatic fallback by name. Exit 3 means unresolved
events were retained for review. Exit 2 indicates invalid inputs.

Use `--step J-D-sustained` with a model and MCU capture to compare the
experimental sustained tensor rate against static prediction. Run the same
command in a separate output directory without this flag for C0. The
sustained-rate experiment does not include the C0 atomic fallback. Restrict
it to reviewed dense workloads and retain both results for comparison.

Run tests with python -m pytest tests/tilelang/test_s5000*.py tilesight/modeling/tests/test_program_report.py.
