# S5000 MP31 joint prediction with MCU 1.3.0

This is an opt-in experiment for a complete static precision profile at the
microbenchmark architecture settings. The default frontend has no dependency
on a GPU capture. Collect counters and uninstrumented timing separately.

```python
from tilesight.tilelang.mcu import METRICS, read_capture
from tilesight.tilelang.mcu_joint import kernel_identity, predict_us

# profiles must be in submission order for the frozen inputs
manifest = [kernel_identity(profile) for profile in profiles]
observations = read_capture("batch.log", manifest)
for profile, observation in zip(profiles, observations):
    static = predict_us(profile)
    joint = predict_us(profile, observation, step="C0")
```

The capture driver must verify the same generated source hash, symbol,
grid and block against the uninstrumented launch receipt before profiling.
Use a dedicated single-device environment verified at PCI 0000:ca:00.0.
The current reader checks this PCI address, context 1 and stream 0.
Use MCU application replay, normal dump mode and a comma-separated
`METRICS` selection. Keep the combined stdout/stderr and the matching
SQLite sidecar, e.g. `batch.log` and `batch.mcu-rep`. Print and flush
`BEGIN <unique decimal token> <lowercase source SHA256>` before each
synchronized target launch and `END <same token>` after it. The source
digest covers the exact UTF-8 kernel source. Tokens must be stable across
passes. Keep initialization kernels outside the filter.

`read_capture` rejects ambiguous, failed, incomplete or mismatched runs.
`read_sections` also supports selected metric groups. It returns None for
a mismatched submission only when the remaining positions are unambiguous.
For split runs, verify identical generated source, geometry and input
fixture including initialization and seeds in each manifest. Merge only
validated sections from that launch. Use `combine` for schema validation
and construct an `Observation` with its verified kernel identity. A
correlation ID is meaningful only within its own capture. Never fill a
missing service metric with zero. L2PU hit percentage is optional and
diagnostic. Keep frequency, rates, durations and cycles outside this API.

|Step|Change|
|---|---|
|J-A|Replace DDR service. Retain the independent static L2 path including private traffic.|
|J-B|Replace L2 service with L1 downstream bytes and remove the static private multiplier.|
|J-C|Apply competing service estimates for bank conflicts and atomic pressure.|
|J-D|Rerun scheduling at 431.0864 TFLOP/s for FP16/BF16 with the same calibration.|
|J-D-sustained|Treat the measured tensor rate as sustained. Still apply compute efficiency to scalar and SFU work.|

To evaluate a held-out calibration, call `joint_work(profile, observation,
step=...).predict_us(calibration)`. Only work terms reach calibration.
The mode preserves the scheduled residual and replaces only the visible
part of resource service. DDR and L2 overlap. L1 downstream can omit TME
traffic. A global atomic count does not reveal address contention. The
stride-eight probe supports a warp-wave interpretation of bank conflicts,
but the two shared wavefront maxima are nonzero even for vector copy.
These limitations can regress accurate static estimates. Keep the per-step
comparison and validate on independent fixtures before deployment.

## Stage 2 CPU experiments

Start from a complete MP31 static precision profile under set_to_microbench.
The original estimate and its seven calibration values are immutable.

```python
from tilesight.tilelang.service_phases import static_experiment
from tilesight.tilelang.mcu_joint import phase_prediction

work, audit = static_experiment(profile, tensor_tflops=431.0864, cache=True)
experimental_us = profile.chip_calibration.predict_us(work)
result = phase_prediction(profile, observation, step="C01")
```

Omit tensor_tflops for B2 alone and omit cache for B1 alone. B1 reprices
only FP16/BF16 on the frozen reference schedule. Incomplete resident groups,
partial visibility and unsupported tensor types keep the complete reference.
B2 post-processes bounded sites on that ledger. It assumes cold waves of
lockstep CTAs, projected tile identities and a capacity budget per site.
Sector limits are sensitivity estimates for contiguous transactions.
Unknown addresses retain their prior service. TME bytes stay in the static
L2 bill. A global RMW makes the compressed DDR result diagnostic only.

The J series above exists for historical comparison. C0 is the default
when supplying an observation to predict_us. C01 adds port reservations
and dependent-wave bounds. B12C01 combines the two opt-ins. An observation
with any global atomic requests returns the entire same-fold static value.
Keep the shadow value for audit. A zero at a static global RMW site requires
external proof that the update was conditional and the predicate was false.
The diagnostic percentage is excluded from Physical. Historical source,
input and binary hashes can be recomputed from surviving artifacts, but
only newly attested per-pass records can prove identical initial states.

## Regression checks

Run `python -m pytest tests/tilelang/test_s5000_phases.py tests/tilelang/test_s5000_mcu.py`.
The frozen fixture checks 321 modeled work vectors against the original
static predictions. It contains no measurements or kernel identifiers.
For command-line examples see the [evidence guide](../tilesight/tilelang/s5000_evidence.md).
