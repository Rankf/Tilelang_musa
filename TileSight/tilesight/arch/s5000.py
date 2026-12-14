"""Moore Threads S5000 (PH100 / MP31) chip-level service rates."""

from .arch_base import Arch


class S5000(Arch):
    def __init__(self):
        super().__init__()
        self.core = "S5000"
        self.sm_count = 60
        self.ddr_capacity = 80 * 1024**3
        self.l2_capacity = 60 * 1024**2
        self.configurable_smem_capacity = 192 * 1024
        self.register_capacity_per_sm = 131072 * 4  # TileSight uses bytes.
        # MUSA 5.2 occupancy API limits for MP31. Physical register capacity
        # remains above; the effective Temp register budget is independently
        # constrained by compiler/driver resource receipts.
        self.max_resident_threads_per_sm = 2048
        self.max_blocks_per_sm = 16
        self.occupancy_warp_size = 32
        self.occupancy_registers_per_sm = 122880
        self.occupancy_register_granularity_per_warp = 128
        self.occupancy_smem_granularity = 256
        self.sm_sub_partitions = self.warp_schedulers_per_sm = 4
        self.tensor_cores_per_sm = 1
        self.tensor_core_shape = (16, 8, 8)
        self.tensor_core_flops = 2 * 16 * 8 * 8
        self.fp32_cores_per_sm = 128
        self.sfu_cores_per_sm = 8
        self.l1_smem_throughput_per_cycle = 128
        self.support_wgmma = self.support_utcmma = False
        self.set_to_spec()

    def _compute_at(self, frequency):
        self.base_freq = self.max_freq = frequency
        chip_cycles = self.sm_count * frequency
        # One 32-lane, 32-bit operand per scheduler per issue cycle.
        # This is an issue-width proxy for TileSight moves, not an RF benchmark.
        self.register_bandwidth = chip_cycles * self.warp_schedulers_per_sm * 32 * 4
        self.fp16_tensor_flops = chip_cycles * self.tensor_core_flops
        self.int8_tensor_flops = self.fp8_tensor_flops = 2 * self.fp16_tensor_flops
        self.fp32_cuda_core_flops = chip_cycles * self.fp32_cores_per_sm * 2
        # Use the FP32 vector rate for scalar half work in the absence of an
        # independent packed-half peak supported by the frontend's accounting.
        self.fp16_cuda_core_flops = self.fp32_cuda_core_flops
        self.sfu_flops = chip_cycles * self.sfu_cores_per_sm

    def set_to_spec(self):
        self.sustained_tensor_rates = {}
        self.fp64_cuda_core_flops = None  # No nominal-clock measurement.
        self._compute_at(1.5e9)
        self.ddr_bandwidth = 1600e9
        self.l2_bandwidth = 7168e9
        self.smem_bandwidth = 11.52e12  # 60 MPs x 1.5 GHz x 128 bytes/cycle.
        self.ddr_max_util = self.l2_max_util = self.l1_max_util = self.compute_max_util = 1.0
        return self

    def set_to_microbench(self):
        self.set_to_spec()
        # Card 6, MP31, 2026-12-13. Eight independent FP64_DFMA chains.
        # 960 * 256 * 512 * 8 * 2 FLOPs / (654.399991 us / 4).
        # See docs/s5000_unified_frontend.md for the event samples.
        self.fp64_cuda_core_flops = 12.306e12
        self._compute_at(1.75e9)  # Measured S5000 MCU active core clock.
        self.ddr_max_util = 0.876
        self.l2_max_util = 0.342
        self.l1_max_util = 0.95
        # 215.04 TFLOP/s is the historical active FP16 model service rate.
        # Keep the archived 153.4 TFLOP/s sustained normalization. Card 6
        # matrix measurements exceed 215.04 TFLOP/s.
        self.compute_max_util = 153.4e12 / self.fp16_tensor_flops
        return self

    def get_tensor_core_minimum_ptx(self, bytes=2):
        """Return the MP31 instruction shape through TileSight's shape API."""
        return (16, 8, {4: 4, 2: 8, 1: 16, 0.5: 32}[bytes])

    def set_to_phase_experiment(self, tensor_tflops=431.0864):
        """Fixed-order sensitivity on the microbench schedule, no FP8/INT8 change.

        Card 6 AB measured 431.0864 (half) and 431.5432 (bfloat).
        Use the lower common reference for this experiment.
        """
        import math
        self.set_to_microbench()
        if not math.isfinite(tensor_tflops) or tensor_tflops <= 0:
            raise ValueError("expected a positive sustained rate")
        self.sustained_tensor_rates = dict.fromkeys(("fp16", "bf16"), tensor_tflops * 1e12)
        return self
