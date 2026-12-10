"""CPU dispatch for the default MP31 sampling kernels in TileOPs-MUSA."""

from __future__ import annotations

from dataclasses import dataclass

KERNEL_SOURCE_COMMIT = "eefa3d4840eb8386168b2f3f64544433701f0ed5"
ARCHITECTURE = "mtt_s5000_mp31"
SM_COUNT = 60
SHARED_BUDGET = 192 * 1024
BLOCK_THREADS = 1024
VECTOR_BYTES = 16
INT32_MAX = 2**31 - 1
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
KERNEL_NAMES = {
    "topk": "TopKMaskFwdKernel",
    "topp": "TopPMaskFwdKernel",
    "topk_topp": "TopKTopPMaskFwdKernel",
}
TOPP_KEY_BITS = {"float16": 19, "bfloat16": 16, "float32": 32}
TOPP_BINS = 256


def _ceildiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class SamplingDispatch:
    operator: str
    batch: int
    vocab: int
    dtype: str
    threads: int
    parts: int
    residency: int
    slots: int = 0
    passes: int = 0
    streamed_elements: int = 0
    grid_barriers: int = 0
    reg_tiles: int = 0
    smem_tiles: int = 0
    vector_elements: int = 1

    @property
    def kernel(self) -> str:
        return KERNEL_NAMES[self.operator]

    @property
    def grid(self) -> tuple[int, int, int]:
        return self.batch * self.parts, 1, 1

    @property
    def block(self) -> tuple[int, int, int]:
        return self.threads, 1, 1

    @property
    def kernel_config(self) -> dict[str, int]:
        if self.operator == "topp":
            return {
                "reg_tiles": self.reg_tiles,
                "smem_tiles": self.smem_tiles,
                "pace": 8,
            }
        return {"threads": self.threads, "cluster": 1, "slots": self.slots}

    def workload_arguments(self) -> dict[str, int | str]:
        return {
            "operator": self.operator,
            "batch": self.batch,
            "vocab": self.vocab,
            "dtype": self.dtype,
            "threads": self.threads,
            "parts": self.parts,
            "residency": self.residency,
            "slots": self.slots,
            "passes": self.passes,
            "streamed_elements": self.streamed_elements,
            "grid_barriers": self.grid_barriers,
        }


def _top_p(batch: int, vocab: int, dtype: str, residency: int) -> SamplingDispatch:
    # Mirrors vector_width, row_split and TopPMaskFwdKernel.default_config
    # in kernels/spec206/sampling at KERNEL_SOURCE_COMMIT.
    if batch * vocab > INT32_MAX - BLOCK_THREADS * VECTOR_BYTES:
        raise ValueError("TopP offsets cannot address this shape with int32")
    itemsize = DTYPE_BYTES[dtype]
    vec = VECTOR_BYTES // itemsize if vocab * itemsize % VECTOR_BYTES == 0 else 1
    threads = BLOCK_THREADS
    vectors = vocab // vec
    if batch * _ceildiv(vectors, threads) < SM_COUNT:
        threads = 512
    row_tiles = _ceildiv(vectors, threads)
    parts = max(1, min(row_tiles, SM_COUNT // batch))
    passes = _ceildiv(TOPP_KEY_BITS[dtype], 8)
    # The reserved bytes cover the per-lane bins, their scan, and shared
    # buffer alignment. The remaining budget holds the parked row tiles.
    reserve = (32 * TOPP_BINS + TOPP_BINS + 1) * 4 + 10 * 1024
    tile_elements = threads * vec
    smem_tiles = (SHARED_BUDGET - reserve) // (tile_elements * itemsize)
    chunk = _ceildiv(row_tiles, parts)
    reg_tiles = 1
    cached_elements = min(chunk, reg_tiles + smem_tiles) * tile_elements
    chunk_elements = chunk * tile_elements
    streamed_elements = sum(
        max(0, min(chunk_elements, vocab - part * chunk_elements) - cached_elements)
        for part in range(parts)
    )
    return SamplingDispatch(
        "topp",
        batch,
        vocab,
        dtype,
        threads,
        parts,
        residency,
        passes=passes,
        streamed_elements=streamed_elements,
        grid_barriers=1 + 2 * passes if parts > 1 else 0,
        reg_tiles=reg_tiles,
        smem_tiles=smem_tiles,
        vector_elements=vec,
    )


def resolve_sampling(
    operator: str, batch: int, vocab: int, dtype: str, *, residency: int = 1
) -> SamplingDispatch:
    """Resolve a contiguous [B, V] call with the pinned default MUSA configuration."""
    if operator not in KERNEL_NAMES or dtype not in DTYPE_BYTES:
        raise ValueError(
            "Expected topk, topp, or topk_topp with float16, bfloat16, or float32"
        )
    if any(type(n) is not int or n < 1 for n in (batch, vocab, residency)):
        raise ValueError("Batch, vocabulary, and residency must be positive integers")
    if operator == "topp":
        return _top_p(batch, vocab, dtype, residency)

    # radix_select.cluster_limit returns one on MP31. The default kernels
    # allocate up to 32 slots, even when a row needs scalar I/O.
    slot_elements = VECTOR_BYTES // DTYPE_BYTES[dtype]
    slots = _ceildiv(vocab, BLOCK_THREADS * slot_elements)
    if batch * vocab > INT32_MAX or slots > 32:
        raise ValueError("Shape exceeds the pinned MP31 single-CTA radix kernel limits")
    vec = slot_elements if operator == "topk_topp" and vocab % slot_elements == 0 else 1
    return SamplingDispatch(
        operator,
        batch,
        vocab,
        dtype,
        BLOCK_THREADS,
        1,
        residency,
        slots=slots,
        vector_elements=vec,
    )
