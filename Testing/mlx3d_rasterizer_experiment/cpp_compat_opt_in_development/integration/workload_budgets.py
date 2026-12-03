"""Host-only logical resource model and explicit work limits."""
from dataclasses import dataclass

INDEX_LIMIT = 2**31 - 1


def logical_bytes(slots, tile_count):
    """Selected array sizes in bytes, without claiming simultaneous residency."""
    return {
        "expanded_keys_and_ids": 8*slots,
        "permutation": 4*slots,
        "ordinary_rank": 4*slots,
        "ordinary_histogram": 64*((slots+255)//256),
        "tile_ranges": 8*tile_count,
    }


class WorkloadLimitError(RuntimeError):
    """The caller-selected exact workload limit declined this frame or scene."""


@dataclass(frozen=True)
class WorkloadBudget:
    max_gaussians: int | None = None
    max_pixels: int | None = None
    max_duplicates: int | None = None
    max_sorted_slots: int | None = None
    max_logical_bytes: int | None = None

    def __post_init__(self):
        for name,value in vars(self).items():
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")

    def check_scene(self,count):
        self._limit("Gaussian count",count,self.max_gaussians)

    def check_image(self,w,h):
        self._limit("Image pixels",w*h,self.max_pixels)

    def check_sort(self,slots,tiles):
        self._limit("Signed sort indexing",slots,INDEX_LIMIT)
        self._limit("Sorted slots",slots,self.max_sorted_slots)
        self._limit("Logical workspace bytes",sum(logical_bytes(slots,tiles).values()),self.max_logical_bytes)

    def check_duplicates(self,duplicates):
        self._limit("Signed duplicate indexing",duplicates,INDEX_LIMIT)
        self._limit("Projected duplicates",duplicates,self.max_duplicates)

    @staticmethod
    def _limit(label,count,limit):
        if limit is not None and count>limit:
            raise WorkloadLimitError(f"{label} {count:,} exceeds limit {limit:,}")
