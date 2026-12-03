"""GPU-resident Morton clusters with conservative center-depth rejection."""
from dataclasses import dataclass


def spread(value):
    value = (value | (value << 16)) & 0x030000FF
    value = (value | (value << 8)) & 0x0300F00F
    value = (value | (value << 4)) & 0x030C30C3
    return (value | (value << 2)) & 0x09249249


@dataclass(frozen=True)
class Clusters:
    minimum: object
    maximum: object
    group_for_original: object
    count: int

    @property
    def bytes(self):
        return self.minimum.nbytes + self.maximum.nbytes + self.group_for_original.nbytes


def build(mx, points, leaf_size=256):
    """Build a single GPU cluster level, keeping original Gaussian identities."""
    count = points.shape[0]
    if points.shape != (count, 3) or count == 0 or count >= 2**31 or leaf_size < 1:
        raise ValueError("Invalid point shape or cluster leaf size")
    lo, hi = mx.min(points, axis=0), mx.max(points, axis=0)
    extent = hi - lo
    unit = (points - lo) / mx.where(extent > 0, extent, 1)
    fixed = mx.clip(unit*1023, 0, 1023).astype(mx.uint32)
    xyz = [spread(fixed[:, i]) for i in range(3)]
    order = mx.argsort(xyz[0] | (xyz[1] << 1) | (xyz[2] << 2))
    ordered = points[order]
    pad = (-count) % leaf_size
    if pad:
        ordered = mx.concatenate((ordered, mx.broadcast_to(ordered[-1:], (pad, 3))))
    nodes = ordered.reshape(-1, leaf_size, 3)
    original_groups = mx.zeros((count,), dtype=mx.int32).at[order].add(
        mx.arange(count, dtype=mx.int32)//leaf_size
    )
    return Clusters(mx.min(nodes, axis=1), mx.max(nodes, axis=1), original_groups, count)


def nodes_visible(mx, clusters, camera_z, znear):
    """Keep all nodes whose center bounds could reach the native near plane."""
    direction = camera_z[:3]
    translation = camera_z[3]
    farthest = mx.where(direction >= 0, clusters.maximum, clusters.minimum)
    scale = mx.sum(mx.maximum(mx.abs(clusters.minimum), mx.abs(clusters.maximum))
                   * mx.abs(direction), axis=1) + mx.abs(translation)
    upper = mx.sum(farthest*direction, axis=1) + translation
    # Pad for float32 evaluation order, FMA, and boundary roundoff. Nonfinite
    # arithmetic bypasses rejection so the native renderer keeps authority.
    margin = 16*2**-23*mx.maximum(scale, 1)
    return ~(mx.isfinite(upper) & mx.isfinite(margin) & (upper + margin < znear))


def visible_original(mx, clusters, camera_z, znear):
    return nodes_visible(mx, clusters, camera_z, znear)[clusters.group_for_original]
