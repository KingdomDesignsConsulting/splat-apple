# Phase 176 conservative spatial culling

**Completed for native near-plane semantics.** The existing compatibility geometry rejects invalid determinant or depth, clips projected bounds to the tile grid, and runs a conservative ellipse test for offscreen tile intersections. A center-only frustum or opacity rule would skip contributors under this implementation. There is no additional far-plane rejection in the prototype.

The experimental kernel short-circuits only where the existing computed center depth is at or behind its near threshold. It preserves the depth entry, index, count of zero and the full depth-order input. Covariance and the unused geometry outputs can be skipped for those records, while sorting, masking, expansion and compositing retain their structure. The offscreen candidate avoids a scene compaction step that could change equal-depth ties. Adversarial views included near-plane geometry, rotated anisotropic bounds, and same-depth contributors.
