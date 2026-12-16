# Phase 657 · Initial Living Room sparse reconstruction

Authenticate all 286 extracted training photographs and keep the separate flythrough sealed outside the reconstruction. Use a signed/pinned cached PyCOLMAP 3.13.0 wheel with CPU SIFT, deterministic seed 17 and three CPU threads. Preserve the original JPEGs and sequential database. The first overlap-12 pass extracted 780,398 SIFT descriptors and found 692 nonempty verified geometries across 2,063 tested pairs. The sequential map produced ten disjoint components with at most 30 cameras. An integer-property readback error occurred after the native mapper wrote the output. Corrected read-only review authenticated existing model files without recreating or updating them.

On a fresh database copy, match the full set of 40,755 pairs, including 2,063 retained byte-for-byte. Independently verify the cameras, feature tables and original pair data. The supplemental match improved verified geometry from 692 to 1,817 pairs. The largest graph component with at least 30 inliers per edge grew from 104 to 193 images. The corresponding full mapper found eight separate reconstructions. Its largest named model registered 79 training cameras with 7,846 landmarks and 31,445 consistent image-to-point observations. This is a partial reconstruction. Keep separate components in separate coordinate systems and avoid filling unobserved regions by combining incompatible maps.

Selected shared PINHOLE map mean point reprojection error 1.270 pixels at original 3840 × 2160, p95 2.279 pixels. There is one unusually large consecutive-camera jump and several temporal gaps. Select this largest verified train-only model for the initial splat and sealed flythrough test. Broader calibration alternatives require a separate training-only comparison. No test data read by the sparse pipeline.

Private prepare `af6dbee79b3580b3fb662d7d73b48f207c9f16922481e2b9639c82f0e42675a9`, sequential matches `ae417cc9666acb7d7435c7dfe83aee76f0dde963d498b2d2a7213b549949c97f`, recovered readback `0adfd16b72a05d3c223c926da4ea3e15a160278b2f62a1b4f5aac2a4429dfa62`, exhaustive `edaa8208d6c3fe01e45545371fe590534fa2d6393213e7845715fa4b5bedca57`, selected sparse model `dd503d56bc720b08d55c456da87dc889398c6bd5e381fc293d3d5f9b4fc258b0`. Media, frame digests, geometry, calibrated pose tables, database and local paths stay private.

## Phase outcomes

- **657 · REVIEWED · PARTIAL MAP.** Use the best verified train-only 79-camera component as the initial partial model and keep the separate flythrough out of matching and reconstruction.
