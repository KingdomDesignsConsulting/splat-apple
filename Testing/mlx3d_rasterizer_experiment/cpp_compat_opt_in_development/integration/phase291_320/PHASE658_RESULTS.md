# Phase 658 · Separate Living Room test preparation

Prepare a separate test role from the user-supplied Living Room flythrough. Freeze 24 source frame indices using evenly spaced midpoint quantiles before inspecting image content. Convert to 3840 × 2160 SDR JPEGs using the same HDR conversion as the training-photo extraction. All 24 JPEG hashes are unique and disjoint from the 286 training photos. Preserve the source video and the extracted test frames privately. No training read, descriptor match to training, map update, pose fitting or renderer work occurred in this intake phase.

The Living Room reconstruction may use only the 286 training JPEGs. After the training sparse map freezes, localize held-out frames against its existing 3D observations and report failures separately. Do not add images, change intrinsics or optimize the training map during evaluation.

Private receipt afa5339c36c6f56357a4d2f6ab9ea1f72b2e7b8b356a479e96b705c117193be7. Input material, absolute paths, photo identifiers, frame hashes and location data stay local.

## Phase outcomes

- **658 · PASS · HOLDOUT PREPARATION.** Freeze 24 independent time samples from the separate flythrough with no training overlap or evaluation-driven selection.
