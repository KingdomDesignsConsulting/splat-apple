# Phase 276 — Recoverable 50,000-Gaussian training

Two independent M4 workers trained 50,000 starting Gaussians for 160 steps at 512×512 with the frozen objective and original dynamic population operations. Both used the synthetic footprint-0.014 fixture. The final populations were 50,120 and 50,122. Warm ordinary medians were 67.63 and 67.70 ms. Total elapsed was 11.177 and 11.170 s including controlled recovery diagnostics.

Four restores reproduced stored tensors exactly and next rendered RGB bitwise. Largest numerical next-state difference was 4.769e-7. Checkpoints were 9.607–9.620 MB, saving in 9.2–11.9 ms and loading in 5.25–5.42 ms. Peak MLX was 318.10 MiB for both workers. The sampled final fourth camera generated 190,667–190,747 interactions and peak tile occupancy of 1,047–1,049. This is one sampled camera, with the two-million cap applied by the runtime throughout each run. Maximum admitted GPU was 8%, minimum free system memory 73%. [Verified audit](qualification_evidence/phase261_290/phase276-audit.json)

## Phase 280 review

The strongest dynamic runtime still uses SH0 with the frozen objective. The 50,000-point case extends the measured recoverable envelope for a bounded synthetic scene. Large real-scene reconstruction and long-duration 50,000-point stability remain unqualified. Favor duration and multiple restores at the measured 25,000-point setting before increasing population or resolution. Projection and loss remain the largest measured diagnostic stages in the earlier 25,000-point profile. A native renderer or precision change requires a focused diagnostic and a matched full-step comparison before acceptance.
