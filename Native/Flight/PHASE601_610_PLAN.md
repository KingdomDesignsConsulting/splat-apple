# Phases 601–610 · Higher-resolution Flight

Preserve the qualified v0.6 controls and installed 0.65 RC1. Compare the signed higher-resolution variant against the same authenticated 350,000-splat Room and Kitchen models. Freeze camera paths before timing. Use a 1920 × 1080 drawable for the first qualification.

| Phase | Work |
|---|---|
| 601 | Verify baseline app, source, models and motion evidence. |
| 602 | Introduce an isolated 1080p mode and retain 720p and 360p. Verify native pixel dimensions and camera framing. |
| 603 | Compare footprint policies at 1080p under the original 48M projected rectangle budget. |
| 604 | Qualify signed offscreen 1080p render captures. Measure actual 30 FPS presentation when the display is available. |
| 605 | Install the verified private 1080p build in Build with exact signatures and asset pins. |
| 606 | Profile CPU projection and sorting. Test optimizations for byte-identical planner outputs. |
| 607 | Measure the 60 FPS stretch target separately. Keep per-frame timing, missed presentations and resource readings. |
| 608 | Render bounded 4K offscreen with checked texture strides and captures. |
| 609 | Assess detail, artifacts and timing at 4K against the same poses at lower resolution. |
| 610 | Record promotion decisions and update the handoff. |

Two signed moving-camera samples per scene are preferred for actual 1080p display. Measure 600 changing poses with separate presentation receipts and 150-frame windows. First target 30 actual displayed FPS, then 60. A 60 Hz display can be refresh-limited, so record the active presentation intervals and misses. Use the full elapsed window. A locked display can report zero presentations even when commands complete.

For 4K preserve 3840 × 2160 output and the same source field of view. GPU rendering costs are not proportional to output size when the footprint guard shrinks splats. Record the minimum footprint multiplier and compare authentic training targets at their available resolution. Qualify 4K output separately from interactive 4K. Keep holdouts sealed. Reuse the existing M4 GPU, OS and memory guards. One GPU worker at a time and at least five seconds between guarded runs for Triangle Splatting.
