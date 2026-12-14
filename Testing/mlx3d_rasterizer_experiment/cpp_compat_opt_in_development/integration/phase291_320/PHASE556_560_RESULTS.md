# Phases 556–560 · Bounded footprint taper

The original footage recorded minimum rectangle scale 0.5494 in Room and 0.6194 in Kitchen at 720p. The renderer abruptly stopped contributions at the reduced rectangle, even when the Gaussian was still visible there. The candidate derives axis bounds from the existing 1/255 alpha threshold and eases the outer 12% as the cut approaches. It retains the 128-pixel maximum half-span, 48M area limit, stable depth ordering and the same models. The 12% fade is an experiment setting. It can reduce coverage and requires asset-specific review.

The independent CPU oracle retained 2,286 supported samples, tested ties with 400,000 inputs and stayed within 47,999,996 conservative projected pixels. On a deliberately clipped splat the analytical discontinuity went from 0.186897 to zero. This probe does not identify every rectangular artifact. Receipt SHA-256 e24ccb897e04abf2cce4e18e19460bde2d579a67b4b8369a0b978179d8a4c09c.

Four arm64 app variants built in private staging with identical model and pose pins. All signatures and clean library recovery checks passed their six negative fixtures. Nine CPU preflights passed. Independent inventory fingerprint 3f9a07219002c24334d710feb06caf842c9fcdda6801cd2f4f9cb22d16e661df. The first native synthetic attempt closed after 12 samples without launching. Its fresh retry passed with maximum synthetic RGB error 1 and mean 0.002749 byte units. Receipt SHA-256 33afda390340aa8f6302c485f854a53b650d6f6e906d0cc639f74f7e1906cf19.

## Wide path on M4

All four signed workers completed 180 measured draws and 12 warmups at 1280 × 720. Both arms used identical poses, scene files and capture schedules. Room ran control then candidate, Kitchen candidate then control. Each worker closed before the five-second yield. Draw timing ends at GPU completion and excludes presentation and exports.

| Scene | Arm | Draw FPS | p95 ms | p99 ms | Worst ms | Min extent scale |
|---|---|---:|---:|---:|---:|---:|
| kitchen | candidate | 117.97 | 10.162 | 10.673 | 10.871 | 0.6272 |
| room | candidate | 123.45 | 10.006 | 12.868 | 13.169 | 0.5724 |
| kitchen | control | 162.28 | 7.353 | 8.670 | 17.041 | 0.5634 |
| room | control | 158.66 | 7.536 | 7.891 | 10.013 | 0.5425 |

Peak allocation 41,369,600 bytes, RSS 124,223,488 bytes and projected area 47,999,997. Match training images after two-by-two averaging to 640 × 360. Four PSNR deltas were −0.256 and −0.126 dB in Room, −0.060 and −0.153 dB in Kitchen. SSIM fell on all four. Across 24 center crops, adjacent-frame MAE rose from 0.09733 to 0.10079 for Room and 0.11293 to 0.11401 for Kitchen. This statistic includes motion and occlusion changes. The semi-transparent rectangles around Room furniture visibly softened. Glass blur, Kitchen speckling and gaps remain.

Retain the existing viewer and keep the candidate experimental. Isolate taper and tighter bounds in a follow-up at equal projected work. Legacy variants passed CPU checks. Native paired runs covered the wider path. The legacy runs were deferred to yield the GPU for 565. Wide comparison receipt SHA-256 184bbb072be9e77042968a508eed1b11600dbe12e4fc166e8deccc7faffdb271.

Generate paired apps with [clip.py](../../../../../Native/Flight/clip.py), the reviewed 765 report and fresh directories. Use guard.py for preflight and guarded bench at width 1280. Authenticate the receipts against the reviewed build and CPU preflights and compare by route with [compare560.py](../../../../../Native/Flight/compare560.py).

## Decisions

- 556 · PASS. Verified a hard boundary when projected rectangles are shortened.
- 557 · PASS · EXPERIMENT. Implemented continuous taper on shortened support.
- 558 · PASS · EXPERIMENT. Used opacity-aware conservative bounds and retained work caps.
- 559 · PASS. Independent geometry and order oracle passed. Guarded M4 synthetic error was within one RGB code value.
- 560 · REVIEWED · RETAIN CONTROL. Visible seam reduction with small score losses and slower draws. Keep experimental.
