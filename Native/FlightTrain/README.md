# Bounded Metal training fixture

The first checkpoint is after update five. Cold recovery resumes at sample six, at the start of a new accumulation batch. The fixture comprises twelve Gaussians, a synthetic 64 × 36 RGB target and a single fixed camera. It exercises positive and rejected depth, equal-depth order, an edge tile, occlusion, projection, weight and curvature accumulation, and color, opacity and covariance-scale updates. It tests the CPU learner's update rules. Position and depth order are fixed. The footprint derivative holds the 0.3 pixel variance bias fixed.

From the experiment checkout run the existing splat_apple Python with -B.

```sh
python -B Native/FlightTrain/qualify.py --cpu --out NEW_PREFLIGHT_DIRECTORY
python -B Native/FlightTrain/qualify.py --preflight PREFLIGHT/receipt.json --pin REVIEWED_SHA256 --attest-m4 --out NEW_RESULTS_DIRECTORY
```

Use the first command to verify source pins, the float64 reference and float32 emulation, compile the arm64 host and reject malformed inputs. Independently review the resulting receipt. Run the second command only in the guarded M4 queue. It launches full A, prefix, cold suffix and full B in separate processes with at least five seconds between leases. It preserves zero-work contention attempts and permits one fresh attempt after a quiet interval. Trace validation covers image, support, cumulative gradients and parameters. The phase records full replay and restart separately from the numeric tolerances against CPU. No scene photographs are used.
