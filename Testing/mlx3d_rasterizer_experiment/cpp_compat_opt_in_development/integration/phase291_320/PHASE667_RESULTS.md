# Phase 667 · Living Room flythrough camera matching

Phase 667 exhaustively matched each of the 12 established train-only query cameras to the other 249 eligible original-camera references in the frozen expanded map. Retrieval chose an anchor using repeat-match support and up to 12 covisible references from the same correspondence votes. Each kept 2D-to-3D match required support from two distinct references. The existing localization thresholds and independent checks against the known training poses remained in force. The query itself was excluded from retrieval.

Seven of the 12 controls met the fit and sanity checks. Their exact-track precision ranged from 96.43% to 99.51%. Maximum rotation error was 0.048 degrees, and maximum center error was 0.0152% of the training-camera extent. One of the five rejected controls had 59 inliers with a 4.58-pixel 95th-percentile reprojection error against the 4-pixel limit. Another had acceptable reprojection error and fell three inliers short of the 50-inlier minimum. The gate requires at least eight accepted poses and valid sanity checks on all accepted poses.

The CPU-only validation completed in 26.1 seconds. The archived report SHA-256 is `296d1da10ab5888dc1cbe32ea949756f258f53531b8457b5f6f767480c34668b`. No flythrough frames entered this run. Improve independent geometric match support and validate on train-only controls before opening the fixed 24-frame evaluation.

## Phase outcomes

- **667 · INCOMPLETE · EVALUATION PREFLIGHT.** All-camera reference retrieval improved fixed train-control acceptance from 2 to 7 of 12. Every accepted pose cleared the exact-track and geometry checks. This fell one short of the predeclared 8/12 gate. The separate flythrough stayed sealed and no image scores were produced.
