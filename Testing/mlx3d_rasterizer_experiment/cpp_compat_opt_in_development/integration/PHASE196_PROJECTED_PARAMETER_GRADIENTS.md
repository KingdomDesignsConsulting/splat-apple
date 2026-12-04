# Phase 196 projected parameter gradients

| Group | Checks | Max absolute error | Max fraction of tolerance |
|---|---:|---:|---:|
| means2d | 12 | 4.973e-08 | 0.0007137 |
| conic | 12 | 6.509e-09 | 0.0004721 |
| opacity | 12 | 2.084e-08 | 0.002289 |
| rgb | 12 | 8.086e-08 | 0.007549 |
| background | 12 | 1.329e-07 | 0.001456 |
| directional | 14 | 1.405e-08 | 0.0006355 |

Projected covariance uses MLX inversion followed by native conic gradients. The 330-contributor fixture uses a directional check across all parameters and verifies color gradients beyond contributor 256. Tight-footprint, high-opacity, transparent and background cases passed. Higher-order SH remains outside the tested scope.
