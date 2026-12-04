# Phase 197 3d gaussian parameter gradients

| Group | Checks | Max absolute error | Max fraction of tolerance |
|---|---:|---:|---:|
| means | 4 | 1.199e-07 | 0.001009 |
| scales | 4 | 1.093e-08 | 0.000249 |
| quaternions | 4 | 2.313e-08 | 0.0005106 |
| opacities | 4 | 9.349e-09 | 0.001089 |
| sh_coeffs | 4 | 2.155e-08 | 0.001586 |

Two camera orientations per seed exercised perspective effects and rotated anisotropic and isotropic covariances. All five groups matched float64 finite differences. The out-of-view row had exact zero gradients. Projection, covariance construction, quaternion normalization, log-scale, sigmoid and SH DC remain MLX operations.
