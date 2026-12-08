# Phase 268 degree-one appearance contract

The opt-in adapter folds coefficients in DC, negative Y, Z and negative X order into the camera-specific DC field. It computes the direction from the rigid camera center to each Gaussian and retains the training renderer's bounded RGB clamp. Geometry, tile planning, native compositing and the version-two SH0 codec remain untouched.

Three orientations of independent float64 reference data gave maximum absolute errors of 5.7e-08 for RGB, 3.15e-09 for position gradients through the view direction, and 1.29e-08 for coefficient VJPs. The clamp fixtures included upper and lower saturation. Zero higher-order coefficients matched the frozen SH0 renderer bitwise on two views. The integrated nonzero coefficient VJP was -0.000406453444, compared with independent central difference -0.000406453153. Child SH1 coefficients were exact and new Adam moments zero in the bounded transaction.

The original version-two checkpoint rejects the SH1-sized array. A separate, bounded codec is needed before recovery or deployment. The first worker failed due to incorrect unpacking of the MLX VJP primal sequence. The failed raw report and log remain local with SHA-256 04af1330111015d7a7122836d4e80066feeb6dd0534b0e213b58d1f369118d3d and 815a2764d0ed286057f0be703d079ae873e68580c85d7ed3673ec518c44af3ed. The corrected worker passed under the same admission policy.

[Worker audit](qualification_evidence/phase261_290/phase268-audit.json)
