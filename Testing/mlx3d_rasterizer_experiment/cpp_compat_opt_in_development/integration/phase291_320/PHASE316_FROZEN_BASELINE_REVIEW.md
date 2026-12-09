# Phase 316 frozen baseline review

The selected practical SH0 trainer is 4012b42e9bd541912d6ee9121d61cfae355e563e. Keep the Phase 230 objective, original population policy and filename-order Bonsai control. Independently compared the working tree at 70b52587f5b12baef64e610adb89a8aeed08f544 with all 13 tracked training files from the selected source. Every file matched. The three subsequent training files implement optional cached-target loss, SH1 appearance and its checkpoint format. The four regression test files below also matched their Phase 260 versions.

| Contract | Fresh CPU result |
|---|---|
| NumPy reference math | Three passed. One-pixel arbitrary RGB upstream derivative, long overlap/termination, covariance and quaternion-sign equivalence. |
| Population remapping | Three passed. Stable survivor IDs/moments, zero child moments, invalid edits leave inputs intact, and empty edits preserve ordering. |
| Portable checkpoint codec | Three passed. 50,000-row complete round-trip and atomic no-overwrite, malformed/corrupted inputs, tensor and lineage constraints. |
| Actual MLX population session | Two intended tests unavailable. Importing MLX tried to discover Metal before the test could select its CPU device. Neither live object rollback nor next-edit exactness received a fresh PASS. |

The combined invocation produced nine passing cases and one test-module import error. The explicit NumPy-only subset then passed all nine in 0.058 seconds. These are nine distinct cases. The historical Phase 256 source and Phase 259 installed-wheel receipts reported exact rollback. Their audited receipt SHA-256s are b8b0baa4adf3a3ca8612931a4a39c2f5127a6a76734a436e88bd2f05eff280d2 and 8016e847a0bd02e640cec96531aa24c5e96fe3e72552e5f015fe2c96bb45bb84. Both are retained under ../qualification_evidence/phase231_260/. The fresh NumPy tests do not establish equivalence of native backward accumulation.

The retained M4 forward result remains scoped to the selected Phase 155 renderer c9e7c1aaa024260b423a4203ffbaf91d90d3294d. Recomputed the native runtime, adapter and Fast source hashes. They matched 313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd, 2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e and 56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710. This review ran zero physical workers. Phase 295's three tested seeds passed the stored-state, next-RGB and numerical continuation checks. Phase 296's shuffled seed 20404 failed continuation and Phase 287's original quaternion violation remains part of the baseline record. General resume determinism, final-view quality and deployment remain unqualified by this review.

## Reproduction

From the active checkout with the splat_apple Python interpreter on PATH, execute the following in a POSIX shell.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
git diff --exit-code 4012b42 -- $(git ls-tree -r --name-only 4012b42 mlx_gs/training)
git diff --exit-code 4012b42 HEAD -- tests/test_gradient_reference.py "$d/test_population_remap.py" "$d/test_practical_checkpoint.py" "$d/test_practical_population_cpu.py"
shasum -a 256 mlx_gs/renderer/experimental_m4.py mlx_gs/renderer/mlx3d_cpp_compat.py "$d/mlx3d/splatting/fast.py"
PYTHONPATH="$PWD" python -m unittest -v tests.test_gradient_reference "$d/test_population_remap.py" "$d/test_practical_checkpoint.py" "$d/test_practical_population_cpu.py"
PYTHONPATH="$PWD" python -m unittest -v tests.test_gradient_reference "$d/test_population_remap.py" "$d/test_practical_checkpoint.py"
```
