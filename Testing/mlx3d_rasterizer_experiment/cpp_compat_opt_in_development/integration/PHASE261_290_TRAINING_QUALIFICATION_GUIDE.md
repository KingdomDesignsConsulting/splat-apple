# Adaptive training qualification guide

Run from the experimental checkout root on the qualified Apple Silicon M4. Activate the pinned `splat_apple` Conda environment with the configured Conda executable. Set `SPLAT_SCENE_ROOT` if the repository's standard asset discovery cannot find the shared scene inputs. No datasets or checkpoints need to be copied into the checkout.

The supervisor installs hash-verified dependencies in a disposable worker environment, takes the machine-wide lease, requires two GPU readings at or below 35% at least two seconds apart, and verifies at least 20% free system memory before every worker. It checks legacy workers, settles for four seconds between workers, and rejects source, fixture, and dependency mismatches. Do not bypass the supervisor with `--worker`. Use new output names for new runs.

```sh
b=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
out=results/phase261-290
python "$b/run_phase271_sh1_reconstruction.py" --attest-m4 --stage 287 --out "$out/phase287-new.json"
python "$b/run_phase276_extended_scale.py" --attest-m4 --stage 276 --out "$out/phase276-new.json"
python "$b/run_phase276_extended_scale.py" --attest-m4 --stage 288 --out "$out/phase288-new.json"
python "$b/run_phase259_practical_install.py" --attest-m4 --out "$out/phase289-install-new.json"
python3 "$b/audit_phase261_training.py" "$out/phase287-new.json" "$out/phase287-audit-new.json"
python3 "$b/analyze_phase287_appearance.py" "$out/phase287-audit-new.json"
```

After a failed or interrupted campaign, retain its report and logs. Pass its `<report-stem>_artifacts` directory with `--resume-from` and provide a new `--out`. The supervisor reuses only verified worker receipts with an identical manifest. If a source or dependency changed, use a separate campaign with a new identity. Observe each numerical failure even when a later attempt succeeds.

## Training and checkpoint API

The opt-in SH0 reference is `mlx_gs.training.practical_session.PracticalSession`. Use a matching `PopulationPolicy`, ordered training-view indices, seed and a dataset fingerprint covering initialization, inputs and cameras. `next_view()` returns the sampler's current view and `step(target, camera)` advances it. `save(path)` publishes a new version-two checkpoint. `PracticalSession.load(path, identity)` checks the original identity and restores parameters, Adam state, IDs, lineage, selection statistics, sampler and RNG state. Keep the matching evaluation protocol, backend dependencies and input assets with the private checkpoint.

The experimental SH1 path requires `[N,4,3]` float32 coefficients ordered DC, negative Y, Z and negative X. `training.sh1_appearance.render_sh1` folds those coefficients into view-dependent DC for the bounded renderer. The experiment runner binds it within isolated workers. Its `training.sh1_checkpoint.save` and `load` use a checksummed private sidecar envelope over v2 DC contents, with an 8,192-row and 8 MiB limit. Degree switching and application interoperability are outside this contract.

Permanent redacted receipts and SHA-256 records belong in GitHub. Original command logs, checkpoints, wheel files and restricted inputs remain in local ignored storage. Keep failed evidence and preserve exact inputs for replay. [Phase 260 guide](PRACTICAL_TRAINING_QUALIFICATION_GUIDE.md) · [Workspace policy](https://github.com/KingdomDesignsConsulting/splat-apple/blob/706efec3c5b2c4428eaeae76227b32654063ac13/docs/LOCAL_WORKSPACE.md)
