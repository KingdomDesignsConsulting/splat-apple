# Phase 169 packaging, installation and portability

**Qualified for local forward-only installation on the tested M4.** A separate forward-only wheel stages exactly the qualified host adapter, opt-in renderer and protected Fast source. It leaves existing extension setup files and legacy backend distribution unchanged. The audit verifies both installed renderer and protected source identity. This artifact is not a bundled general application or a public release.

Build status **PASS**. Installed worker available: yes. SHA-256 `6dd943074202abc85636001e29cb0d8c96e60ea34de625745bb7f1437b1c43de`. Build stages: build_forward_wheel, install_without_mlx3d, optional_dependency_missing. Outcome: completed. Fresh clean install exercises the optional dependency boundary and the installed GPU smoke gate where available. Legacy backend proofs come from the unchanged retained source-checkout audit.

The first installed worker stopped before rendering when the harness compared macOS's /var alias with the loader's resolved /private/var path. The retained failure log and corrected retry use the same wheel. The check still requires the installed module to resolve within the temporary installation and match the protected source digest.

The launcher accepts `SPLAT_CONDA_EXE`, `CONDA_EXE` or PATH and defaults to `splat_apple`. Optional real-scene staging uses `SPLAT_SCENE_ROOT`. Historical helper assumptions remain in historical data. The project checkout has no top-level distribution license file. Keep this artifact local and retain upstream notices. [Exact commands](RENDERER_QUALIFICATION_GUIDE.md).
