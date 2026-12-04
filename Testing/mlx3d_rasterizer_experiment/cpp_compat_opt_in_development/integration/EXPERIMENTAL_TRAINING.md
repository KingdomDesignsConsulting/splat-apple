# Experimental M4 training

The source-only experiment uses the existing MLX projection and Adam with a first-order Metal compositing VJP. It accepts a fixed-population float32 parameter tree with means, log-scales, wxyz quaternions, opacity logits, and SH degree zero. Use fixed cameras and finite RGB targets from the source checkout. The physical qualification envelope is the Mac mini M4, 16 Gaussians at 32×32 and 64 at 48×36.

Use the existing pinned Conda runtime and the training qualification launcher. The qualification wheel remains forward-only. The training primitive JIT-compiles its Metal code inside MLX and uses no separately installed legacy extension.

~~~sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase191_200.sh" 195 --attest-m4 --out gradients_NEW.json
bash "$B/run_phase191_200.sh" 200 --attest-m4 --out training_NEW.json
~~~

The explicit library entry point is `mlx_gs.training.training_session.Session`. Initialize it with the parameter tree and a stable caller-owned identity for the data and run configuration. `step(target, camera)` returns synchronized loss, image, and gradients. `save(path)` creates a new checkpoint. `Session.load(path, identity)` restores parameters, Adam moments, and step. To resume the qualified deterministic schedule, choose the next view using the restored step counter.

The bounded tests covered numerically equivalent next steps after checkpoint restore. Population changes, higher SH degrees, camera optimization, and production reconstruction remain outside scope. [Training qualification](PHASE200_FINAL_TRAINING_QUALIFICATION.md).
