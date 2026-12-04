# Phase 199 differentiable training integration

The source-only training entry point is mlx_gs.training.training_session.Session. Give it a five-field float32 parameter tree with one SH DC coefficient per channel, a manifest identity string, and fixed cameras and targets. Session.step completes the loss, native compositing VJP, MLX projection derivatives and Adam update. It checks finite outputs and restores the prior optimizer state if the step fails. The implementation uses a conservative interaction budget and retains the existing host scalar sizing for the discrete tile list.

Checkpoints restore parameters, Adam moments, learning rates, step and the caller-supplied identity. The test uses an indexed deterministic camera schedule without a mutable RNG. It verifies byte-exact stored tensor recovery, identity rejection and bounded numeric agreement on the next step. Checkpoint files and source images stay local. Higher-order SH, population edits, arbitrary samplers and production training are outside the qualification scope.

[Final integration evidence](qualification_evidence/phase191_200/audit200.json).
