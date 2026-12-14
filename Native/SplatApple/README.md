# Splat Apple for macOS

This experimental M4 checkpoint viewer consumes a private, authenticated library. It is a local research tool. No model, preview, raw image, test output or Python environment ships with the source.

## Trust boundary

The producer reads the archived Phase 394 installed renderer controls, with the Phase 436 authentication chain. It writes a new directory containing two SPLATGS2 checkpoints, eight training-camera PNGs and a deterministic catalog. Case indices follow Phase 394. The selected first control is Room case 0, train-0138, 384 × 256, step 241. Its canonical camera descriptor hashes to `ec2704da71e8cbc6aa1638115a15b74242cdd00335e24be7307696ca356de8bf`. The older, differently serialized Phase 390 descriptor must not replace it.

The Swift reader pins the catalog digest in source and accepts only the matching checkpoint and frame bytes. A successful preview authenticates a recorded output of the corrected renderer. Viewing these records makes no new inference about rendering performance, held-out views or model quality.

The application is separate from the dev414 package and the Phase 390 renderer. Keep the original evidence immutable. Never distribute the adjacent Library folder.
