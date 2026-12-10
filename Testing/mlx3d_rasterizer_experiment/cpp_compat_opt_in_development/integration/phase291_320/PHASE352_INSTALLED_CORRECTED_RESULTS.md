# Installed corrected trainer and preview on Apple M4

The private 0.3.0.dev352 package reproduced the corrected Phase 345 workflow in two fresh M4 command processes. Each used the offline-installed source from an empty working directory. The loaded file hashes identified 24 project modules in the training command and 16 in the preview command, including the corrected planner in both and the corrected trainer in the training command.

| Corrected installed command | Exact output | Wall time | Peak process RSS |
| --- | --- | ---: | ---: |
| Kitchen 640 × 480 continuation | Step 119 to 121 reproduced the step-120 edit and all 19 endpoint tensors, full checkpoint bytes, preview descriptor and frame hash. | 2.229 s | 95,830,016 bytes |
| Synthetic spill preview 32 × 16 | Matched the 128 interactions, frame hash, PNG bytes and decoded RGB. | 1.418 s | 62,210,048 bytes |

The training-loop timer recorded 0.211 s for the two updates. The step-120 edit cloned 53, split 75 and pruned 128, leaving 4,096 live Gaussians. The authenticated training inputs and synthetic fixture opened no original source, development or final images. All four GPU admission readings were 0% under the shared 15% ceiling.

The two offline builds matched at SHA-256 `87906399f1f57a2a813e813f233cfa506bbf1a20685ddde38e64f50269337706`. The package contains 25 pinned project modules. All 46 isolated CPU tests passed. The wheel resolved on the qualified macOS 26 arm64 and CPython 3.13 target. Resolution rejected macOS 14 arm64, macOS 26 x86_64 and CPython 3.12. The two backend-identity mismatch checks and the false resume hash check returned the expected errors on CPU.

This private qualification covers the corrected checkpoint continuation and rendering paths on the measured M4 and package environment. The physical supervisor receipt SHA-256 is `176ecb704f921966aa5b8d9dceaf23e07731dcf508db746785ee648b97656c89`. [Frozen contract](PHASE352_INSTALLED_CORRECTED_CONTRACT.md) · [Offline CPU receipt](phase352_installed_cpu_receipt.json) · [Physical readback](phase352_installed_m4_readback.json)
