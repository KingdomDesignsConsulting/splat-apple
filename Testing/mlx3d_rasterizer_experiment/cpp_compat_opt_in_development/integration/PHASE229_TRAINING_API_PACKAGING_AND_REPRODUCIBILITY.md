# Phase 229 training API, packaging and reproducibility

Built and installed the deterministic private `splat_apple_adaptive_training-0.1.0.dev229-py3-none-macosx_14_0_arm64.whl` from the validated source. SHA-256 `f113b81f69ab84d97505ffebb9c4a84d0f4434a2cdd033aa82ee3440215ec102`. The package contains the 16 training source modules and the embedded Metal forward and VJP sources. The qualification captured hashes for every installed module, a passing dependency check and a verified installed import path. Python without dependencies raised the expected `ModuleNotFoundError`. The forward compatibility and legacy package modules stayed outside the installed training smoke process.

The installed 31×29 workload compared exact RGB and all five numerical gradients to the frozen native renderer. It trained one step at loss 0.322269, restored parameters and both Adam moments exactly and observed 0.70 MiB MLX peak.

| Parameter group | Installed maximum absolute gradient delta |
| --- | --- |
| means | 1.118e-08 |
| scales | 1.630e-09 |
| quaternions | 0.000e+00 |
| opacities | 8.586e-10 |
| sh_coeffs | 3.874e-10 |

Qualification used Python 3.13.15, MLX and MLX-Metal 0.32.4, NumPy 2.4.2, Pillow 13.0.0, tqdm 4.70.1 and verified MLX3D 0.3.0 wheels. The latter three support the scene and baseline worker environment. The private training wheel declares only MLX, MLX-Metal and NumPy. For build and verification use a dedicated venv. The established forward wheel retains separate package identity and qualification.

[Installed qualification](qualification_evidence/phase201_230/phase229_install_1_audited.json) · [API](ADAPTIVE_TRAINING_API.md) · [Build and audit instructions](ADAPTIVE_TRAINING_QUALIFICATION_GUIDE.md)
