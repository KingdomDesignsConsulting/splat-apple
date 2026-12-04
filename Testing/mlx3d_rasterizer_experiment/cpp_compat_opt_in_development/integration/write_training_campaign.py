"""Render the ten training dispositions from their frozen raw and audit evidence."""
import argparse
import json
from pathlib import Path
from statistics import median


NAMES = {
    191:"TRAINING_ARCHITECTURE_AUDIT",192:"TRAINING_PERFORMANCE_BASELINES",
    193:"DIFFERENTIABLE_RENDERING_MATHEMATICAL_CONTRACT",194:"GRADIENT_REFERENCE_QUALIFICATION",
    195:"NATIVE_BACKWARD_COMPOSITING",196:"PROJECTED_PARAMETER_GRADIENTS",
    197:"3D_GAUSSIAN_PARAMETER_GRADIENTS",198:"GPU_RESIDENT_OPTIMIZER_AND_UPDATES",
    199:"DIFFERENTIABLE_TRAINING_INTEGRATION",200:"FINAL_TRAINING_QUALIFICATION",
}


def read(folder,name):
    return json.loads((folder/name).read_text())


def write(path,title,body):
    with path.open("x") as handle:
        handle.write(f"# {title}\n\n{body.strip()}\n")


def rows_for(data, stage, key, labels):
    rows=[]
    for label in labels:
        tests=[g[key][label] for v in data["matrix"] for g in v["results"][stage] if label in g[key]]
        rows.append(f"| {label} | {len(tests)} | {max(t['max_abs'] for t in tests):.4g} | "
                    f"{max(t['max_scaled'] for t in tests):.4g} |")
    return "\n".join(rows)


def build(base):
    evidence=base/"qualification_evidence/phase191_200"
    raw=read(evidence,"phase192_training_1.json")
    baseline=read(evidence,"audit192.json")
    gradient=read(evidence,"audit195.json")
    end=read(evidence,"audit200.json")
    latest=next(f for f in evidence.glob("phase200_training_*.json")
                if read(evidence,f.name)["status"]=="PASS")
    trainraw=read(evidence,latest.name)
    docs={}
    docs[191]="""
The training entry points are train_mlx.py and train_torch.py. The MLX CLI reads COLMAP cameras and source images through mlx_gs.io.colmap, reuses the Torch-side raw reader, builds Gaussians, and applies separate MLX Adam instances to the five parameter arrays. The CLI chooses a training camera with Python random, synchronizes the iteration, exports progress RGB and writes a final PLY. PLY contains scene fields without Adam moments, step, or sampler state. This trainer uses a fixed population.

~~~text
COLMAP + images -> parameter tree and fixed cameras -> MLX projection
 -> discrete tile expansion and depth ordering -> rasterized RGB
 -> L1 + DSSIM -> image cotangent -> compositing VJP -> MLX projection VJP
 -> means, log-scales, wxyz quaternions, opacity logits, SH DC -> MLX Adam
~~~

| Backend | Gradient and data movement |
|---|---|
| MLX Python | Standard autodiff through projection and compositing; host scalar sizing, NumPy tile-boundary search, and a 1,024-contributor tile cap. |
| Legacy MLX cpp | Native Metal forward and backward through a NumPy bridge and synchronized Metal command buffers. It returns projected means, four conic entries, activated opacity and RGB gradients. The backward stores at most 256 contributors. Forward excludes the contributor that crosses the stop threshold; backward records it first. Background cotangent is absent. |
| Torch Python | Torch autograd with MPS preference; detaches membership and sorting. |
| Torch cpp and MPS wrappers | Native backward source exists and is separate from the MLX backend. The caller had Torch 2.10.0, but no installed native extension was identified. The campaign uses a matched MLX comparison because training equations and Adam defaults vary between frameworks. |
| Qualified cpp-compatible forward and Phase 155 | Forward-only qualification. Host validation, discrete scheduling, state mutation and native kernels do not specify a training VJP. |

The legacy MLX extension builds from the existing Objective-C++ source with Nanobind 2.11.0. The historical README training numbers did call backward and optimizer code, but the benchmark hardcodes a private dataset path, initializes each framework independently, and the MLX timed boundary only explicitly evaluates loss and the means array. Treat the reported ratios as historical rather than equivalent current training-step measurements.

The verified physical host was Mac16,10 with 24 GiB and macOS 26.7.3. The caller used Python 3.13.15. The qualification workers used pinned MLX/MLX-Metal 0.32.4, MLX3D 0.3.0, NumPy 2.4.2, Pillow 13.0.0 and tqdm 4.70.1. The accepted experimental design keeps projection and Adam in MLX and replaces only the native compositing primitive and VJP.
"""
    table=["| Seed | First complete ms | Warm median ms | it/s | Loss first → last | Held-out PSNR initial → final | Peak MiB |",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    probes=[]
    for r,w in zip(baseline["matrix"],raw["workers"]):
        p=w["result"]
        steps=p["steps"]
        table.append(f"| {r['seed']} | {r['first_ms']:.2f} | {r['warm_ms']:.2f} | {r['iterations_per_second']:.1f} | "
                     f"{steps[0]['loss']:.5f} → {steps[-1]['loss']:.5f} | {r['heldout_psnr'][0]:.2f} → "
                     f"{r['heldout_psnr'][1]:.2f} | {r['peak']/2**20:.2f} |")
        probes.append({k:round(median(x[k] for x in p["stage_probes"]),3) for k in p["stage_probes"][0]})
    docs[192]=("\n".join(table)+f"""

Two fresh admitted workers used the existing Python MLX trainer on 16 Gaussians and 32×32 images. Each completed 12 cyclic steps on three cameras and evaluated a fourth held-out view. Initial arrays, cameras and target images are checksum-bound. Complete step timing includes synchronized parameters, Adam state, image, loss, PSNR and gradient norms.

Separate warmed diagnostic medians in milliseconds, ordered by seed, are {probes}. The VJP probe regenerates its forward pass. The loss probe includes the image cotangent. Dataset-loading and checkpoint costs are measured separately in Phase 200 on the matched integration workloads. No cross-framework speed ratio is inferred.

[Baseline evidence](qualification_evidence/phase191_200/audit192.json).
""")
    docs[193]="""
For the training path, the primitive samples integer pixel coordinates. For each locally fixed tile-ordered contributor, d = pixel − mean, p = −dᵀQd/2, v = exp(p), and a = 1 − exp(−v o), where o is activated opacity. The native forward skips positive power and alpha below 1/255. A contributor whose updated transmittance would fall below 10⁻⁴ is excluded together with the remaining contributors. RGB is the sum of prefix-transmittance weighted colors plus final transmittance times background.

Let Tᵢ be transmittance before contributor i, Sᵢ the normalized color of its suffix including background, and u the arbitrary upstream RGB cotangent. The derivatives are ∂L/∂aᵢ = Tᵢ ⟨u,cᵢ−Sᵢ⟩, ∂L/∂cᵢ = Tᵢaᵢu, and ∂L/∂background = Tfinal u. Multiply ∂L/∂a by (1−a)v for activated opacity, and by (1−a)ov for power. The mean derivative of power is sym(Q)d; the conic derivative is −ddᵀ/2. Reverse traversal reconstructs prefix transmittance by dividing by 1−a and advances the suffix by S ← ac+(1−a)S. Accepted contributors have transmittance above the cutoff.

Opacity logits use sigmoid and its derivative o(1−o). Color uses DC SH coefficient × 0.28209479177387814 + 0.5 with clipping and the interior linear derivative. The retained MLX graph differentiates perspective position, the position-dependent projection Jacobian, projected covariance including the 0.3 diagonal term, and conic inversion. World covariance is R diag(exp(2s)) Rᵀ. Quaternion normalization uses q/sqrt(qᵀq+10⁻¹²) in wxyz order. Its Jacobian is I/n − qqᵀ/n³. Covariance and rendering are invariant under sign reversal of q.

Membership, depth ordering, radius rounding, visibility, color clamp edges, alpha cutoff and termination are piecewise decisions. The tested derivative fixes the locally selected branch. Fixed cameras, SH degree zero, float32, first-order VJPs and bounded tile lists define the supported scope. Higher-order SH, camera optimization, higher-order differentiation and singular-branch gradients are outside it.

The predeclared error rule was |candidate − reference| ≤ atol + rtol × |reference|. Projected means, conics, activated opacity, RGB and background used absolute terms (3,5,4,3,4)×10⁻⁶ and relative terms (9,9,6,4,4)×10⁻⁴. The 3D means, log-scales, quaternions, opacity logits and SH DC used absolute terms (30,10,9,6,5)×10⁻⁶ and relative terms (20,20,30,8,6)×10⁻⁴. Float64 finite differences used 2×10⁻⁵, with 10⁻⁴ as the projected stability cross-check and 2×10⁻⁴ for directional probes. Fixtures avoid finite-difference crossings of branch boundaries.
"""
    docs[194]="""
The independent NumPy float64 oracle uses a scalar per-pixel blend and explicit covariance-factor projection and inversion. It does not call the candidate or reuse its backward formula. The CPU suite passed three tests spanning a closed-form one-pixel derivative, long overlap and early termination, and quaternion sign equivalence with positive projected covariance.

The physical run used two deterministic seeds, arbitrary signed RGB cotangents with a masked element, two finite-difference scales on elementwise projected tests, and an independent directional finite difference. Its projected fixtures cover one pixel, overlapping multi-pixel tiles, empty membership, subthreshold opacity, near-opaque early termination, 330 contributors, and a tight anisotropic footprint. Separate rotated-camera fixtures check all 3D groups and a rejected center's zero derivative.

[Verified gradient evidence](qualification_evidence/phase191_200/audit195.json).
"""
    gradient_cases=[case for row in gradient["matrix"] for case in row["results"]["projected"]]
    overlap=[case for case in gradient_cases if case["case"]=="overlap"]
    warmed=[median(t[i] for case in overlap for t in case["timings_ms"][1:]) for i in (0,1)]
    docs[195]=f"""
The MLX custom VJP invokes a per-pixel Metal kernel. Backward recomputes the accepted contributor prefix and reverses it with reconstructed transmittance and a running suffix. It uses atomic float additions for cross-pixel reduction. This avoids a per-pixel tape and preserves gradients beyond the legacy 256-entry storage ceiling. The experiment retains the original training projection and tile ordering. Background is differentiated in the primitive.

Both corrected workers passed {len(gradient_cases)} projected cases. Maximum RGB difference from the float64 training oracle was {max(c["rgb_max_abs"] for c in gradient_cases):.5g}. The first attempt failed at shader compilation because small MLX arguments used the constant address space. A templated helper fixed the address-space mismatch. Both the failed source and command log are retained. The numerical contract stayed fixed.

For the multi-pixel overlap fixture, the warmed median was {warmed[0]:.3f} ms for forward and {warmed[1]:.3f} ms for forward plus VJP. The latter includes recomputation. Atomic accumulation is qualified numerically and can reorder sums. The raw evidence records the timings for every case and all four repetitions.
"""
    headers="| Group | Checks | Max absolute error | Max fraction of tolerance |\n|---|---:|---:|---:|\n"
    docs[196]=(headers+rows_for(gradient,"projected","errors",("means2d","conic","opacity","rgb","background","directional"))+
        "\n\nProjected covariance uses MLX inversion followed by native conic gradients. The 330-contributor fixture uses a directional check across all parameters and verifies color gradients beyond contributor 256. Tight-footprint, high-opacity, transparent and background cases passed. Higher-order SH remains outside the tested scope.")
    docs[197]=(headers+rows_for(gradient,"scene","groups",("means","scales","quaternions","opacities","sh_coeffs"))+
        "\n\nTwo camera orientations per seed exercised perspective effects and rotated anisotropic and isotropic covariances. All five groups matched float64 finite differences. The out-of-view row had exact zero gradients. Projection, covariance construction, quaternion normalization, log-scale, sigmoid and SH DC remain MLX operations.")
    opt=next(r["result"] for r in end["matrix"] if r["job"]["kind"]=="optimizer")
    docs[198]=("| Population | Existing Adam warmed ms | Grouped compiled warmed ms | Maximum state/parameter absolute delta |\n"
        "|---:|---:|---:|---:|\n"+"\n".join(
        f"| {row['population']} | {median(row['clocks_ms'][0][1:]):.4f} | {median(row['clocks_ms'][1][1:]):.4f} | {row['max_abs']:.4g} |"
        for row in opt)+"""

The test preserves the pinned Adam equations and disabled bias correction. Parameters and float32 moments remain in MLX. The grouped compiled update is a numerically qualified microbenchmark and remains outside the training session because its isolated timing does not qualify a whole-step substitution. The current trainer has no population management, and the experiment deliberately uses a fixed population.
""")
    docs[199]="""
The source-only training entry point is mlx_gs.training.training_session.Session. Give it a five-field float32 parameter tree with one SH DC coefficient per channel, a manifest identity string, and fixed cameras and targets. Session.step completes the loss, native compositing VJP, MLX projection derivatives and Adam update. It checks finite outputs and restores the prior optimizer state if the step fails. The implementation uses a conservative interaction budget and retains the existing host scalar sizing for the discrete tile list.

Checkpoints restore parameters, Adam moments, learning rates, step and the caller-supplied identity. The test uses an indexed deterministic camera schedule without a mutable RNG. It verifies byte-exact stored tensor recovery, identity rejection and bounded numeric agreement on the next step. Checkpoint files and source images stay local. Higher-order SH, population edits, arbitrary samplers and production training are outside the qualification scope.

[Final integration evidence](qualification_evidence/phase191_200/audit200.json).
"""
    sessions=[r for r in end["matrix"] if r["job"]["kind"]=="train"]
    table=["| Fixture | Mode | Steps | First step ms | Warm step ms | it/s | Total steps ms | Held-out PSNR initial → final | Held-out SSIM initial → final | Peak MiB |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sessions:
        j=r["job"]
        a,b=r["initial"][-1],r["final"][-1]
        table.append(f"| {j['workload']} {j['seed']} | {j['mode']} | {j['steps']} | {r['first_ms']:.3f} | {r['warm_ms']:.3f} | "
                     f"{r['iterations_per_second']:.2f} | {r['total_ms']:.2f} | {a['psnr']:.2f} → {b['psnr']:.2f} | "
                     f"{a['ssim']:.4f} → {b['ssim']:.4f} | {r['peak']/2**20:.2f} |")
    stats=[]
    for item in trainraw["workers"]:
        row=item["result"]
        if row["job"]["kind"]!="train":
            continue
        t=row["result"]
        stats.append(f"| {row['job']['workload']} {row['job']['seed']} | {row['job']['mode']} | "
                     f"{t['initial'][-1]['loss']:.6f} → {t['final'][-1]['loss']:.6f} | "
                     f"{t['setup_ms']:.3f} | {t['initial_quality_ms']:.3f} |")
    decision=[]
    for key in {(s["job"]["workload"],s["job"]["seed"]) for s in sessions}:
        pair={r["job"]["mode"]:r for r in sessions if (r["job"]["workload"],r["job"]["seed"])==key}
        a,b=pair["native"],pair["reference"]
        decision.append((key,f"{key[0]} {key[1]} {b['warm_ms']/a['warm_ms']:.2f}× on warmed complete steps "
                         f"and {a['final'][-1]['psnr']-b['final'][-1]['psnr']:+.3f} dB held-out delta"))
    recoveries=[r["checkpoint"] for r in sessions if r["checkpoint"] is not None]
    recovery_text=(f"{len(recoveries)} checkpoint round trips restored stored tensors exactly. The maximum "
                   f"next-step parameter difference was {max(r['next_parameter_max_abs'] for r in recoveries):.4g}. "
                   f"Median checkpoint save and load were {median(r['save_ms'] for r in recoveries):.3f} and "
                   f"{median(r['load_ms'] for r in recoveries):.3f} ms.")
    docs[200]=("\n".join(table)+"\n\n| Fixture | Mode | Held-out loss initial → final | Data and initialization ms | Initial quality evaluation ms |\n"
        "|---|---|---:|---:|---:|\n"+"\n".join(stats)+"\n\n"+
        ". ".join(v for _,v in sorted(decision))+".\n\n"+recovery_text+"\n\n"+
        """
The synthetic runs use 16 Gaussians and 32×32 views. Real-image runs use 64 points sampled from local COLMAP source clouds, resized 48×36 images, two training views and one held-out view. They are short integration checks rather than full-scene reconstruction. Native and matched autodiff controls use identical target images, parameters, camera order, Adam rates and L1/DSSIM loss. Startup quality precedes complete step timing. Full native RGB parity belongs to the prior protected forward renderer and is a separate numerical contract.

Validated dictionary and checkpoint operations are fixed-population only. This qualifies local research use of the source prototype. Full training, long convergence, production use and public packaging remain unqualified. Phase 155 retains its existing forward-only recommendation.

[Raw trials and audit](qualification_evidence/phase191_200/audit200.json).
""")
    audits=(baseline,gradient,end)
    summary=f"""## Executive decision

Retain the hybrid differentiable renderer as source-only research for fixed-population, first-order, SH-DC training on the tested Mac mini M4. Keep the qualified Phase 155 forward renderer and the established renderer defaults. Production training is not ready.

The successful audits verified {sum(x['new'] for x in audits)} fresh GPU workers with {sum(x['reused'] for x in audits)} reused. Maximum admitted GPU use was {max(x['max_gpu'] for x in audits)}% and minimum free memory was {min(x['min_free'] for x in audits)}%. Every admitted worker used two readings at or below 35% at least two seconds apart. Pinned worker dependency SHA-256 is {end['dependency_sha256']}. Raw worker artifacts contain the exact commands, memory records, parameter identities, and measured timings.

| Objective | Disposition |
|---|---|
| Training architecture and baseline | Audited and measured for existing MLX Python. |
| Gradient contract and CPU reference | Defined and qualified for the fixed-membership first-order scope. |
| Native backward, opacity, RGB, projected geometry and background | Qualified against float64 references. |
| 3D position, scale, rotation and opacity logits | PASS in the tested 3D fixtures. |
| SH | Degree zero, interior of the color clamp. |
| GPU optimizer | Existing device-side Adam selected. Grouped compilation passed a microbenchmark only. |
| Population management | Fixed population. Densification and pruning are outside the current implementation. |
| Experimental integration and checkpoint recovery | Fixed-population training and numerical next-step recovery qualified. |
| Convergence, quality, performance and memory | Short synthetic and downsampled real-image results in Phase 200. |
| Forward regression | Protected Phase 190 source comparison and retained forward qualification. |
| Production training | Not ready. Full-scale convergence, broader coverage and population operations remain open. |
| PR #1 | Draft and unmerged. |

## Individual reports

"""
    for phase,name in NAMES.items():
        summary+=f"- [Phase {phase} report](PHASE{phase}_{name}.md)\n"
        write(base/f"PHASE{phase}_{name}.md",f"Phase {phase} {name.replace('_',' ').lower()}",docs[phase])
    summary+="""
## Local assets and reproduction

The research datasets are existing local copies. The original publishers identify the training assets. A local license notice was unavailable for those copies, and the GitHub archive contains aggregate evidence and hashes rather than source images, scene assets or trained models. [NeRF source and Fern example](https://github.com/bmild/nerf) · [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/).

The experiment branch is experiment/m4-phase191-differentiable-training and starts from Phase 190 evidence commit e5426bb7ab38caff4b40f518e70bad8b5538788c. GitHub is authoritative. Google Drive archival remains outstanding under the existing restriction.

~~~sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
PYTHONPATH="$PWD" python tests/test_gradient_reference.py
bash "$B/run_phase191_200.sh" 192 --attest-m4 --out phase192_training_NEW.json
bash "$B/run_phase191_200.sh" 195 --attest-m4 --out phase195_gradients_NEW.json
bash "$B/run_phase191_200.sh" 200 --attest-m4 --out phase200_training_NEW.json
~~~

The executed top-level training calls used the corresponding Python runner under pinned Conda. Worker logs preserve exact arguments and admission history. Use fresh output names and --resume-from for remaining whole workers with the same manifest. Set SPLAT_SCENE_ROOT to the local project parent when reproducing the real-image matrix.

## Next campaign priorities

1. Profile representative native and autodiff steps at larger safe dimensions, then decide whether to remove the remaining tile sizing readbacks or reduce atomic contention.
2. Establish longer convergence and held-out evaluation against broader scene and camera workloads before selecting a default.
3. Add auditable population changes with exact parameter and optimizer-state remapping.
4. Establish gradient and convergence coverage for higher SH degrees. Evaluate memory-efficient recomputation and mixed precision only with fresh numerical baselines.
"""
    write(base/"SPLAT_APPLE_PHASE191_200_DIFFERENTIABLE_TRAINING_ENGINEERING_REPORT.md",
          "Splat-Apple Phases 191–200 differentiable training engineering report",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("integration",type=Path)
    args=p.parse_args()
    build(args.integration)
