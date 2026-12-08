"""Back up and repair stage-index and nonfinite inverse-covariance diagnostics only."""
import difflib
import hashlib
import json
from pathlib import Path

base=Path('Testing/mlx3d_rasterizer_experiment')
archive=base/'phase36_autonomous_20261020'/'original_diagnostics'
archive.mkdir(parents=True,exist_ok=False)
names=['bench_bonsai_cpp_free_bounds.py','bench_phase36_cpp_radius_clipped.py',
       'bench_bonsai_projection_pipeline_audit.py','bench_bonsai_geometry_component_matrix.py',
       'bench_bonsai_clamp_policy_sweep_v2.py','bench_bonsai_clamp_coverage_factorial.py']
manifest=[]
for name in names:
    path=base/name;original=path.read_text();changed=original
    changed=changed.replace('cpp_radius=np.asarray(stage[3])','cpp_radius=np.asarray(stage[2])')
    changed=changed.replace('cpp_rad=np.asarray(stage[3])','cpp_rad=np.asarray(stage[2])')
    changed=changed.replace('cpp_depth=np.asarray(stage[2])','cpp_depth=np.asarray(stage[4])')
    old='                   detinv=aa*cc-bb*bb\n                   ok=np.isfinite(detinv)&(detinv>1e-25)'
    new='''                   finite=np.isfinite(inverse).all(axis=1)
                   detinv=np.full(n,np.nan,np.float64)
                   detinv[finite]=aa[finite]*cc[finite]-bb[finite]*bb[finite]
                   ok=finite&np.isfinite(detinv)&(detinv>1e-25)&(aa>0)&(cc>0)'''
    changed=changed.replace(old,new)
    if changed==original:raise RuntimeError(f'Expected repair did not match: {name}')
    (archive/name).write_text(original)
    (archive/(name+'.diff')).write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),fromfile=name+'.before',tofile=name+'.after')))
    compile(changed,str(path),'exec')
    path.write_text(changed)
    manifest.append({'path':str(path),'before_sha256':hashlib.sha256(original.encode()).hexdigest(),
                     'after_sha256':hashlib.sha256(changed.encode()).hexdigest()})
(archive/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
