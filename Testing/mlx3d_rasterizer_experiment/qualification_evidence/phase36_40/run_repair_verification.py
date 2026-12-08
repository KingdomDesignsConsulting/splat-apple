"""Short verification jobs for repaired diagnostics and the second accuracy view."""
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
common=['--ply','results/bonsai_mlx_cpp_20261008_200230/ply/bonsai_final.ply',
        '--counts','400000,700000','--population-max','800000','--normalized-scene',
        '--displacement','2','--seed','12345','--offset','0.5']
tests=[
 ('021_repaired_phase35',[sys.executable,'-W','error::RuntimeWarning','-u','Testing/mlx3d_rasterizer_experiment/bench_bonsai_cpp_free_bounds.py']+common),
 ('022_repaired_phase32',[sys.executable,'-W','error::RuntimeWarning','-u','Testing/mlx3d_rasterizer_experiment/bench_bonsai_projection_pipeline_audit.py']+common+['--samples','1024']),
 ('023_accuracy_camera0',[sys.executable,'-u',str(root/'bench_phase37_geometry_policy.py')]+common+
  ['--camera','0','--color','--runs','7','--t-min','0.0001','--variants','baseline,no_clamp_cap_edges_pruned_safe_z']),
]
for label,cmd in tests:
    cmd+=['--output-dir',str(root/label)]
    result=subprocess.run([sys.executable,str(root/'run_bounded.py'),'--log-dir',str(root/'logs'/label),'--limit','115','--']+cmd)
    if result.returncode:sys.exit(result.returncode)
