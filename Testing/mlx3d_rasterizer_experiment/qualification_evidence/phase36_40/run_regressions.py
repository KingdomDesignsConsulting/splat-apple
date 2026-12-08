"""Run the remaining short scene gates sequentially, each with its own deadline/log."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
script=root/'bench_phase37_geometry_policy.py'
runner=root/'run_bounded.py'
ply='results/bonsai_mlx_cpp_20261008_200230/ply/bonsai_final.ply'
specs=[
 ('011_final_trained72',72,'400000',800000,0,True),
 ('012_final_trained0',0,'400000',800000,0,True),
 ('013_final_normal72',72,'400000,700000',800000,0,False),
 ('014_final_normal0',0,'400000,700000',800000,0,False),
 ('015_final_1600k_displaced72',72,'1600000',1600000,2,False),
 ('016_final_1600k_displaced0',0,'1600000',1600000,2,False),
 ('017_final_1600k_normal72',72,'1600000',1600000,0,False),
 ('018_final_1600k_normal0',0,'1600000',1600000,0,False),
]
for label,camera,counts,population,displacement,trained in specs:
    command=[sys.executable,'-u',str(script),'--ply',ply,'--camera',str(camera),
             '--counts',counts,'--population-max',str(population),'--displacement',str(displacement),
             '--normalized-scene','--color','--runs','7','--variants',
             'baseline,no_clamp_cap_edges_safe_z,no_clamp_cap_edges_pruned_safe_z',
             '--output-dir',str(root/label)]
    if trained:command.append('--trained')
    print('START',label,flush=True)
    result=subprocess.run([sys.executable,str(runner),'--log-dir',str(root/'logs'/label),
                           '--limit','115','--']+command)
    print('FINISHED',label,'status',result.returncode,flush=True)
    if result.returncode:sys.exit(result.returncode)
