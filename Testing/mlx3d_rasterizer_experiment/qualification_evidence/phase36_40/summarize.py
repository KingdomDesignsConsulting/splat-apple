"""Assemble inspectable quality/performance tables, exact-image checks, and patch artifacts."""
import csv
import difflib
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
output=root/'deliverables';output.mkdir(exist_ok=True)
try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
except OSError:font=ImageFont.load_default()
names=['final_camera72_400_700k','final_camera0_400_700k']+[p.name for p in sorted(root.glob('0[1][1-8]_final_*'))]
performance=json.loads((root/'020_paired_performance/results.json').read_text())
perf={(c['scene'],c['n'],c['camera']):c for c in performance['cases']}
rows=[];checks=[]
for name in names:
    folder=root/name;report=json.loads((folder/'results.json').read_text())
    scene='trained' if report['arguments']['trained'] else ('displaced' if report['displacement'] else 'normal')
    for case in report['cases']:
        n=case['n'];variants={r['name']:r for r in case['results']}
        base=variants['baseline'];candidate=variants['no_clamp_cap_edges_pruned_safe_z']
        unpruned=np.load(folder/f'n{n}_no_clamp_cap_edges_safe_z_arrays.npz')
        pruned=np.load(folder/f'n{n}_no_clamp_cap_edges_pruned_safe_z_arrays.npz')
        check={'folder':name,'n':n,**{f'{k}_max_abs':float(np.max(np.abs(unpruned[k]-pruned[k]))) for k in ('alpha','rgb')}}
        checks.append(check)
        if check['alpha_max_abs']>1e-6 or check['rgb_max_abs']>1e-6:raise AssertionError(check)
        timing=perf[(scene,n,report['camera'])]
        row={'scene':scene,'camera':report['camera'],'n':n,'population_max':report['population_max'],
             'baseline_global_rmse':base['global_rmse'],'candidate_global_rmse':candidate['global_rmse'],
             'baseline_tile_rmse':base['tile_rmse'],'candidate_tile_rmse':candidate['tile_rmse'],
             'alpha_psnr_db':candidate['alpha_metrics']['psnr_db'],'alpha_ssim':candidate['alpha_metrics']['ssim'],
             'rgb_psnr_db':candidate['rgb_metrics']['psnr_db'],'rgb_ssim':candidate['rgb_metrics']['ssim'],
             'baseline_interactions':base['geometry_total_interactions'],'candidate_interactions':candidate['geometry_total_interactions'],
             'baseline_target_tile':base['tile_interactions'],'candidate_target_tile':candidate['tile_interactions'],
             'baseline_median_ms':timing['median_ms']['baseline'],'candidate_median_ms':timing['median_ms']['candidate'],
             'paired_time_ratio_median':timing['paired_ratio_median'],'candidate_nonfinite_conics':candidate['nonfinite_conic_gaussians']}
        assert row['candidate_global_rmse']<=row['baseline_global_rmse']
        assert row['candidate_nonfinite_conics']==0
        rows.append(row)
accuracy=[]
for name in ('019_termination_control','023_accuracy_camera0'):
    path=root/name/'results.json'
    if not path.exists():continue
    report=json.loads(path.read_text())
    for case in report['cases']:
        candidate=next(r for r in case['results'] if r['name']=='no_clamp_cap_edges_pruned_safe_z')
        accuracy.append({'n':case['n'],'camera':report['camera'],'t_min':report['arguments']['t_min'],
                         'global_rmse':candidate['global_rmse'],'tile_rmse':candidate['tile_rmse'],
                         'alpha_psnr_db':candidate['alpha_metrics']['psnr_db'],'alpha_ssim':candidate['alpha_metrics']['ssim']})
logs=[json.loads(p.read_text()) for p in sorted((root/'logs').glob('*/command.json'))]
summary={'quality':rows,'pruning_image_checks':checks,'accuracy_control':accuracy,
         'performance':performance,'bounded_run_count':len(logs),'longest_run_seconds':max(r['elapsed_seconds'] for r in logs),
         'all_runs_succeeded':all(r['exit_code']==0 and not r['timed_out'] for r in logs)}
(output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (output/'quality_and_performance.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
quality=['| Scene | View | N | Baseline alpha RMSE | Candidate alpha RMSE | Tile RMSE | Alpha PSNR | Alpha SSIM |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
timings=['| Scene | View | N | Baseline ms | Candidate ms | Paired time ratio | Baseline interactions | Candidate interactions |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    quality.append(f"| {r['scene']} | {r['camera']} | {r['n']:,} | {r['baseline_global_rmse']:.6f} | {r['candidate_global_rmse']:.6f} | {r['candidate_tile_rmse']:.6f} | {r['alpha_psnr_db']:.2f} | {r['alpha_ssim']:.6f} |")
    timings.append(f"| {r['scene']} | {r['camera']} | {r['n']:,} | {r['baseline_median_ms']:.2f} | {r['candidate_median_ms']:.2f} | {r['paired_time_ratio_median']:.3f} | {r['baseline_interactions']:,} | {r['candidate_interactions']:,} |")
(output/'quality_matrix.md').write_text('\n'.join(quality)+'\n\n'+ '\n'.join(timings)+'\n')
# Export proposed changes against the exact installed source; never apply them.
fast=Path('/opt/homebrew/Caskroom/miniconda/base/envs/gs-mps/lib/python3.13/site-packages/mlx3d/splatting/fast.py')
installed=fast.read_text();baseline=(root/'final_camera72_400_700k/geometry_baseline.metal').read_text()
assert installed.count(baseline)==1
patches=[('cpp_compat_minimal.patch',root/'final_camera72_400_700k/geometry_no_clamp_cap_edges_safe_z.metal'),
         ('cpp_compat_pruned.patch',root/'final_camera72_400_700k/geometry_no_clamp_cap_edges_pruned_safe_z.metal'),
         ('ewa_support_alternative.patch',root/'019_termination_control/geometry_no_clamp_support_safe_z.metal')]
for name,path in patches:
    candidate=installed.replace(baseline,path.read_text())
    diff=''.join(difflib.unified_diff(installed.splitlines(True),candidate.splitlines(True),fromfile='a/mlx3d/splatting/fast.py',tofile='b/mlx3d/splatting/fast.py'))
    (output/name).write_text(diff)
(output/'installed_fast_sha256.txt').write_text(hashlib.sha256(installed.encode()).hexdigest()+'\n')
# Scientific comparison: all panels use the same alpha scale; differences amplified identically.
for n in (400000,700000):
    folder=root/'final_camera72_400_700k'
    panels=[('CPP capped reference',folder/f'n{n}_cpp_alpha.png'),
            ('Fast baseline',folder/f'n{n}_baseline_alpha.png'),
            ('CPP compatibility, pruned',folder/f'n{n}_no_clamp_cap_edges_pruned_safe_z_alpha.png'),
            ('Uncapped alpha support',root/'pruned_and_support_400_700k'/f'n{n}_no_clamp_support_safe_z_alpha.png')]
    canvas=Image.new('RGB',(1600,650),'#f5f5f2');draw=ImageDraw.Draw(canvas)
    draw.text((12,10),f'Camera 72 / {n:,} Gaussians / displacement 2 / alpha 0=black, 1=white',fill='black',font=font)
    ref=np.asarray(Image.open(panels[0][1]).convert('L'),np.float32)/255
    for i,(label,path) in enumerate(panels):
        im=Image.open(path).convert('RGB');draw.text((i*400+10,40),label,fill='black',font=font)
        canvas.paste(im.resize((390,260)),(i*400+5,65))
        data=np.asarray(im.convert('L'),np.float32)/255
        diff=Image.fromarray(np.uint8(np.clip(4*np.abs(data-ref),0,1)*255)).convert('RGB')
        draw.text((i*400+10,345),'absolute difference from CPP x4',fill='black',font=font)
        canvas.paste(diff.resize((390,260)),(i*400+5,370))
    canvas.save(output/f'camera72_{n}_alpha_comparison.png')
# Make the boundary failure visible at pixel scale, without smoothing the 16x8 crop.
canvas=Image.new('RGB',(1200,330),'#f5f5f2');draw=ImageDraw.Draw(canvas)
draw.text((10,10),'Camera 72 / 400K / tile (0,32), actual 16x8 pixels enlarged with nearest-neighbor',fill='black',font=font)
for i,(label,key) in enumerate([('CPP','cpp'),('Fast baseline','baseline'),('Compatibility, pruned','no_clamp_cap_edges_pruned_safe_z')]):
    im=Image.open(root/'final_camera72_400_700k'/f'n400000_{key}_alpha.png').convert('RGB')
    draw.text((i*400+10,48),label,fill='black',font=font)
    canvas.paste(im.crop((0,512,16,520)).resize((384,192),Image.Resampling.NEAREST),(i*400+8,80))
canvas.save(output/'target_tile_400k.png')
print('Gates:',len(rows),'exact alpha/RGB pruning checks:',len(checks),'runs:',len(logs),'max seconds',summary['longest_run_seconds'])
print('Largest pruning differences:',max(c['alpha_max_abs'] for c in checks),max(c['rgb_max_abs'] for c in checks))
print('Accuracy:',accuracy)
