"""CPU-only descriptive analysis of retained Phase 296 pre-continuation endpoints."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import math

HERE = Path(__file__).resolve().parent

def load(path):
    return json.loads(path.read_text())

def verified_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return load(path)

def analyze(report):
    audit = load(HERE / 'phase296_physical_audit.json')
    raw = verified_file(report, audit['report_sha256'])
    if raw['status'] != 'FAIL':
        raise ValueError('Expected original failed attempt')
    directory = report.with_name(report.stem + '_artifacts')
    dev = sorted(r['name'] for r in load(HERE / 'bonsai_protocol.json')['views'] if r['role'] == 'dev')
    cells = {}
    for worker in audit['workers']:
        name = worker['worker']
        endpoint = verified_file(directory / (name + '.endpoint.json'), worker['endpoint_sha256'])
        for point in [endpoint['initial'], *(s['metrics'] for s in endpoint['curve'])]:
            if [r['name'] for r in point['per_view']] != dev:
                raise ValueError('Development view mismatch')
            for key in ('psnr', 'ssim'):
                if not math.isclose(mean(r[key] for r in point['per_view']), point[key], rel_tol=0, abs_tol=1e-10):
                    raise ValueError('Per-view aggregation mismatch')
        cells[name] = endpoint
    pairs = []
    for block, seed in enumerate((20402, 20403, 20404)):
        arms = [cells[f'real_bonsai_4096x256x192_{block}_{m}'] for m in ('sorted','constrained-shuffle')]
        control, candidate = arms
        for key in ('identity', 'initial', 'cloud_sha256'):
            if control[key] != candidate[key]:
                raise ValueError(f'Pair mismatch in {key}')
        common = min(a['curve'][-1]['observed_seconds'] for a in arms)
        same_time = [max((s for s in a['curve'] if s['observed_seconds'] <= common), key=lambda s:s['step']) for a in arms]
        thresholds = []
        for a in arms:
            thresholds.append({str(t):next((dict(step=s['step'],observed_seconds=s['observed_seconds']) for s in a['curve'] if s['metrics'][k] >= t),None)
                               for k,t in [('psnr',14),('psnr',16),('ssim',0.40)]})
        delta = {k:candidate['curve'][-1]['metrics'][k] - control['curve'][-1]['metrics'][k] for k in ('psnr','ssim')}
        pairs.append(dict(seed=seed,endpoint_delta=delta,elapsed_ratio=candidate['elapsed_seconds']/control['elapsed_seconds'],
                          common_seconds=common, equal_time_steps=[s['step'] for s in same_time],
                          equal_time_psnr_delta=same_time[1]['metrics']['psnr']-same_time[0]['metrics']['psnr'],
                          sorted_then_shuffled_thresholds=thresholds))
    return dict(original_report_sha256=audit['report_sha256'],qualification='FAIL: original continuation gate',pairs=pairs,
                median_endpoint_psnr_delta=median(p['endpoint_delta']['psnr'] for p in pairs),
                median_equal_time_psnr_delta=median(p['equal_time_psnr_delta'] for p in pairs),
                median_elapsed_ratio=median(p['elapsed_ratio'] for p in pairs))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    print(json.dumps(analyze(parser.parse_args().report), indent=2, allow_nan=False))
