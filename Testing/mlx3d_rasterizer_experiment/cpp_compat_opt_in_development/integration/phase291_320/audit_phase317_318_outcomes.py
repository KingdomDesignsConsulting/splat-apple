"""CPU-only readback of raw supervisor receipts; never opens dataset pixels."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SEEDS = [20402,20403,20404]


def check(ok,detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def compare_value(actual,expected):
    check(math.isclose(actual,expected,abs_tol=1e-10,rel_tol=0),'Metric reduction mismatch')


def audit(path):
    raw = read(path)
    stage = raw['phase']
    check(stage in ('317','318') and raw['status']=='PASS' and len(raw['workers'])==3,'Incomplete matrix')
    protocol = read(HERE/'bonsai_protocol.json')
    original = read(HERE/'phase295_review/physical_audit.json')
    directory = path.with_name(path.stem + '_artifacts')
    manifest = raw['manifest']
    check(manifest == read(directory/'manifest.json'),'Manifest mismatch')
    for name,sha in manifest['scripts'].items():
        check(digest(HERE.parent/name)==sha,'Source mismatch: '+name)
    final = sorted(r['name'] for r in protocol['views'] if r['role']=='final')
    train = sorted(r['name'] for r in protocol['views'] if r['role']=='train')
    result = []
    for index,parent in enumerate(raw['workers']):
        seed = SEEDS[index]
        worker = directory/(parent['name']+'.json')
        marker = directory/(parent['name']+'.checkpoint.json')
        log = worker.with_suffix('.log')
        w,m = read(worker),read(marker)
        check(parent['checkpoint']==m and parent['result']==w and not parent.get('reused_from'),'Unexpected receipt')
        check(digest(worker)==m['report_sha'] and digest(log)==m['log_sha'],'Receipt hash mismatch')
        check(m['job']==w['job']==manifest['jobs'][index] and m['manifest']==manifest and
              m['returncode']==0 and w['job']['seed']==seed and w['status']=='PASS','Worker identity mismatch')
        check(w['job']['hashes']==original['workers'][index]['hashes'],'Selected checkpoint differs')
        check(w['dependency_inventory_sha']==original['isolated_dependency_sha256']==raw['runtime_dependency_sha256'],
              'Isolated dependencies mismatch')
        checks = m['gate']['confirmations']
        check(checks==m['gate']['attempts'][-2:] and len(checks)==2 and
              all(s['status']=='PASS' and 0<=s['utilization_pct']<=35 for s in checks) and
              (datetime.fromisoformat(checks[1]['utc'])-datetime.fromisoformat(checks[0]['utc'])).total_seconds()>=2
              and m['free_memory_pct']>=20,'Physical admission mismatch')
        r=w['result']
        encoded=json.dumps(r,sort_keys=True,allow_nan=False).encode()
        check(hashlib.sha256(encoded).hexdigest()==w['output_checksums']['metrics'],'Metrics checksum mismatch')
        evidence=dict(seed=seed,checkpoint_sha256=w['job']['hashes']['checkpoint'],worker_sha256=digest(worker),
                      receipt_sha256=digest(marker),log_sha256=digest(log),
                      admitted_gpu_pct=[s['utilization_pct'] for s in checks],admitted_free_pct=m['free_memory_pct'])
        if stage=='317':
            rows = r['per_view']
            check(r['steps']==600 and r['population']==4096 and len(rows)==22 and [v['name'] for v in rows]==final,
                  'Final cohort differs')
            reservation = path.parent/f'phase317-final-{seed}.started'
            events = [json.loads(line) for line in reservation.read_text().splitlines()]
            check(len(events)==67 and events[0]==dict(event='reserved',seed=seed,protocol=digest(HERE/'bonsai_protocol.json'),
                  checkpoint_sha256=evidence['checkpoint_sha256']),'Invalid cohort reservation')
            for i,v in enumerate(rows):
                started,admitted,scored=events[1+i*3:4+i*3]
                check(started==dict(event='admission_started',view=v['name']) and
                      admitted==dict(event='admitted',view=v['name'],resources=v['before']) and
                      scored==dict(event='scored',view=v['name'],result=v),'Durable per-view record differs')
                check(0 <= v['interactions'] <= 2_000_000 and math.isfinite(v['psnr']) and math.isfinite(v['ssim']),
                      'Nonfinite score or exceeded interactions')
            for metric in ('psnr','ssim'):
                compare_value(mean(v[metric] for v in rows),r[metric])
            evidence.update(reservation_sha256=digest(reservation),mean_psnr=r['psnr'],mean_ssim=r['ssim'],
                            views=[{k:v[k] for k in ('name','psnr','ssim','interactions')} for v in rows])
        else:
            rows = r['steps']
            check(1<=len(rows)<=5 and [v['step'] for v in rows]==list(range(601,601+len(rows))) and
                  [v['name'] for v in rows]==train[90:90+len(rows)],'Continuation camera or step mismatch')
            for i,v in enumerate(rows):
                stats = v['state_differences']
                check(len(stats)==24 and all(0<=s['violations'] and math.isfinite(s['max_abs'])
                    and s['max_abs']>=0 for s in stats.values()),'Invalid state evidence')
                ok=all(s['violations']==0 for s in stats.values()) and (i>0 or v['rgb_exact'])
                check(ok==v['checks_pass'] and (ok or i==len(rows)-1),'Continuation adjudication mismatch')
            ok=len(rows)==5 and all(v['checks_pass'] for v in rows)
            check(ok==r['contract_pass'],'Pair status mismatch')
            evidence.update(contract_pass=ok,steps=[dict(step=v['step'],name=v['name'],rgb_exact=v['rgb_exact'],
                violating_fields={k:s for k,s in v['state_differences'].items() if s['violations']},
                max_abs=max(s['max_abs'] for s in v['state_differences'].values())) for v in rows])
        observations = [r['end_resources']]+[v['before'] for v in rows]
        allocators = [v['allocator'] for v in observations]+[v['after'] for v in rows]
        free=min(s['free_pct'] for s in observations)
        live=max(s['active']+s['cache'] for s in allocators)
        check(free>=20 and live<=13*2**30 and all(s['thermal'] and
              not any(w in s['thermal'].lower() for w in ('severe','critical')) for s in observations),
              'Observed resources outside contract')
        evidence.update(min_free_pct=free,max_live_plus_cache=live,peak_mlx=max(s['peak'] for s in allocators),
                        peak_rss=max(s['rss'] for s in allocators))
        result.append(evidence)
    matrix=raw['matrix']
    if stage=='317':
        check(matrix['seeds']==3 and matrix['per_seed_views']==[22]*3,'Summary cardinality mismatch')
        for key in ('psnr','ssim'):
            compare_value(median(r['mean_'+key] for r in result),matrix['median_seed_'+key])
    else:
        ok=[r['contract_pass'] for r in result]
        check(matrix==dict(measured=3,qualified=all(ok),pair_pass=ok),'Summary contract mismatch')
    return dict(stage=stage,report_sha256=digest(path),runner_sha256=manifest['scripts']['run_phase317_318_frozen.py'],
                distinct_new_workers=len(result),matrix=matrix,workers=result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    print(json.dumps(audit(parser.parse_args().report),indent=2,allow_nan=False))
