"""Score the frozen filename-order baseline or check its five-step training continuation."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import sleep
from types import SimpleNamespace

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import memory_pressure_gate
from run_phase231_foundation import campaign
from run_phase256_practical import exact_state, state
from run_phase261_integrated import SOURCES
from run_phase295_control import PIN, PROTOCOL, verify_sources

BASE = ROOT / 'results/phase291-320'
PREFIX = BASE / 'phase295-20261208-215834_artifacts'
DOC = HERE / 'phase291_320'
RECEIPTS = ('ae504d9e6a11f39079cbd75e158d692a6e9358ec670c33c9fcff9585ac33a16d',
            '66cfb77b5b2db8a5a17bfb18699cc9f3825a5f8482bfd099ed6c2059df57882a',
            '1a4dc023714b4de553a802516c2363502f74ab57fe2b2959c8f322e04fbcb8b4')
PINS = {'phase295_review/physical_audit.json':'df14208f8214d1dedddddbaef49d8c2e38a93be89d3bacdada83763e9155b241',
        'PHASE317_318_CONTRACT.md':'e1099226b80f0611741c31899bbf2db13368a3c4ce17ccf52fd4d0b783510a04',
        'wheels.json':'3e1c62a4cb6c69e84db877b446644b01cb79286f4240422dd6dc1d4d175005c9'}
MODES = {'317':'final', '318':'restore-pair'}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def jobs(stage):
    verify_sources()
    check(stage in MODES and digest(PROTOCOL) == PIN, 'Protocol differs')
    for name, sha in PINS.items():
        check(digest(DOC/name) == sha, 'Frozen evidence differs: '+name)
    check(digest(HERE/'phase295_prepare_sh0.py') == '26a05dec1f60363fe6720b7a1ef06eee52d500a73eab2f633590b3296ea29889',
          'Camera adapter differs')
    workers = json.loads((DOC/'phase295_review/physical_audit.json').read_text())['workers']
    return [dict(stage=stage,kind='real',workload='bonsai',density='4096x256x192',block=i,
                 mode=MODES[stage],seed=w['seed'],gpu_ceiling=35,hashes=w['hashes'])
            for i,w in enumerate(workers)]


def resource(mx):
    free = memory_pressure_gate()
    rc, thermal, _ = command(['pmset','-g','therm'],timeout=10)
    check(free >= 20 and rc == 0 and thermal.strip() and
          not any(word in thermal.lower() for word in ('critical','severe')), 'Resource gate failed')
    return dict(free_pct=free,thermal=thermal.strip(),allocator=memory(mx))


def geometry(np, job):
    from phase295_prepare_sh0 import pose, raster_intrinsics

    views = json.loads(PROTOCOL.read_text())['views']
    train, dev, final = [sorted((r for r in views if r['role'] == role),key=lambda r:r['name'])
                         for role in ('train','dev','final')]
    check([len(train),len(dev),len(final)] == [255,15,22], 'Unexpected split')
    bundle = BASE / 'prepared-inputs' / f'p295-center-{job["seed"]}'
    record = bundle/'receipt.json'
    check(digest(record) == RECEIPTS[job['block']], 'Original input receipt differs')
    receipt = json.loads(record.read_text())
    center, radius = np.array(receipt['center']), receipt['radius']

    def transform(row):
        r,t = pose(row['qvec'],row['tvec'])
        m = np.eye(4,dtype=np.float32)
        m[:3,:3] = r
        m[:3,3] = (r@center+t)/radius
        return m,raster_intrinsics(row['intrinsics'],row['image_size'],(256,192))

    arrays = bundle/'initial_state.npz'
    check(digest(arrays) == receipt['initial_state_sha256'], 'Prepared cameras differ')
    check([v['name'] for v in train+dev] == receipt['camera_order'], 'Original camera ordering differs')
    with np.load(arrays,allow_pickle=False) as prepared:
        for i,r in enumerate(train+dev):
            m,k = transform(r)
            np.testing.assert_array_equal(m,prepared['W2C'][i])
            np.testing.assert_array_equal(k,prepared['intrinsics'][i])
    selected = final if job['stage'] == '317' else train[90:95]
    return [(r,*transform(r)) for r in selected]


def load_target(mx,np,row):
    from PIL import Image
    blob = (Path(os.environ['BONSAI_IMAGES_2']) / row['name']).read_bytes()
    check(hashlib.sha256(blob).hexdigest() == row['sha256'], 'Target identity differs')
    with Image.open(BytesIO(blob)) as image:
        check(list(image.size) == row['image_size'], 'Target dimensions differ')
        pixels = image.convert('RGB').resize((256,192),Image.Resampling.LANCZOS)
        return mx.array(np.asarray(pixels,dtype=np.float32)/255)


def camera(mx,m,k):
    fx,fy,cx,cy = map(float,k)
    return SimpleNamespace(W=256,H=192,W2C=mx.array(m),fx=fx,fy=fy,cx=cx,cy=cy)


def evaluate(mx,np,s,geom,job):
    from mlx_gs.training.bounded_tiles import render, tile_plan
    from mlx_gs.training.differentiable import project
    from mlx_gs.training.losses import ssim
    # Exclusive persistent reservation prevents inadvertently scoring a final cohort twice.
    reservation = BASE / f'phase317-final-{job["seed"]}.started'
    def record(event):
        with reservation.open('a') as marker:
            marker.write(json.dumps(event, sort_keys=True, allow_nan=False)+'\n')
            marker.flush()
            os.fsync(marker.fileno())

    with reservation.open('x') as marker:
        marker.write(json.dumps(dict(event='reserved',seed=job['seed'],protocol=PIN,
                                     checkpoint_sha256=job['hashes']['checkpoint']))+'\n')
        marker.flush()
        os.fsync(marker.fileno())
    directory_fd = os.open(reservation.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    rows = []
    for row,m,k in geom:
        record(dict(event='admission_started',view=row['name']))
        sample = resource(mx)
        record(dict(event='admitted',view=row['name'],resources=sample))
        c = camera(mx,m,k)
        target = load_target(mx,np,row)
        means,_,radii,visible,depths,_ = project(s.params,c)
        ids,_ = tile_plan(means,radii,visible,depths,192,256)
        rgb = render(s.params,c)
        mse = mx.mean(mx.square(rgb-target))
        similarity = ssim(rgb[None],target[None])
        mx.eval(mse,similarity)
        value = float(mse.item())
        score = -10*np.log10(max(value,1e-10))
        check(np.isfinite([value,score,similarity.item()]).all(), 'Nonfinite final metrics')
        result = dict(name=row['name'],psnr=float(score),ssim=float(similarity.item()),interactions=len(ids),
                      before=sample,after=memory(mx))
        record(dict(event='scored',view=row['name'],result=result))
        rows.append(result)
    return dict(per_view=rows,psnr=float(np.mean([r['psnr'] for r in rows])),
                ssim=float(np.mean([r['ssim'] for r in rows])),population=len(s.ids),steps=s.steps)


def named_tensors(session):
    yield from session.params.items()
    for name,opt in session.optimizers.items():
        yield 'step_'+name,opt.state['step']
        for moment in ('m','v'):
            yield moment+'_'+name,opt.state[name][moment]
    for name in ('ids','parents','score','observations'):
        yield name,getattr(session,name)


def continuation(mx,np,a,b,geom):
    exact_state(mx,np,a,b)
    rows = []
    for index,(row,m,k) in enumerate(geom,90):
        check(a.next_view() == b.next_view() == index,'Sampler departure')
        sample = resource(mx)
        c,target = camera(mx,m,k),load_target(mx,np,row)
        outputs = [s.step(target,c) for s in (a,b)]
        rgb = [np.asarray(x[1]) for x in outputs]
        check(all(np.isfinite(x).all() for x in rgb) and all(np.isfinite(x[0].item()) for x in outputs),
              'Nonfinite continuation RGB or loss')
        exact = np.array_equal(*rgb)
        deltas = {}
        for (name,lhs),(other,rhs) in zip(named_tensors(a),named_tensors(b),strict=True):
            x,y = np.asarray(lhs),np.asarray(rhs)
            check(name==other and x.shape==y.shape and x.dtype==y.dtype and
                  np.isfinite(x).all() and np.isfinite(y).all(),'Incompatible continuation arrays')
            error = abs(x.astype(np.float64)-y.astype(np.float64))
            allowed = 8e-6+3e-4*abs(y.astype(np.float64)) if x.dtype.kind=='f' else 0
            deltas[name] = dict(max_abs=float(error.max()),violations=int((error>allowed).sum()))
        ok = ((index != 90 or exact) and all(not v['violations'] for v in deltas.values())
              and len(a.ids)==len(b.ids)==4096 and a.steps==b.steps==511+index)
        rows.append(dict(step=a.steps, name=row['name'],rgb_exact=exact,checks_pass=ok,
                         state_differences=deltas,before=sample,after=memory(mx)))
        if not ok:
            break
    return dict(steps=rows,contract_pass=len(rows)==5 and all(v['checks_pass'] for v in rows))


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(job['stage']), 'Unexpected job')
    check(json.loads((args.out.parent/'wheel_cache_manifest.json').read_text())==
          json.loads((DOC/'wheels.json').read_text()), 'Isolated wheels differ')
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.training.practical_session import PracticalSession
    mx.set_cache_limit(6*2**30)
    base = PREFIX / f'real_bonsai_4096x256x192_{job["block"]}_dynamic-frozen'
    path,endpoint = base.with_suffix('.private.splat'),base.with_suffix('.endpoint.json')
    hashes = job['hashes']
    check(digest(path)==hashes['checkpoint'] and digest(endpoint)==hashes['endpoint'],'Baseline artifact differs')
    identity = json.loads(endpoint.read_text())['identity']
    try:
        resource(mx)
        session = PracticalSession.load(path,identity)
        check(session.steps==600 and len(session.ids)==4096 and
              digest_arrays(np,state(session))==hashes['step600'],'Checkpoint state differs')
        geom = geometry(np,job)
        if job['stage']=='317':
            result = evaluate(mx,np,session,geom,job)
        else:
            result = continuation(mx,np,session,PracticalSession.load(path,identity),geom)
        result['end_resources'] = resource(mx)
    finally:
        sleep(4)
    payload = json.dumps(result,sort_keys=True,allow_nan=False).encode()
    write_report(args.out,dict(status='PASS',job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               output_checksums=dict(metrics=hashlib.sha256(payload).hexdigest())))
    return 0


def summarize(rows,stage):
    data = [r['result'] for r in indexed(rows,jobs(stage)).values()]
    if stage=='318':
        return dict(measured=3,qualified=all(r['contract_pass'] for r in data),
                    pair_pass=[r['contract_pass'] for r in data])
    from statistics import median
    return dict(seeds=3,per_seed_views=[len(r['per_view']) for r in data],
                median_seed_psnr=median(r['psnr'] for r in data),median_seed_ssim=median(r['ssim'] for r in data))


if __name__=='__main__':
    p=parser()
    p.add_argument('--stage',choices=MODES)
    args=p.parse_args()
    if args.worker:
        sys.exit(worker(args))
    if not args.stage:
        p.error('--stage required')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sys.exit(campaign(args,args.stage,Path(__file__).name,jobs,summarize,
                      (*SOURCES,'run_phase295_control.py','phase295_prepare_sh0.py','run_phase164_dense.py',
                       'run_phase181_matched_capacity.py','phase291_320/bonsai_protocol.json',
                       'phase291_320/control_pins.json',*('phase291_320/'+name for name in PINS))))
