"""Fixed-camera Flight learner audit. CPU only, generated training fixture, no data set access."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

W, H, N, TILE = 64, 36, 12, 16
P = H*W
MASK = 1/255
FRAME = P*4+N*8+N*16+N*P
LEARN = "216474e8cc7cdb65a5ab364c92c3adeb5d05a1fe0ed9a61a6a7398779c0652e5"
REFERENCE = "1f5634a869d40e98ce3f24dd0b146046a590f7d373e8e76401f0d4e5f9e7f019"
BASE = "a37f4edeb950b43af8bf2136e7bca3e40322728c8266cdb6ec59c4b98e48cb65"
CPU_TOL = (2e-6, 2e-5)
PRED_TOL = (3e-6, 2e-5)
GRAD_TOL = (3e-5, 4e-5)
PARAM_TOL = (4e-6, 3e-5)
LENS = np.array([40.,40.,31.5,17.5])
POSE = np.array([*np.eye(3).ravel(),0,0,0,*LENS],dtype="<f4")
GRID = np.indices((H,W))[::-1].transpose(1,2,0).astype(float)


def check(ok, text):
    if not ok:
        raise ValueError(text)


def hash_bytes(data):
    return sha256(data).hexdigest()


def verified(path, pin):
    check(path.is_file() and not path.is_symlink(), "Not regular")
    data = path.read_bytes()
    check(hash_bytes(data)==pin, "Digest mismatch: "+path.name)
    return data


def compare(observed, expected, tolerances):
    a,b = tolerances
    check(observed.shape==expected.shape and np.isfinite(observed).all(), "Bad shape or nonfinite")
    err = np.abs(observed-expected)
    scaled = err/(a+b*np.abs(expected))
    check(scaled.max()<=1, f"Outside tolerance max abs {err.max()} scaled {scaled.max()}")
    return dict(max_abs=float(err.max()), max_scaled=float(scaled.max()))


def fixture(root):
    # Reuse the reviewed Flight oracle's nine immutable rows. Three closer rows
    # create a block of pixels which exercise the 0.002 transmittance stop.
    folder = root/"Native/Flight"
    verified(folder/"reference.py",REFERENCE)
    sys.path.insert(0,str(folder))
    from reference import fixture as original
    base = original()
    check(hash_bytes(base.tobytes())==BASE, "Historical fixture differs")
    extra = np.zeros((3,16),"<f4")
    extra[:,2] = [.66,.79,.92]
    extra[:,4:7] = [[.4,.8,.3],[.7,.2,.1],[.1,.6,.8]]
    extra[:,7] = [.965,.97,.965]
    extra[:,8:11] = [.005,.004,.003]
    rows = np.vstack([base,extra])
    latent = rows.astype(float)
    latent[:,4:7] = .83*latent[:,4:7]+[.11,.06,.1]
    latent[:,7] *= .965
    latent[:,8:] *= 1.08
    target = forward(latent)[0][...,:3].astype("<f4")
    return rows,target


def project(row):
    xyz = row[:3]
    mu = LENS[:2]*xyz[:2]/xyz[2]+LENS[2:]
    jac = np.diag(LENS[:2]/xyz[2]) @ np.column_stack((np.eye(2),-xyz[:2]/xyz[2]))
    cov = np.diag(row[8:11])
    cov[np.triu_indices(3,1)] = row[12:15]
    cov[np.tril_indices(3,-1)] = row[12:15]
    return mu,jac@cov@jac.T+.3*np.eye(2)


def forward(rows):
    """Independent untiled float64 pass. Ties are descending source id front to back."""
    img = np.zeros((H,W,4))
    img[...,3] = 1
    layers = []
    early = 0
    for i in sorted(range(N), key=lambda i:(rows[i,2],-i)):
        row = rows[i]
        if row[2]<=.01 or row[7]<MASK:
            continue
        mu,cov = project(row)
        d = GRID-mu
        v = d@np.linalg.inv(cov)
        q = (d*v).sum(-1)
        alpha = row[7]*np.exp(-q*.5)
        valid = (q<=3.33**2)&(alpha>=MASK)&(np.abs(d)<=128).all(-1)
        t = img[...,3].copy()
        early += int(np.count_nonzero(valid & (t < .002)))
        a = np.where(valid & (t>=.002),alpha,0.)
        w = a*t
        layers.append((i,t,a,w,q-.3*np.square(v).sum(-1)))
        img[...,:3] += w[...,None]*row[4:7]
        img[...,3] *= 1-a
    return img,layers,early


def derivatives(rows, target):
    """Reverse suffix recurrence, independent of the learner's prefix subtraction."""
    img,layers,early = forward(rows)
    residual = img[...,:3]-target
    suffix = np.zeros_like(residual)
    grad = np.zeros((N,8))
    masks = np.zeros((N,H,W),bool)
    for i,t,a,w,size in reversed(layers):
        color = rows[i,4:7]
        masks[i] = a>0
        influence = w[...,None]*(color-suffix)
        scalar = (influence*residual).sum(-1)
        grad[i,:3] = (w[...,None]*residual).sum((0,1))
        grad[i,3:] = w.sum(),scalar.sum(),(scalar*size).sum(),np.square(influence).sum(),0.
        suffix += a[...,None]*(color-suffix)
    return img,grad,masks,early


def central(rows, target):
    image,expected,masks,_ = derivatives(rows,target)
    measured = np.zeros_like(expected)
    delta = 1e-6
    for i in range(N):
        for field in range(5):
            def shifted(step):
                q = rows.copy()
                if field < 3:
                    q[i,4+field] += step
                elif field == 3:
                    q[i,7] *= np.exp(step)
                else:
                    q[i,8:] *= np.exp(2*step)
                result,_,support,_ = derivatives(q,target)
                check(np.array_equal(support,masks), "Perturbation crossed branch")
                return result[...,:3]
            derivative = (shifted(delta)-shifted(-delta))/(2*delta)
            measured[i,[0,1,2,4,5][field]] = (derivative*(image[...,:3]-target)).sum()
            if field==0:
                measured[i,3] = derivative[...,0].sum()
            if field==3:
                measured[i,6] = np.square(derivative).sum()
    return compare(measured,expected,(1e-7,1e-7))


def update(rows,grad,step):
    out = rows.copy()
    rate = 1-.65*(step-1)/10
    for i,g in enumerate(grad):
        if g[3]<.002:
            continue
        damp = .012+.07*g[3]+g[6]
        out[i,4:7] = np.clip(rows[i,4:7]-.55*rate*g[:3]/(g[3]+.03),0,1)
        out[i,7] = np.clip(rows[i,7]*np.exp(rate*np.clip(-g[4]/damp,-1.35,.5)),.006,.975)
        out[i,8:] *= np.exp(2*rate*np.clip(-.15*g[5]/damp,-.33,.19))
    return out


def simulate(rows,target):
    work = rows.astype(float)
    frames = []
    for step in range(1,11):
        img,grad,mask,early = derivatives(work,target)
        if step%5==1:
            cumulative = np.zeros_like(grad)
        cumulative += grad
        if step%5==0:
            work = update(work,cumulative,step)
        loss = float(.5*np.square(img[...,:3]-target).sum())
        frames.append((img,cumulative.copy(),work.copy(),mask,early,loss))
    return frames


def cpp(root,rows,target):
    src = root/"Native/Flight/learn.cpp"
    verified(src,LEARN)
    with tempfile.TemporaryDirectory(prefix="flight-oracle-") as folder:
        exe = Path(folder)/"learn"
        subprocess.run(["/usr/bin/clang++","-std=c++17","-O3",src,"-o",exe],check=True,timeout=60)
        data = np.array([N,W,H,10,5],"<i4").tobytes()+rows.tobytes()+10*(POSE.tobytes()+target.tobytes())
        raw = subprocess.check_output([exe],input=data,timeout=10)
    return np.frombuffer(raw,"<f4").reshape(N,16)


def assess(raw, frames):
    check(len(raw)==len(frames)*4*FRAME, "Wrong trace size")
    out = []
    for record,(img,g,params,mask,early,loss) in zip(np.frombuffer(raw,"<f4").reshape(-1,FRAME),frames,strict=True):
        rgb,grad,state,seen = np.split(record,[4*P,4*P+8*N,4*P+24*N])
        check(np.array_equal(seen,mask.ravel()), "Support/stop/tile mismatch")
        out.append(dict(image=compare(rgb,img.ravel(),PRED_TOL), grad=compare(grad,g.ravel(),GRAD_TOL),
                        state=compare(state,params.ravel(),PARAM_TOL), rays=int(mask.sum()), early=early,
                        expected_loss=loss))
    return out


def preflight(root, out):
    rows,target = fixture(root)
    golden = simulate(rows,target)
    numerical = central(rows.astype(float),target)
    native = cpp(root,rows,target)
    error = compare(native,golden[-1][2],CPU_TOL)
    check(golden[0][4]>0 and golden[-1][-1]<golden[0][-1] and
          np.array_equal(native[5:8],rows[5:8]) and not np.array_equal(rows,native), "No learning or clipping coverage")
    payload = rows.tobytes()+target.tobytes()
    out.mkdir(mode=0o700)
    with (out/"fixture.bin").open("xb") as f:
        f.write(payload)
    proof = dict(status="PASS",cpu=True,scope="synthetic camera, 10 repeats, batch 5", learner=LEARN,
                 reference=REFERENCE, fixture=hash_bytes(payload), initial=hash_bytes(rows.tobytes()),
                 script=hash_bytes(Path(__file__).read_bytes()), cpu_result=hash_bytes(native.tobytes()),
                 central=numerical, cpp=error, rays=[int(v[3].sum()) for v in golden],
                 early=[v[4] for v in golden], loss=[v[-1] for v in golden],
                 tolerances=dict(pred=PRED_TOL,grad=GRAD_TOL,param=PARAM_TOL))
    check("mlx.core" not in sys.modules, "Unexpected MLX")
    with (out/"oracle.json").open("x") as f:
        json.dump(proof,f,allow_nan=False,indent=2)
    print(json.dumps(proof))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    options = cli.parse_args()
    os.umask(0o077)
    preflight(options.root,options.out)
