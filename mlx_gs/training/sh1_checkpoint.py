"""Integrity-checked SH1 sidecar envelope over the frozen version-two codec."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import mlx.core as mx
import numpy as np

from mlx_gs.training import practical_checkpoint as checkpoint
from mlx_gs.training.practical_session import PracticalSession

MAX_ROWS = 8192
MAX_BYTES = 8 * 2**20
EXTRA = ("parameter_sh_coeffs", "m_sh_coeffs", "v_sh_coeffs")
BASE = "population-v2.splat"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def save(path, session):
    """Publish a new file with a DC-only v2 base and separate SH1 tensors."""
    path = Path(path)
    n = len(session.ids)
    if not 0 < n <= MAX_ROWS or not session.steps:
        raise ValueError("SH1 checkpoint requires an initialized, bounded population")
    runtime = dict(policy=asdict(session.policy), sampler_order=list(session.sampler_order),
                   seed=session.seed, next_id=session.next_id, edits=session.edits,
                   rng=session.rng.bit_generator.state)
    arrays = dict(ids=session.ids, parents=session.parents, score=session.score, observations=session.observations)
    for name in checkpoint.FIELDS:
        arrays["parameter_"+name] = session.params[name]
        for key,value in session.optimizers[name].state[name].items():
            arrays[key+"_"+name] = value
    members = {}
    for name in EXTRA:
        value = np.asarray(arrays[name])
        checkpoint.verify_array(name,value,(n,4,3),np.dtype("<f4"))
        members[name] = np.ascontiguousarray(value[:,1:,:]).tobytes()
        arrays[name] = value[:,:1,:]
    with TemporaryDirectory(prefix="splat-sh1-dc-") as scratch:
        baseline = Path(scratch)/BASE
        checkpoint.save(baseline,session.identity,session.steps,runtime,arrays)
        members[BASE]=baseline.read_bytes()
    header = dict(version=1,degree=1,rows=n,identity=session.identity,
                  checksums={name:sha(value) for name,value in members.items()})
    with NamedTemporaryFile(dir=path.parent,prefix=".splat-sh1-",delete=False) as stream:
        temporary=stream.name
        try:
            with ZipFile(stream,"w",compression=ZIP_STORED) as archive:
                archive.writestr("metadata.json",json.dumps(header,sort_keys=True,allow_nan=False))
                for name,value in members.items():
                    archive.writestr(name,value)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary,path)
            directory = os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            os.unlink(temporary)


def load(path, identity):
    """Recover full SH1 coefficients, Adam moments, and the frozen population state."""
    path=Path(path)
    if path.stat().st_size>MAX_BYTES:
        raise ValueError("SH1 checkpoint exceeds the file bound")
    expected={BASE,"metadata.json",*EXTRA}
    with ZipFile(path) as archive:
        entries=archive.infolist()
        if (len(entries)!=len(expected) or {item.filename for item in entries}!=expected
                or any(item.compress_type!=ZIP_STORED for item in entries)
                or sum(item.file_size for item in entries)>MAX_BYTES
                or archive.getinfo("metadata.json").file_size>4096):
            raise ValueError("Unexpected SH1 checkpoint archive entries")
        header=json.loads(archive.read("metadata.json"))
        if (type(header) is not dict or set(header)!={"version","degree","rows","identity","checksums"}
                or type(header["version"]) is not int or header["version"]!=1
                or type(header["degree"]) is not int or header["degree"]!=1
                or header["identity"]!=identity or type(header["rows"]) is not int
                or not 0<header["rows"]<=MAX_ROWS or type(header["checksums"]) is not dict
                or set(header["checksums"])!={BASE,*EXTRA}):
            raise ValueError("Invalid SH1 checkpoint metadata")
        n=header["rows"]
        if any(archive.getinfo(name).file_size!=36*n for name in EXTRA):
            raise ValueError("Invalid SH1 checkpoint tensor size")
        members={name:archive.read(name) for name in (BASE,*EXTRA)}
    if any(sha(data)!=header["checksums"][name] for name,data in members.items()):
        raise ValueError("SH1 checkpoint checksum mismatch")
    blocks={}
    for name in EXTRA:
        blocks[name]=np.frombuffer(members[name],dtype="<f4").reshape(n,3,3)
        checkpoint.verify_array(name,blocks[name],(n,3,3),np.dtype("<f4"))
    with TemporaryDirectory(prefix="splat-sh1-restore-") as scratch:
        baseline=Path(scratch)/BASE
        baseline.write_bytes(members[BASE])
        session=PracticalSession.load(baseline,identity)
    if len(session.ids)!=n:
        raise ValueError("SH1 and DC populations differ")
    session.params["sh_coeffs"]=mx.concatenate(
        (session.params["sh_coeffs"],mx.array(blocks[EXTRA[0]])),axis=1)
    adam=session.optimizers["sh_coeffs"]
    moments=adam.state["sh_coeffs"]
    adam.state={**adam.state,"sh_coeffs":{key:mx.concatenate((moments[key],mx.array(blocks["%s_sh_coeffs"%key])),axis=1)
                                       for key in ("m","v")}}
    return session
