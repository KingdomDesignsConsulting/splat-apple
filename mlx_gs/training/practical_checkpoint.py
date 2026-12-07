"""Bounded, data-only version-two checkpoints for SH0 population training."""
import hashlib
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np


FIELDS=("means","scales","quaternions","opacities","sh_coeffs")
RATES=(.00016,.005,.001,.05,.0025)
MAX_ROWS=100_000
MAX_HEADER=16_384
MAGIC=b"SPLATGS2"
SHAPES=((3,),(3,),(4,),(1,),(1,3))


def layout(n):
    values={prefix+"_"+field:((n,*shape),np.dtype("<f4"))
            for prefix in ("parameter","m","v")
            for field,shape in zip(FIELDS,SHAPES)}
    values.update(ids=((n,),np.dtype("<i8")),parents=((n,),np.dtype("<i8")),
                  score=((n,),np.dtype("<f4")),observations=((n,),np.dtype("<u4")))
    return values


def metadata(identity,steps,n,runtime):
    if (type(identity) is not str or not 0<len(identity)<=512 or type(steps) is not int
            or not 0<steps<2**31 or type(n) is not int or not 0<n<=MAX_ROWS or type(runtime) is not dict):
        raise ValueError("Invalid checkpoint identity or bounds")
    return dict(version=2,identity=identity,steps=steps,population=n,rates=list(RATES),sh=0,runtime=runtime)


def verify_array(name,value,shape,dtype):
    if value.dtype!=dtype or value.shape!=shape or not np.isfinite(value).all():
        raise ValueError(f"Unexpected checkpoint tensor {name}")
    if (name.startswith("v_") or name=="score") and np.any(value<0):
        raise ValueError(f"Negative checkpoint tensor {name}")


def verify_ids(arrays,runtime):
    ids,parents=arrays["ids"],arrays["parents"]
    next_id=runtime.get("next_id")
    if (np.any(ids<0) or np.any(ids[1:]<=ids[:-1]) or np.any(parents < -1)
            or np.any(parents>=ids) or type(next_id) is not int
            or not int(ids[-1])<next_id<2**63):
        raise ValueError("Invalid checkpoint population lineage")


def save(path,identity,steps,runtime,arrays):
    """Publish a new file atomically after validating its exact bounded layout."""
    path=Path(path)
    header=metadata(identity,steps,len(arrays["ids"]),runtime)
    shapes=layout(header["population"])
    if set(shapes)!=set(arrays):
        raise ValueError("Unexpected checkpoint fields")
    tensors={}
    checksums={}
    for name,(shape,dtype) in shapes.items():
        value=np.asarray(arrays[name])
        verify_array(name,value,shape,dtype)
        value=np.ascontiguousarray(value)
        tensors[name]=value
        checksums[name]=hashlib.sha256(memoryview(value).cast("B")).hexdigest()
    verify_ids(tensors,runtime)
    header["checksums"]=checksums
    encoded=json.dumps(header,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if len(encoded)>MAX_HEADER:
        raise ValueError("Checkpoint metadata too large")
    with NamedTemporaryFile(dir=path.parent,prefix=".splat-population-",delete=False) as stream:
        temporary=stream.name
        try:
            stream.write(MAGIC+struct.pack("<I",len(encoded))+hashlib.sha256(encoded).digest()+encoded)
            for value in tensors.values():
                stream.write(memoryview(value).cast("B"))
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary,path)
            directory=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            os.unlink(temporary)


def read_exact(stream,length):
    block=stream.read(length)
    if len(block)!=length:
        raise ValueError("Truncated population checkpoint")
    return block


def load(path,identity):
    """Validate byte bounds and identities before exposing checkpoint tensors."""
    with Path(path).open("rb") as stream:
        if read_exact(stream,len(MAGIC))!=MAGIC:
            raise ValueError("Unsupported population checkpoint format")
        size=struct.unpack("<I",read_exact(stream,4))[0]
        if not 0<size<=MAX_HEADER:
            raise ValueError("Unexpected checkpoint header size")
        header_sha=read_exact(stream,32)
        encoded=read_exact(stream,size)
        if hashlib.sha256(encoded).digest()!=header_sha:
            raise ValueError("Checkpoint metadata hash mismatch")
        header=json.loads(encoded)
        if type(header) is not dict or set(header)!={"version","identity","steps","population","rates","sh","runtime","checksums"}:
            raise ValueError("Unexpected checkpoint metadata")
        expected=metadata(identity,header["steps"],header["population"],header["runtime"])
        hashes=header.pop("checksums")
        if header!=expected:
            raise ValueError("Checkpoint identity or optimizer protocol mismatch")
        layout_for_rows=layout(expected["population"])
        if (type(hashes) is not dict or set(hashes)!=set(layout_for_rows)
                or any(type(value) is not str or len(value)!=64 for value in hashes.values())):
            raise ValueError("Unexpected checkpoint checksums")
        size_expected=sum(int(np.prod(shape))*dtype.itemsize for shape,dtype in layout_for_rows.values())
        if os.fstat(stream.fileno()).st_size != stream.tell()+size_expected:
            raise ValueError("Unexpected checkpoint payload size")
        arrays={}
        for name,(shape,dtype) in layout_for_rows.items():
            payload=read_exact(stream,int(np.prod(shape))*dtype.itemsize)
            if hashlib.sha256(payload).hexdigest()!=hashes[name]:
                raise ValueError(f"Checkpoint tensor hash mismatch: {name}")
            value=np.frombuffer(payload,dtype=dtype).reshape(shape)
            verify_array(name,value,shape,dtype)
            arrays[name]=value
    verify_ids(arrays,expected["runtime"])
    return expected,arrays
