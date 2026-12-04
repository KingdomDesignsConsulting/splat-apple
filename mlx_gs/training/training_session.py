"""Fixed-population experimental sessions and data-only Adam checkpoints."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from mlx_gs.training.differentiable import FIELDS,RATES,training_step


class Session:
    def __init__(self, params, identity):
        self.params = dict(params)
        self.identity = identity
        self.optimizers = {k:optim.Adam(rate) for k,rate in zip(FIELDS,RATES)}
        self.steps = 0

    def step(self, target, camera):
        snapshots={name:{k:(dict(v) if isinstance(v,dict) else v) for k,v in o.state.items()}
                   for name,o in self.optimizers.items()}
        try:
            updated,loss,image,gradients=training_step(self.params,self.optimizers,target,camera)
            state=[o.state for o in self.optimizers.values()]
            values=[loss,image,*updated.values(),*gradients.values()]
            values.extend(o.state[k][m] for k,o in self.optimizers.items() for m in ("m","v"))
            finite=mx.all(mx.stack([mx.all(mx.isfinite(x)) for x in values]))
            mx.eval(updated,loss,image,gradients,state,finite)
            if not finite.item():
                raise FloatingPointError("Nonfinite training state")
        except BaseException:
            for name,state in snapshots.items():
                self.optimizers[name].state=state
            raise
        self.params=updated
        self.steps+=1
        return loss,image,gradients

    def save(self, path):
        if not self.steps:
            raise ValueError("Save requires an initialized optimizer")
        path=Path(path)
        header=json.dumps(dict(version=1,identity=self.identity,steps=self.steps,
                               population=self.params["means"].shape[0],rates=RATES),
                          sort_keys=True).encode()
        fields={"metadata":np.frombuffer(header,dtype=np.uint8)}
        for k in FIELDS:
            fields["parameter_"+k]=np.asarray(self.params[k])
            for moment in ("m","v"):
                fields[moment+"_"+k]=np.asarray(self.optimizers[k].state[k][moment])
        with NamedTemporaryFile(dir=path.parent,prefix=".splat-checkpoint-",delete=False) as tmp:
            name=tmp.name
            try:
                np.savez(tmp,**fields)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.link(name,path)
            finally:
                os.unlink(name)

    @classmethod
    def load(cls,path,identity):
        path=Path(path)
        if path.stat().st_size>32*1024*1024:
            raise ValueError("Checkpoint exceeds the experimental file bound")
        with ZipFile(path) as archive:
            entries=archive.infolist()
            if len(entries)!=16 or sum(e.file_size for e in entries)>32*1024*1024:
                raise ValueError("Unexpected checkpoint archive size")
        with np.load(path,allow_pickle=False) as data:
            expected={"metadata",*(p+"_"+k for p in ("parameter","m","v") for k in FIELDS)}
            if set(data.files)!=expected or len(data.files)!=len(expected):
                raise ValueError("Unexpected checkpoint fields")
            if data["metadata"].dtype!=np.uint8 or data["metadata"].size>4096:
                raise ValueError("Unexpected checkpoint metadata")
            header=json.loads(data["metadata"].tobytes())
            if (header.get("version")!=1 or header.get("identity")!=identity or header.get("rates")!=list(RATES)
                    or type(header.get("steps")) is not int or not 0<header["steps"]<2**31
                    or type(header.get("population")) is not int or not 0<header["population"]<=8192):
                raise ValueError("Checkpoint identity or optimizer protocol mismatch")
            n=header["population"]
            shapes=dict(zip(FIELDS,((n,3),(n,3),(n,4),(n,1),(n,1,3))))
            arrays={}
            for prefix in ("parameter","m","v"):
                for k in FIELDS:
                    value=data[prefix+"_"+k]
                    if value.shape!=shapes[k] or value.dtype!=np.float32 or not np.isfinite(value).all():
                        raise ValueError("Invalid checkpoint parameter or optimizer tensor")
                    if prefix=="v" and np.any(value<0):
                        raise ValueError("Invalid negative second moment")
                    arrays[prefix,k]=mx.array(value)
        restored=cls({k:arrays["parameter",k] for k in FIELDS},identity)
        restored.steps=header["steps"]
        for k,rate in zip(FIELDS,RATES):
            restored.optimizers[k].state={
                "step":mx.array(restored.steps,dtype=mx.uint64),
                "learning_rate":mx.array(rate,dtype=mx.float32),
                k:{"m":arrays["m",k],"v":arrays["v",k]},
            }
        return restored
