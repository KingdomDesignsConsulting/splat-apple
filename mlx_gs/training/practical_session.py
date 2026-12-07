"""Opt-in repeated SH0 population training over the Phase 230 renderer."""
from dataclasses import asdict, dataclass

import mlx.core as mx
import numpy as np

from mlx_gs.training.adaptive_session import AdaptiveSession
from mlx_gs.training import practical_checkpoint as checkpoint


@dataclass(frozen=True)
class PopulationPolicy:
    interval: int = 120
    growth: int = 128
    min_points: int = 128
    max_points: int = 8192
    prune_opacity: float = .02
    split_scale: float = .075

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.interval,self.growth,self.min_points,self.max_points))
                or not 1<=self.interval<=4096 or not 0<=self.growth<=2048
                or not 1<=self.min_points<=self.max_points<=checkpoint.MAX_ROWS
                or not 0<=self.prune_opacity<1 or not .001<=self.split_scale<=1):
            raise ValueError("Invalid population policy")


def planar_logits(opacity):
    probability=np.clip(opacity,1e-6,1-1e-6)
    return np.log(probability/(1-probability))


def rotate(q,offset):
    length=np.linalg.norm(q,axis=1,keepdims=True)
    if not np.all(np.isfinite(length)) or (length<=1e-8).any():
        raise FloatingPointError("Invalid split orientation")
    q=q/length
    a=2*np.cross(q[:,1:],offset)
    return offset+q[:,:1]*a+np.cross(q[:,1:],a)


class PracticalSession(AdaptiveSession):
    """Keep sampler state, identity, moments and population lineage recoverable."""

    def __init__(self,params,identity,policy,sampler_order,seed):
        super().__init__(params,identity)
        n=len(params["means"])
        order=tuple(sampler_order)
        if (not isinstance(policy,PopulationPolicy) or not policy.min_points<=n<=policy.max_points
                or not 0<len(order)<=512 or len(set(order))!=len(order)
                or any(type(i) is not int or not 0<=i<8192 for i in order)
                or type(seed) is not int or not 0<=seed<2**63):
            raise ValueError("Invalid population, seed or sampler")
        self.policy,self.sampler_order,self.seed=policy,order,seed
        self.ids=np.arange(n,dtype=np.int64)
        self.parents=np.full(n,-1,dtype=np.int64)
        self.next_id=n
        self.score=mx.zeros((n,),dtype=mx.float32)
        self.observations=mx.zeros((n,),dtype=mx.uint32)
        self.rng=np.random.default_rng(seed)
        self.edits=0
        self.last_edit=None

    def next_view(self):
        return self.sampler_order[self.steps % len(self.sampler_order)]

    def step(self,target,camera):
        loss,image,gradients=super().step(target,camera)
        if self.policy.growth:
            score=mx.sum(mx.square(gradients["means"]),axis=-1)
            self.score=self.score+score
            self.observations=self.observations+(score>0).astype(mx.uint32)
            mx.eval(self.score,self.observations)
            if self.steps%self.policy.interval==0:
                self.last_edit=self.scheduled_edit()
        return loss,image,gradients

    def scheduled_edit(self):
        """Use observed 3D position gradients as a deterministic ranking proxy."""
        n=len(self.ids)
        opacity=np.asarray(mx.sigmoid(self.params["opacities"]))[:,0]
        score=np.asarray(self.score)
        observations=np.asarray(self.observations)
        if not np.isfinite(score).all():
            raise FloatingPointError("Nonfinite densification score")
        low=np.flatnonzero(opacity<self.policy.prune_opacity)
        low=low[np.argsort(opacity[low],kind="stable")][:min(n-self.policy.min_points,self.policy.growth)]
        ranks=score/np.maximum(observations,1)
        ranks[low]=-1
        eligible=np.argsort(-ranks,kind="stable")
        count=min(self.policy.growth,self.policy.max_points-n+len(low))
        eligible=eligible[ranks[eligible]>0][:count]
        large=np.exp(np.asarray(self.params["scales"])[eligible]).max(axis=1)>self.policy.split_scale
        return self.apply_edit(eligible[~large],eligible[large],low)

    def apply_edit(self,clone,split,prune,*,validate=None):
        """Stage new arrays and RNG state, then commit only after validation."""
        groups=[np.asarray(rows) for rows in (clone,split,prune)]
        if not self.steps or any(rows.ndim!=1 or (rows.size and rows.dtype.kind not in "iu") for rows in groups):
            raise ValueError("Invalid population edit")
        clone,split,prune=(rows.astype(np.int64) for rows in groups)
        groups=(clone,split,prune)
        select=np.concatenate(groups)
        before=len(self.ids)
        after=before+len(clone)+len(split)-len(prune)
        children=len(clone)+2*len(split)
        if (np.any(select<0) or np.any(select>=before) or np.unique(select).size!=select.size
                or not self.policy.min_points<=after<=self.policy.max_points
                or self.next_id+children>=2**63):
            raise ValueError("Population edit violates identity or capacity")
        if not select.size:
            self.score,self.observations=mx.zeros_like(self.score),mx.zeros_like(self.observations)
            return None
        mask=np.ones(before,dtype=bool)
        mask[np.concatenate((split,prune))]=False
        surviving=np.flatnonzero(mask)
        child_rows=np.concatenate((clone,np.repeat(split,2)))
        index=mx.array(np.concatenate((surviving,child_rows)).astype(np.int32))
        survivor_index=index[:len(surviving)]
        ids=np.concatenate((self.ids[surviving],np.arange(self.next_id,self.next_id+children,dtype=np.int64)))
        parents=np.concatenate((self.parents[surviving],self.ids[child_rows]))
        staged_rng=np.random.default_rng()
        staged_rng.bit_generator.state=self.rng.bit_generator.state

        params={name:value[index] for name,value in self.params.items()}
        if children:
            opacity=np.asarray(mx.sigmoid(self.params["opacities"]))
            remain=opacity[surviving].copy()
            half=opacity[child_rows]*.5
            remain[np.searchsorted(surviving,clone)] = opacity[clone]*.5
            changed=mx.array(planar_logits(np.concatenate((remain,half))).astype(np.float32))
            # Preserve the exact original logit for unmodified survivors.
            untouched=np.concatenate((~np.isin(surviving,clone),np.zeros(children,dtype=bool)))
            logits=self.params["opacities"][index]
            params["opacities"]=mx.where(mx.array(untouched[:,None]),logits,changed)
        if len(split):
            k=2*len(split)
            scales=np.asarray(params["scales"][-k:])
            orientations=np.asarray(params["quaternions"][-k:])
            displacement=staged_rng.normal(size=scales.shape).astype(np.float32)*np.exp(scales)*.5
            params["means"]=mx.concatenate((params["means"][:-k],params["means"][-k:]+mx.array(rotate(orientations,displacement))))
            params["scales"]=mx.concatenate((params["scales"][:-k],params["scales"][-k:]-float(np.log(1.6))))

        states={}
        for name,opt in self.optimizers.items():
            moments=opt.state[name]
            mapped={key:mx.concatenate((value[survivor_index],mx.zeros((children,*value.shape[1:]),dtype=value.dtype)))
                    for key,value in moments.items()}
            states[name]={**opt.state,name:mapped}
        stats=(mx.zeros((after,),dtype=mx.float32),mx.zeros((after,),dtype=mx.uint32))
        valid=mx.all(mx.stack([mx.all(mx.isfinite(p)) for p in params.values()]))
        mx.eval(params,states,stats,valid)
        if not valid.item():
            raise FloatingPointError("Nonfinite Gaussian after population edit")
        if validate is not None:
            validate(params,states,ids)

        for name,state in states.items():
            self.optimizers[name].state=state
        self.params,self.ids,self.parents=params,ids,parents
        self.next_id+=children
        self.rng=staged_rng
        self.score,self.observations=stats
        self.edits+=1
        return dict(step=self.steps,before=before,after=after,cloned=len(clone),split=len(split),
                    pruned=len(prune),next_id=self.next_id)

    def save(self,path):
        if not self.steps:
            raise ValueError("Save requires an initialized optimizer")
        runtime=dict(policy=asdict(self.policy),sampler_order=list(self.sampler_order),seed=self.seed,
                     next_id=self.next_id,edits=self.edits,rng=self.rng.bit_generator.state)
        arrays=dict(ids=self.ids,parents=self.parents,score=self.score,observations=self.observations)
        for name in checkpoint.FIELDS:
            arrays["parameter_"+name]=self.params[name]
            for key,value in self.optimizers[name].state[name].items():
                arrays[key+"_"+name]=value
        checkpoint.save(path,self.identity,self.steps,runtime,arrays)

    @classmethod
    def load(cls,path,identity):
        header,arrays=checkpoint.load(path,identity)
        runtime=header["runtime"]
        if (set(runtime)!={"policy","sampler_order","seed","next_id","edits","rng"}
                or type(runtime["edits"]) is not int or not 0<=runtime["edits"]<=header["steps"]):
            raise ValueError("Unexpected population checkpoint state")
        params={name:mx.array(arrays["parameter_"+name]) for name in checkpoint.FIELDS}
        session=cls(params,identity,PopulationPolicy(**runtime["policy"]),runtime["sampler_order"],runtime["seed"])
        session.steps=header["steps"]
        for name,rate in zip(checkpoint.FIELDS,checkpoint.RATES):
            session.optimizers[name].state=dict(step=mx.array(session.steps,dtype=mx.uint64),
                learning_rate=mx.array(rate,dtype=mx.float32),
                **{name:{key:mx.array(arrays[key+"_"+name]) for key in ("m","v")}})
        session.ids,session.parents=arrays["ids"],arrays["parents"]
        session.score,session.observations=mx.array(arrays["score"]),mx.array(arrays["observations"])
        session.next_id,session.edits=runtime["next_id"],runtime["edits"]
        session.rng.bit_generator.state=runtime["rng"]
        return session
