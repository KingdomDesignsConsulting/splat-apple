"""Stable, bounded population remapping for an experimental fixed-schema optimizer."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Edit:
    rows: np.ndarray
    ids: np.ndarray
    survivors: int
    next_id: int


def plan(ids, prune, parents, next_id, maximum):
    ids=np.asarray(ids)
    removed=np.asarray(prune)
    parents=np.asarray(parents)
    if (ids.dtype!=np.int64 or ids.ndim!=1 or removed.dtype!=np.bool_ or removed.shape!=ids.shape
            or parents.dtype!=np.int64 or parents.ndim!=1 or type(next_id) is not int
            or type(maximum) is not int or maximum<1 or len(ids)<1
            or np.unique(ids).size!=len(ids) or np.any(ids<0)
            or not int(ids.max())<next_id<=np.iinfo(np.int64).max):
        raise ValueError("Malformed population identity or plan")
    if np.any((parents<0)|(parents>=len(ids))) or np.unique(parents).size!=len(parents) or np.any(removed[parents]):
        raise ValueError("Invalid clone parent")
    survivors=np.flatnonzero(~removed)
    size=len(survivors)+len(parents)
    if size<1 or size>maximum or next_id+len(parents)>np.iinfo(np.int64).max:
        raise ValueError("Population plan exceeds bounds")
    return Edit(np.concatenate((survivors,parents)),
                np.concatenate((ids[survivors],np.arange(next_id,next_id+len(parents),dtype=np.int64))),
                len(survivors),next_id+len(parents))


def remap(mx,params,states,edit):
    """Copy survivor moments. Allocate zero moments for newly identified rows."""
    index=mx.array(edit.rows.astype(np.int32))
    suffix=len(edit.rows)-edit.survivors
    reference=next(iter(params.values())).shape[0]
    if set(states)!=set(params) or any(
        p.shape[0]!=reference or states[k][m].shape!=p.shape
        for k,p in params.items() for m in ("m","v")
    ):
        raise ValueError("Misaligned parameter and optimizer inputs")
    updated={k:p[index] for k,p in params.items()}
    new_states={}
    for k,values in states.items():
        new_states[k]={m:mx.concatenate((values[m][index[:edit.survivors]],
                          mx.zeros((suffix,*values[m].shape[1:]),dtype=values[m].dtype)))
                       for m in ("m","v")}
    return updated,new_states
