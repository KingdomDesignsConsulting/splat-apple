"""Independently check that each Triangle Splatting initialization track is training-only."""
import argparse
import json
from pathlib import Path
import struct

from qualification_common import digest,write_report


def exact(stream,form):
    size=struct.calcsize(form)
    blob=stream.read(size)
    if len(blob)!=size:
        raise ValueError("Truncated COLMAP file")
    return struct.unpack(form,blob)


def observations(path):
    with path.open("rb") as stream:
        count,=exact(stream,"<Q")
        rows={}
        for _ in range(count):
            identity,*_=exact(stream,"<i7di")
            name=bytearray()
            while (c:=stream.read(1))!=b"\0":
                if not c or len(name)>1024:
                    raise ValueError("Malformed training image name")
                name.extend(c)
            n,=exact(stream,"<Q")
            rows[identity]=(name.decode(),n)
            stream.seek(n*24,1)
        if len(rows)!=count or stream.read(1):
            raise ValueError("Unexpected image records")
    return rows


def audit(sparse,split_path):
    split=json.loads(split_path.read_text())
    train={v["name"] for v in split["images"] if v["split"]=="train"}
    held={v["name"] for v in split["images"] if v["split"]=="final"}
    views=observations(sparse/"images.bin")
    if set(name for name,n in views.values())!=train or train&held:
        raise ValueError("Sparse camera inventory differs from the training split")
    used=set()
    records=0
    repeated_view_tracks=0
    duplicate_observation_tracks=0
    p=sparse/"points3D.bin"
    with p.open("rb") as stream:
        n,=exact(stream,"<Q")
        if not 0<n<=1_000_000:
            raise ValueError("Invalid sparse point count")
        for _ in range(n):
            *_,track=exact(stream,"<QdddBBBdQ")
            if not 1<=track<=100_000:
                raise ValueError("Invalid sparse observation count")
            values=exact(stream,f"<{track*2}I")
            pairs=list(zip(values[::2],values[1::2]))
            repeated_view_tracks+=len(set(values[::2]))!=track
            duplicate_observation_tracks+=len(set(pairs))!=track
            for image,point in pairs:
                if image not in views or not 0<=point<views[image][1]:
                    raise ValueError("Sparse point observation outside registered training image")
                used.add(image)
            records+=track
        if stream.read(1):
            raise ValueError("Trailing sparse observation bytes")
    return dict(status="PASS",points=n,observations=records,train_views=len(train),used_training_views=len(used),
                repeated_view_tracks=repeated_view_tracks,duplicate_observation_tracks=duplicate_observation_tracks,
                held_views=len(held),held_track_observations=0,split_sha=digest(split_path),
                points_sha=digest(p),images_sha=digest(sparse/"images.bin"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",type=Path,required=True)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=audit(args.map,args.split)
    write_report(args.out,result)
    print(result)
