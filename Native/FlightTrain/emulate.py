"""Test the numerical source on CPU by substituting MSL annotations with Clang vector types.
Does not compile MSL or certify GPU execution."""
from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
import oracle as o

HEADER = """
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
using namespace std;
using uint=unsigned;
using float2=float __attribute__((ext_vector_type(2)));
using float3=float __attribute__((ext_vector_type(3)));
using float4=float __attribute__((ext_vector_type(4)));
float dot(float3 x,float3 y) { return x.x*y.x+x.y*y.y+x.z*y.z; }
#define kernel
#define device
#define constant const
#define float2(...) ((float2){__VA_ARGS__})
#define float3(...) ((float3){__VA_ARGS__})
#define float4(...) ((float4){__VA_ARGS__})
"""
DRIVER = """
int main() {
    static Row rows[N];
    static Ellipse proj[N];
    static Grad g[N], partial[P*N];
    static float4 img[P], rays[P*N];
    static float target[P*3],support[P*N];
    static uint tiles[12], order[N];
    static_assert(sizeof(Grad)==32 && sizeof(Row)==64);
    if(fread(rows,sizeof(Row),N,stdin)!=N || fread(target,4,P*3,stdin)!=P*3) return 1;
    for(uint i=0;i<N;i++)order[i]=i;
    sort(order,order+N,[](uint i,uint j){return rows[i].center.z==rows[j].center.z?i>j:rows[i].center.z<rows[j].center.z;});
    for(uint s=1;s<=10;s++) {
        for(uint i=0;i<N;i++)project_rows(rows,proj,i);
        for(uint i=0;i<12;i++)cover_tiles(proj,tiles,i);
        for(uint i=0;i<P;i++)forward_rgb(rows,proj,tiles,order,img,rays,support,i);
        for(uint i=0;i<P;i++)pullback(rows,order,img,rays,target,partial,i);
        for(uint i=0;i<N;i++)accumulate_rows(partial,g,s,i);
        for(uint i=0;i<N;i++)optimize_rows(rows,g,s,i);
        fwrite(img,sizeof(img),1,stdout); fwrite(g,sizeof(g),1,stdout);
        fwrite(rows,sizeof(rows),1,stdout); fwrite(support,sizeof(support),1,stdout);
    }
}
"""

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    msl=Path(__file__).with_name("Train.metal").read_text()
    body=re.sub(r"\[\[.*?\]\]", "", msl[msl.index("constant uint"):])
    rows,target=o.fixture(args.root)
    with tempfile.TemporaryDirectory() as folder:
        src=Path(folder)/"emulate.cpp"
        exe=Path(folder)/"emulate"
        src.write_text(HEADER+body+DRIVER)
        subprocess.run(["/usr/bin/clang++","-O3","-std=c++17","-ffp-contract=off",src,"-o",exe],check=True,timeout=30)
        data=subprocess.check_output([exe],input=rows.tobytes()+target.tobytes(),timeout=15)
    proof=o.assess(data,o.simulate(rows,target))
    print("CPU-only source emulation",o.hash_bytes(data))
    print("Maximum absolute errors", {k:max(e[k]["max_abs"] for e in proof) for k in ("image","grad","state")})
    for offset in [0,4*o.P,4*o.P+8*o.N,o.FRAME-1]:
        broken=np.frombuffer(data,dtype="<f4").copy()
        broken[offset]+=1
        try:
            o.assess(broken.tobytes(),o.simulate(rows,target))
        except ValueError:
            continue
        raise ValueError("Corrupt trace accepted")
    print("PASS 4 mutated trace refusals")
