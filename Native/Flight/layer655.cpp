// P655. Last two fields are original row and camera depth.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using Row = std::array<double,13>;
using Layer = std::array<double,17>; // trans, front, surface, rear, shell, isolated surface alpha, broad rear, broad shell, frontRGB, surfaceRGB, deepRGB
int main(int argc,char** argv){
    if(argc!=4) return 2;
    const int w=std::atoi(argv[1]),h=std::atoi(argv[2]),limit=std::atoi(argv[3]);
    if(w<1||w>1920||h<1||h>1080||limit<1||limit>330000) return 2;
    std::vector<int> lookup(w*h,-1);
    std::vector<double> depth(limit);
    for(int i=0;i<limit;++i){
        double pair[2];
        if(std::fread(pair,sizeof(double),2,stdin)!=2 || !(pair[0]>=0 && pair[0]<w*h &&
            pair[0]==std::floor(pair[0]) && pair[1]>.04 && pair[1]<100)) return 3;
        int at=int(pair[0]);
        if(lookup[at]!=-1) return 3;
        lookup[at]=i;
        depth[i]=pair[1];
    }
    // Extra target RGB and region values, one per certified query.
    std::vector<std::array<double,4>> targets(limit);
    if(std::fread(targets.data(),sizeof(targets[0]),limit,stdin)!=limit) return 3;
    for(const auto& item:targets){
        for(int k=0;k<3;++k) if(!(item[k]>=0 && item[k]<=255)) return 3;
        if(!(item[3]>=1&&item[3]<=6&&std::floor(item[3])==item[3]))return 3;
    }
    std::vector<Row> rows;
    bool seen[350000]={};
    Row r;
    for(;;){
        auto n=std::fread(&r,1,sizeof(r),stdin);
        if(!n && std::feof(stdin)) break;
        if(n!=sizeof(r)) return 3;
        for(double x:r) if(!std::isfinite(x)) return 4;
        if(r[11]<0||r[11]>=350000||r[11]!=std::floor(r[11])||seen[int(r[11])]||
           r[12]<=.01) return 5;
        seen[int(r[11])]=true;
        rows.push_back(r);
    }
    std::vector<unsigned char> image(3*w*h,0);
    std::vector<Layer> trace(limit);
    for(auto& p:trace) p[0]=1;
    std::vector<std::array<double,3>> full(limit),front(limit);
    std::vector<std::array<double,6>> scores(350000);
    long long work=0;
    for(int reverse=0;reverse<2;++reverse){
        long long boxes=0;
        for(size_t j=0;j<rows.size();++j){
            const Row &row=rows[reverse?rows.size()-1-j:j];
            const auto [u,v,a,b,c,ex,ey,red,green,blue,opacity,id,z]=row;
            const double det=a*c-b*b;
            if(!(det>0&&a>0&&ex>=0&&ex<=128&&ey>=0&&ey<=128&&u>=-128&&u<=w+128&&v>=-128&&v<=h+128)) return 6;
            for(int i=7;i<11;++i) if(row[i]<0||row[i]>1) return 6;
            const int l=std::max(0,int(std::ceil(u-ex))),rt=std::min(w-1,int(std::floor(u+ex)));
            const int t=std::max(0,int(std::ceil(v-ey))),bt=std::min(h-1,int(std::floor(v+ey)));
            if(rt<l||bt<t) continue;
            boxes+=(rt-l+1)*(bt-t+1);
            work=boxes;
            if(boxes>48000000) return 7;
            for(int y=t;y<=bt;++y) for(int x=l;x<=rt;++x){
                double dx=x-u,dy=y-v,d2=(c*dx*dx-2*b*dx*dy+a*dy*dy)/det;
                if(d2>3.33*3.33) continue;
                double alpha=std::min(.99,opacity*std::exp(-.5*d2));
                if(alpha<1./255) continue;
                int i=y*w+x;
                if(!reverse){
                    for(int k=0;k<3;++k){
                        int j=lookup[i];
                        if(j>=0) full[j][k]=full[j][k]*(1-alpha)+255*row[k+7]*alpha;
                        auto& old=image[3*i+k];
                        old=static_cast<unsigned char>(std::nearbyint(old*(1-alpha)+255*row[k+7]*alpha));
                    }
                    continue;
                }
                int key=lookup[i];
                if(key<0) continue;
                auto& p=trace[key];
                double weight=alpha*p[0];
                auto& score=scores[int(id)];
                int tag=int(targets[key][3]);
                bool eligible=(tag<=3 && z>=.94*depth[key] && z<=1.06*depth[key] && id<330000);
                if(eligible) score[tag-1]+=weight;
                else score[3]+=weight;
                for(int k=0;k<3;++k){
                    double color=255*row[k+7];
                    if(eligible && alpha<.99){
                        double d=(front[key][k]+p[0]*color-full[key][k])*(alpha/opacity)/(1-alpha);
                        double e=std::clamp(targets[key][k]-image[3*i+k],-24.,24.);
                        score[4]+=e*d;
                        score[5]+=d*d;
                    }
                    front[key][k]+=color*weight;
                }
                p[0]*=1-alpha;
                int layer=id>=330000?4:z<.94*depth[key]?1:z>1.06*depth[key]?3:2;
                p[layer]+=weight;
                if(layer==2) p[5]+=alpha*(1-p[5]);
                if(layer>=3 && 4*ex*ey>=144) p[layer+3]+=weight;
                int offset=layer==1?8:layer==2?11:14;
                for(int k=0;k<3;++k) p[offset+k]+=255*weight*row[7+k];
            }
        }
    }
    for(int i=0;i<limit;++i) for(int k=0;k<3;++k)
        if(!(std::abs(front[i][k]-full[i][k])<1e-7))return 9;
    if(std::fwrite(scores.data(),sizeof(scores[0]),scores.size(),stdout)!=scores.size())return 8;
    if(std::fwrite(image.data(),1,image.size(),stdout)!=image.size()||
       std::fwrite(trace.data(),sizeof(Layer),trace.size(),stdout)!=trace.size()) return 8;
    std::fprintf(stderr,"%lld\n",work);
}

