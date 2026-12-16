// P615 CPU observer. Packet is the P614 projected row plus original ID and history flag.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using Row = std::array<double,13>;
struct Pixel {
    double trans=1, sparse=0, interior=0, shell=0, historical=0, edge=0, best=0, id=-1;
};
static_assert(sizeof(Pixel)==8*sizeof(double));
int main(int argc,char** argv){
    if(argc!=4) return 2;
    const int w=std::atoi(argv[1]),h=std::atoi(argv[2]),limit=std::atoi(argv[3]);
    if(w<1||w>1280||h<1||h>720||limit<1||limit>330000) return 2;
    std::vector<Row> rows;
    bool seen[350000]={};
    Row r;
    for(;;){
        auto n=std::fread(&r,1,sizeof(r),stdin);
        if(!n && std::feof(stdin)) break;
        if(n!=sizeof(r)) return 3;
        for(double x:r) if(!std::isfinite(x)) return 4;
        if(r[11]<0||r[11]>=350000||r[11]!=std::floor(r[11])||seen[int(r[11])]||
           (r[12]!=0&&r[12]!=1)) return 5;
        seen[int(r[11])]=true;
        rows.push_back(r);
    }
    std::vector<unsigned char> image(3*w*h,0);
    std::vector<Pixel> trace(w*h);
    std::vector<double> mass(350000,0);
    for(int reverse=0;reverse<2;++reverse){
        long long boxes=0;
        for(size_t j=0;j<rows.size();++j){
            const Row &row=rows[reverse?rows.size()-1-j:j];
            const auto [u,v,a,b,c,ex,ey,red,green,blue,opacity,id,flag]=row;
            const double det=a*c-b*b;
            if(!(det>0&&a>0&&ex>=0&&ex<=128&&ey>=0&&ey<=128&&u>=-128&&u<=w+128&&v>=-128&&v<=h+128)) return 6;
            for(int i=7;i<11;++i) if(row[i]<0||row[i]>1) return 6;
            const int l=std::max(0,int(std::ceil(u-ex))),rt=std::min(w-1,int(std::floor(u+ex)));
            const int t=std::max(0,int(std::ceil(v-ey))),bt=std::min(h-1,int(std::floor(v+ey)));
            if(rt<l||bt<t) continue;
            boxes+=(rt-l+1)*(bt-t+1);
            if(boxes>48000000) return 7;
            for(int y=t;y<=bt;++y) for(int x=l;x<=rt;++x){
                double dx=x-u,dy=y-v,d2=(c*dx*dx-2*b*dx*dy+a*dy*dy)/det;
                if(d2>3.33*3.33) continue;
                double alpha=std::min(.99,opacity*std::exp(-.5*d2));
                if(alpha<1./255) continue;
                int i=y*w+x;
                if(!reverse){
                    for(int k=0;k<3;++k){
                        auto& old=image[3*i+k];
                        old=static_cast<unsigned char>(std::nearbyint(old*(1-alpha)+255*row[k+7]*alpha));
                    }
                    continue;
                }
                Pixel& p=trace[i];
                double weight=alpha*p.trans;
                p.trans*=1-alpha;
                mass[int(id)]+=weight;
                (id<limit?p.sparse:id<330000?p.interior:p.shell)+=weight;
                if(flag) p.historical+=weight;
                if((x==l&&l>0)||(x==rt&&rt<w-1)||(y==t&&t>0)||(y==bt&&bt<h-1)) p.edge+=weight;
                if(weight>p.best){p.best=weight;p.id=id;}
            }
        }
    }
    if(std::fwrite(image.data(),1,image.size(),stdout)!=image.size()||
       std::fwrite(trace.data(),sizeof(Pixel),trace.size(),stdout)!=trace.size()||
       std::fwrite(mass.data(),sizeof(double),mass.size(),stdout)!=mass.size()) return 8;
}

