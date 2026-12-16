// P620. Continuous compositor derivative against rounded baseline and fixed gap mask.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using Row = std::array<double,13>;
using Color = std::array<double,3>;
using Score = std::array<double,5>; // gap mass, linear/quadratic gap, linear/quadratic all
int main(int argc,char** argv){
    if(argc!=4) return 2;
    const int w=std::atoi(argv[1]),h=std::atoi(argv[2]),limit=std::atoi(argv[3]);
    if(w<1||w>1280||h<1||h>720||limit<1||limit>330000) return 2;
    std::vector<std::array<double,4>> target(w*h);
    if(std::fread(target.data(),sizeof(target[0]),target.size(),stdin)!=target.size()) return 3;
    for(auto& t:target) for(int k=0;k<4;++k)
        if(!std::isfinite(t[k]) || t[k]<0 || t[k]>(k==3?1:255)) return 3;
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
    std::vector<Color> full(w*h),front(w*h);
    std::vector<double> trans(w*h,1);
    std::vector<Score> scores(350000);
    long long area=0,fragments=0;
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
                if(!reverse) ++fragments;
                int i=y*w+x;
                if(!reverse){
                    for(int k=0;k<3;++k){
                        full[i][k]=full[i][k]*(1-alpha)+255*row[k+7]*alpha;
                        auto& old=image[3*i+k];
                        old=static_cast<unsigned char>(std::nearbyint(old*(1-alpha)+255*row[k+7]*alpha));
                    }
                    continue;
                }
                const double weight=alpha*trans[i];
                auto &v=scores[int(id)];
                const double gap=target[i][3];
                if(flag && alpha<.99) v[0]+=gap*weight;
                for(int k=0;k<3;++k){
                    const double color=255*row[7+k];
                    if(flag && alpha<.99){
                        // q is prefix color, T incoming transmittance.
                        // dC/dopacity = gaussian*(q+T*color-C)/(1-alpha).
                        double d=(front[i][k]+trans[i]*color-full[i][k])*(alpha/opacity)/(1-alpha);
                        double e=std::clamp(target[i][k]-image[3*i+k],-24.,24.);
                        v[1]+=gap*e*d;v[2]+=gap*d*d;
                        v[3]+=e*d;v[4]+=d*d;
                    }
                    front[i][k]+=weight*color;
                }
                trans[i]*=1-alpha;
            }
        }
        area=boxes;
    }
    std::fprintf(stderr,"%lld %lld\n",area,fragments);
    for(int i=0;i<w*h;++i) for(int k=0;k<3;++k)
        if(!(std::abs(front[i][k]-full[i][k])<1e-7)) return 9;
    if(std::fwrite(image.data(),1,image.size(),stdout)!=image.size()||
       std::fwrite(scores.data(),sizeof(Score),scores.size(),stdout)!=scores.size()) return 8;
}

