// Phase 683–690 CPU-only refinement with conservative step and optional robust residual. One visibility pass, followed by the RGB and
// log-opacity/log-footprint pullback through each remaining transmittance.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using Vec = std::array<float,3>;
struct Row { float x[16]; };
struct Ray { int pixel; float alpha, weight, distance; };
struct Layer { int id, end; };
struct Gradient { Vec rgb; float weight, alpha, size, curvature; };
struct Pixel { Vec rgb; float trans=1; };
struct Point { float z,x,y; int id; };

static float dot(Vec a, Vec b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
static float projected(Vec a, const float* x, Vec b) {
    return a[0]*(x[8]*b[0]+x[12]*b[1]+x[13]*b[2])+
           a[1]*(x[12]*b[0]+x[9]*b[1]+x[14]*b[2])+
           a[2]*(x[13]*b[0]+x[14]*b[1]+x[10]*b[2]);
}
static bool frame(int width, int height, const std::vector<Row>& data, std::vector<Gradient>& gradients, bool robust) {
    Row camera;
    std::vector<Vec> target(width*height);
    if (std::fread(&camera,sizeof(Row),1,stdin)!=1 ||
        std::fread(target.data(),sizeof(Vec),target.size(),stdin)!=target.size()) return false;
    auto p=camera.x;
    Vec right{p[0],p[1],p[2]}, down{p[3],p[4],p[5]}, forward{p[6],p[7],p[8]};
    std::vector<Point> order;
    order.reserve(data.size());
    for (int i=0;i<int(data.size());i++) {
        auto x=data[i].x;
        Vec v{x[0]-p[9],x[1]-p[10],x[2]-p[11]};
        float z=dot(v,forward);
        if (z<=.01f || x[7]<1.f/255) continue;
        float u=dot(v,right)/z*p[12]+p[14], t=dot(v,down)/z*p[13]+p[15];
        if (u>=-128 && t>=-128 && u<=width+127 && t<=height+127) order.push_back({z,u,t,i});
    }
    std::sort(order.begin(),order.end(),[](Point a,Point b){
        return a.z==b.z ? a.id>b.id : a.z<b.z;
    });
    std::vector<Pixel> img(width*height);
    std::vector<Layer> layers;
    std::vector<Ray> rays;
    rays.reserve(1200000);
    for(auto pt: order) {
        auto x=data[pt.id].x;
        Vec j,k;
        for (int l=0;l<3;l++) {
            j[l]=(p[12]*right[l]-(pt.x-p[14])*forward[l])/pt.z;
            k[l]=(p[13]*down[l]-(pt.y-p[15])*forward[l])/pt.z;
        }
        float a=projected(j,x,j)+.3f,b=projected(j,x,k),c=projected(k,x,k)+.3f,det=a*c-b*b;
        if (!(det>0)) return false;
        float ex=std::min(128.f,3.33f*std::sqrt(a)),ey=std::min(128.f,3.33f*std::sqrt(c));
        int left=std::max(0,int(std::ceil(pt.x-ex))), rightEdge=std::min(width-1,int(pt.x+ex));
        int top=std::max(0,int(std::ceil(pt.y-ey))), bottom=std::min(height-1,int(pt.y+ey));
        auto start=rays.size();
        for(int y=top;y<=bottom;y++) for(int u=left;u<=rightEdge;u++) {
            int h=y*width+u;
            auto& pix=img[h];
            if (pix.trans < .002f) continue;
            float du=u-pt.x,dv=y-pt.y;
            float qx=(c*du-b*dv)/det,qy=(a*dv-b*du)/det,d=du*qx+dv*qy;
            if (d>3.33f*3.33f) continue;
            float alpha=x[7]*std::exp(-.5f*d);
            if (alpha<1.f/255) continue;
            float w=alpha*pix.trans;
            pix.trans*=1-alpha;
            for(int l=0;l<3;l++) pix.rgb[l]+=x[l+4]*w;
            rays.push_back({h,alpha,w,d-.3f*(qx*qx+qy*qy)});
        }
        if (rays.size()>12000000) return false;
        if (start!=rays.size()) layers.push_back({pt.id,int(rays.size())});
    }
    for(int h=0;h<width*height;h++) for(int l=0;l<3;l++)
        {
            float error=img[h].rgb[l]-target[h][l];
            target[h][l]=robust ? std::clamp(error,-.10f,.10f) : error;
        }
    int start=0;
    for(auto layer: layers) {
        auto color=data[layer.id].x+4;
        auto& g=gradients[layer.id];
        for(int h=start;h<layer.end;h++) {
            auto r=rays[h];
            auto& remaining=img[r.pixel].rgb;
            auto& error=target[r.pixel];
            float grad=0, curvature=0;
            for(int l=0;l<3;l++){
                float contribution=color[l]*r.weight;
                remaining[l]-=contribution;
                float d=contribution-r.alpha/(1-r.alpha)*remaining[l];
                grad+=d*error[l];
                curvature+=d*d;
                g.rgb[l]+=r.weight*error[l];
            }
            g.weight+=r.weight;
            g.alpha+=grad;
            g.size+=grad*r.distance;
            g.curvature+=curvature;
        }
        start=layer.end;
    }
    return true;
}

int main(int argc,char** argv){
    if(argc!=2) return 1;
    bool rgbOnly=std::strcmp(argv[1],"rgb")==0;
    bool robust=std::strcmp(argv[1],"robust")==0;
    if(!rgbOnly && !robust && std::strcmp(argv[1],"full")!=0) return 1;
    int h[5];
    if(std::fread(h,sizeof(int),5,stdin)!=5) return 2;
    auto [n,w,height,count,batch]=h;
    if(n<1 || n>350000 || w<1 || w>640 || height<1 || height>480 ||
       count<1 || count>765 || batch<1) return 3;
    std::vector<Row> data(n);
    if(std::fread(data.data(),sizeof(Row),n,stdin)!=size_t(n)) return 4;
    std::vector<Gradient> g(n);
    for(int i=0;i<count;i++){
        if(!frame(w,height,data,g,robust)) return 5;
        if((i+1)%batch && i+1<count) continue;
        float rate=.40f*(1.f-.65f*i/count);
        for(int j=0;j<n;j++){
            auto& m=g[j];
            if(m.weight<.002f) continue;
            auto x=data[j].x;
            float damp=.012f+.07f*m.weight+m.curvature;
            float logAlpha=std::clamp(-m.alpha/damp,-1.35f,.5f);
            float logSize=std::clamp(-.15f*m.size/damp,-.33f,.19f);
            float var=std::exp(2*logSize*rate);
            if(!rgbOnly) x[7]=std::clamp(x[7]*std::exp(rate*logAlpha),.006f,.975f);
            for(int l=0;l<3;l++){
                x[l+4]=std::clamp(x[l+4]-.55f*rate*m.rgb[l]/(m.weight+.03f),0.f,1.f);
                if(!rgbOnly){
                    x[l+8]*=var;
                    x[l+12]*=var;
                }
            }
        }
        std::fill(g.begin(),g.end(),Gradient{});
    }
    return std::fwrite(data.data(),sizeof(Row),n,stdout)==size_t(n)?0:6;
}
