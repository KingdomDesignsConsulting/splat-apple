// Read one immutable Flight model and camera stream. Reuse the CPU learner's
// exact per-view gradient. A second copy of the eye is supplied by the driver.
#define main flight_main
#include "learn.cpp"
#undef main
struct Moment {
    double gram[4][4], rhs[4][3], residual, views;
};
int main(){
    int header[4];
    if(std::fread(header,sizeof(int),4,stdin)!=4) return 2;
    const auto [n,w,h,count]=header;
    if(n<1 || n>350000 || w<1 || w>640 || h<1 || h>480 || count<1 || count>204) return 3;
    std::vector<Row> data(n);
    if(std::fread(data.data(),sizeof(Row),n,stdin)!=size_t(n)) return 4;
    std::vector<Moment> moments(n);
    std::vector<Gradient> gradients(n);
    for(int i=0;i<count;i++){
        Vec eye;
        if(std::fread(&eye,sizeof(eye),1,stdin)!=1 || !frame(w,h,data,gradients)) return 5;
        for(int j=0;j<n;j++){
            auto& g=gradients[j];
            if(g.weight < .002f) continue;
            auto x=data[j].x;
            const Vec d={eye[0]-x[0],eye[1]-x[1],eye[2]-x[2]};
            double length=std::sqrt(dot(d,d));
            if(!(length>.0)) return 6;
            double u[4]={1.,d[0]/length,d[1]/length,d[2]/length};
            auto& m=moments[j];
            for(int a=0;a<4;a++){
                for(int b=0;b<4;b++) m.gram[a][b]+=u[a]*u[b]*g.weight;
                for(int l=0;l<3;l++) m.rhs[a][l]-=u[a]*g.rgb[l];
            }
            m.views++;
            m.residual+=dot(g.rgb,g.rgb)/g.weight;
        }
        std::fill(gradients.begin(),gradients.end(),Gradient{});
    }
    static_assert(sizeof(Moment)==30*sizeof(double));
    return std::fgetc(stdin)==EOF &&
           std::fwrite(moments.data(),sizeof(Moment),n,stdout)==size_t(n)?0:7;
}
