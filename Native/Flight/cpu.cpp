// CPU diagnostic compositor. Read the already projected, far-to-near rows from stdin.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int w = std::atoi(argv[1]), h = std::atoi(argv[2]);
    if (w <= 0 || w > 1280 || h <= 0 || h > 720) return 2;
    std::vector<unsigned char> image(3*w*h, 0);
    std::vector<float> coverage(w*h, 0);
    double row[11]; // center, covariance xx xy yy, clipped half extents, RGBA
    long long boxes = 0;
    for (;;) {
        const auto n = std::fread(row, 1, sizeof(row), stdin);
        if (!n && std::feof(stdin)) break;
        if (n != sizeof(row)) return 3;
        for (double value : row) if (!std::isfinite(value)) return 4;
        const auto [u,v,a,b,c,ex,ey,r,g,blue,opacity] = row;
        const double det = a*c-b*b;
        if (!(det > 0 && a > 0 && ex >= 0 && ex <= 128 && ey >= 0 && ey <= 128 &&
              u >= -128 && u <= w+128 && v >= -128 && v <= h+128)) return 5;
        for (int i=7; i<11; ++i) if (row[i]<0 || row[i]>1) return 6;
        const int left = std::max(0, int(std::ceil(u-ex)));
        const int right = std::min(w-1, int(std::floor(u+ex)));
        const int top = std::max(0, int(std::ceil(v-ey)));
        const int bottom = std::min(h-1, int(std::floor(v+ey)));
        if (right < left || bottom < top) continue;
        boxes += (right-left+1)*(bottom-top+1);
        if (boxes > 48000000) return 7;
        for (int y=top; y<=bottom; ++y) {
            const double dy = y-v;
            for (int x=left; x<=right; ++x) {
                const double dx = x-u;
                const double d2 = (c*dx*dx - 2*b*dx*dy + a*dy*dy) / det;
                if (d2 > 3.33*3.33) continue;
                const double alpha = std::min(.99, opacity*std::exp(-.5*d2));
                if (alpha < 1./255) continue;
                const int pixel = y*w+x;
                coverage[pixel] += alpha*(1-coverage[pixel]);
                for (int k=0; k<3; ++k) {
                    auto& old = image[3*pixel+k];
                    old = static_cast<unsigned char>(std::nearbyint(old*(1-alpha) + 255*row[k+7]*alpha));
                }
            }
        }
    }
    if (std::fwrite(image.data(),1,image.size(),stdout) != image.size()) return 8;
    if (std::fwrite(coverage.data(),sizeof(float),coverage.size(),stdout) != coverage.size()) return 9;
    return 0;
}
