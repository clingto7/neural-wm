// CPU reference for isotropic screen-space Gaussians. One depth order per pass.
// Backward replays transmittance and the color prefix, without a per-hit tape.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void splat(int n, int h, int w, const double* points, const int* ids,
                      double* rgb, const double* upstream, double* gradient) {
    std::vector<double> trans(h*w, 1.);
    std::vector<double> prefix(upstream ? h*w*3 : 0);
    double *buf = upstream ? prefix.data() : rgb;
    for (int j=0; j<n; ++j) {
        const int i=ids[j];
        const double* p=points+7*i;
        const double u=p[0], v=p[1], s=p[2], radius=4*s;
        const int x0=std::max(0., std::ceil(u-radius-.5));
        const int y0=std::max(0., std::ceil(v-radius-.5));
        const int x1=std::min(w-1., std::floor(u+radius-.5));
        const int y1=std::min(h-1., std::floor(v+radius-.5));
        for (int y=y0; y<=y1; y++) for (int x=x0; x<=x1; x++) {
            const int k=y*w+x;
            const double dx=(x+.5-u)/s, dy=(y+.5-v)/s;
            const double r=dx*dx+dy*dy;
            if (r>16.) continue;
            const double weight=std::exp(-.5*r);
            const double a=p[3]*weight, T=trans[k];
            trans[k] *= 1-a;
            double da=0.;
            for (int c=0;c<3;c++) {
                const int idx=k*3+c;
                buf[idx]+=T*a*p[4+c];
                if (upstream) {
                    const double tail=rgb[idx]-buf[idx];
                    da+=upstream[idx]*(T*p[4+c]-tail/(1-a));
                    gradient[i*7+4+c]+=upstream[idx]*T*a;
                }
            }
            if (upstream) {
                double* g=gradient+i*7;
                g[0]+=da*a*dx/s;
                g[1]+=da*a*dy/s;
                g[2]+=da*a*r/s;
                g[3]+=da*weight;
            }
        }
    }
}
