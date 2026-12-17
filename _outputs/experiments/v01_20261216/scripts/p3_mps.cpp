// Direct sampling on the tile lattice. Compare three causal neighbours, pore fraction,
// and the closest measured cross-section. Both regional classes use the same donor.
#include <cstdint>
#include <cmath>
#include <random>
extern "C" void simulate(int seed,int n,int c,int size,const int* lib,const float* poro,
                         const float* cond, unsigned char* out){
    std::mt19937 gen(seed);
    for(int i=0;i<n*n*n;i++){
        int near[3]={i-1,i-n,i-n*n};
        bool has[3]={i%n!=0,(i/n)%n!=0,i>=n*n};
        const float *f=cond+i*(c+2);
        double best=1e30; int pick=0;
        for(int trial=0;trial<24;trial++){
            int j=gen()%size;
            const int* row=lib+8*j;
            double distance=4*std::abs(f[0]-poro[j]);
            for(int k=0;k<3;k++)if(has[k]) {
                distance+=.5*(row[2+2*k]!=out[near[k]*2]);
                distance+=.3*(row[3+2*k]!=out[near[k]*2+1]);
            }
            distance-=3*std::exp(-7*f[1])*(f[2+row[0]]+.2*f[2+row[1]]);
            if(distance<best){best=distance;pick=j;}
        }
        out[2*i]=lib[pick*8]; out[2*i+1]=lib[pick*8+1];
    }
}
