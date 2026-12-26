// CPU verification backend for the D2Q9 section benchmark. No fast-math.
// Forward-mode dual numbers carry one geometry direction through every step.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <type_traits>
struct Jet {
    double v, d;
    Jet(double x=0, double y=0):v(x),d(y){}
};
inline Jet operator+(Jet a,Jet b){return {a.v+b.v,a.d+b.d};}
inline Jet operator-(Jet a,Jet b){return {a.v-b.v,a.d-b.d};}
inline Jet operator*(Jet a,Jet b){return {a.v*b.v,a.d*b.v+a.v*b.d};}
inline Jet operator/(Jet a,Jet b){double q=a.v/b.v;return {q,(a.d-q*b.d)/b.v};}
inline double val(Jet a){return a.v;}
inline double val(double a){return a;}
inline double tangent(Jet a){return a.d;}
inline double tangent(double){return 0;}
constexpr int cx[9]={0,1,0,-1,0,1,-1,-1,1},cy[9]={0,0,1,0,-1,1,1,-1,-1};
constexpr int opp[9]={0,3,4,1,2,7,8,5,6};

template<class T> void collide(T* __restrict f, int n, double w) {
    // Direction-major layout, inline fixed lattice for compiler vectorization.
    #pragma omp simd
    for(int j=0;j<n;j++) {
        T a=f[j], b=f[j+n], c=f[j+2*n], d=f[j+3*n], e=f[j+4*n];
        T g=f[j+5*n], h=f[j+6*n], k=f[j+7*n], l=f[j+8*n];
        T rho=a+b+c+d+e+g+h+k+l;
        T inv=1.0/rho;
        T u=(b-d+g-h-k+l)*inv, v=(c-e+g+h-k-l)*inv;
        T r=1.0-1.5*(u*u+v*v);
        T x=3.0*u, y=3.0*v, s=x+y, t=x-y;
        T wx=(w/9.0)*rho, wd=0.25*wx;
        double z=1.0-w;
        f[j]=z*a+4.0*wx*r;
        f[j+n]=z*b+wx*(r+x+0.5*x*x);
        f[j+2*n]=z*c+wx*(r+y+0.5*y*y);
        f[j+3*n]=z*d+wx*(r-x+0.5*x*x);
        f[j+4*n]=z*e+wx*(r-y+0.5*y*y);
        f[j+5*n]=z*g+wd*(r+s+0.5*s*s);
        f[j+6*n]=z*h+wd*(r-t+0.5*t*t);
        f[j+7*n]=z*k+wd*(r-s+0.5*s*s);
        f[j+8*n]=z*l+wd*(r+t+0.5*t*t);
    }
}

template<class T> void run(int nx,int ny,int steps,int ramp,double speed,double tau,int nlinks,
              const int32_t* links,const double* alpha,int ns,const int32_t* cells,
              double* state,double* history) {
    const int n=nx*ny;
    std::vector<T> f(9*n), next(9*n), coeff(nlinks);
    std::copy_n(state,9*n,f.begin());
    for(int j=0;j<nlinks;j++) {
        if constexpr (std::is_same_v<T,Jet>) coeff[j]=Jet(alpha[2*j],alpha[2*j+1]);
        else coeff[j]=alpha[2*j];
    }
    for(int it=0;it<steps;it++) {
        collide(f.data(),n,1.0/tau);
        for(int i=0;i<9;i++) {
            int shift=cx[i]+nx*cy[i];
            // All incoming populations at exposed edges are overwritten below.
            std::copy_n(f.data()+i*n+std::max(-shift,0),n-std::abs(shift),
                        next.data()+i*n+std::max(shift,0));
        }
        T fx=0,fy=0;
        for(int j=0;j<nlinks;j++) {
            const int i=links[3*j], p=links[3*j+1], donor=links[3*j+2];
            T out=f[i*n+p], other=f[donor];
            T reflected=other+coeff[j]*(out-other);
            next[opp[i]*n+p]=reflected;
            fx=fx+cx[i]*(out+reflected);
            fy=fy+cy[i]*(out+reflected);
        }
        for(int i=0;i<9;i++) {
            const double wi=i==0?4./9.:(i<=4?1./9.:1./36.);
            for(int j=0;j<ns;j++) next[i*n+cells[j]]=wi;
        }
        // On-node specular reflection, including known outgoing diagonals at corners.
        T* a=next.data();
        for(int x=0;x<nx;x++) {
            int j=n-nx+x;
            a[2*n+x]=a[4*n+x]; a[5*n+x]=a[8*n+x]; a[6*n+x]=a[7*n+x];
            a[4*n+j]=a[2*n+j]; a[8*n+j]=a[5*n+j]; a[7*n+j]=a[6*n+j];
        }
        // Zou-He velocity inlet, pressure outlet rho=1, zero transverse velocity.
        const double r = ramp>0 ? std::min(1.,(it+1.)/ramp) : 1.;
        const double inlet = r>=1. ? speed : speed*0.5*(1.+std::erf(7.*(r-0.5)));
        for(int y=0;y<ny;y++) {
            int p=y*nx;
            T m=(inlet/(1-inlet))*(a[p]+a[p+2*n]+a[p+4*n]+2.*(a[p+3*n]+a[p+6*n]+a[p+7*n]));
            T diff=0.5*(a[p+2*n]-a[p+4*n]);
            a[p+n]=a[p+3*n]+(2./3.)*m;
            a[p+5*n]=a[p+7*n]+(1./6.)*m-diff;
            a[p+8*n]=a[p+6*n]+(1./6.)*m+diff;
            p+=nx-1;
            m=a[p]+a[p+2*n]+a[p+4*n]+2.*(a[p+n]+a[p+5*n]+a[p+8*n])-1.;
            diff=0.5*(a[p+2*n]-a[p+4*n]);
            a[p+3*n]=a[p+n]-(2./3.)*m;
            a[p+6*n]=a[p+8*n]-(1./6.)*m-diff;
            a[p+7*n]=a[p+5*n]-(1./6.)*m+diff;
        }
        f.swap(next);
        history[3*it]=val(fx);
        history[3*it+1]=val(fy);
        history[3*it+2]=tangent(fx);
    }
    for(int j=0;j<9*n;j++) state[j]=val(f[j]);
}

extern "C" int advance(int dual,int nx,int ny,int steps,int ramp,double speed,double tau,int nlinks,
              const int32_t* links,const double* alpha,int ns,const int32_t* cells,
              double* state,double* history) {
    try {
        (dual ? run<Jet> : run<double>)(nx,ny,steps,ramp,speed,tau,nlinks,links,alpha,ns,cells,state,history);
        return 0;
    } catch(...) {return 1;}
}
