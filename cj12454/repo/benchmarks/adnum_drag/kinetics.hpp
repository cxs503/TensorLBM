// D2Q9. Shared lattice units on each level, with acoustic scaling.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <fstream>
using Field=std::array<std::vector<double>,9>;
constexpr int cx[]={0,1,0,-1,0,1,-1,-1,1},cy[]={0,0,1,0,-1,1,1,-1,-1};
constexpr int opp[]={0,3,4,1,2,7,8,5,6};
constexpr double w[]={4./9,1./9,1./9,1./9,1./9,1./36,1./36,1./36,1./36};
// Optional constant reference density in velocity terms (uniform grids only).
#ifdef CONSTANT_DENSITY
constexpr bool constant_density=true;
#else
constexpr bool constant_density=false;
#endif
constexpr double sound=.57735026918962576451,pi=3.141592653589793;
struct Link{int i,a,d;double q;};
struct Force{double x=0,y=0;};
struct Grid{
    int D,nx,ny,n;
    double U,even,odd;
    Field f,g;
    std::vector<Link> links;
    std::vector<int> solid;
    Grid(int diameter,int length,double speed,bool body,double magic=.1875)
        : D(diameter),nx(length),ny(41*D/10),n(nx*ny),U(speed),
          even(1/(.5+3*U*D/100)),odd(1/(.5+magic/(3*U*D/100))){
        for(int a=0;a<9;a++){f[a].assign(n,w[a]);g[a]=f[a];}
        if(!body)return;
        for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
            int k=i+j*nx;
            double x=i-2.*D,y=j+.5-2*D,r=x*x+y*y-.25*D*D;
            if(r<=0){solid.push_back(k);continue;}
            for(int a=1;a<9;a++){
                double b=x*cx[a]+y*cy[a],c=cx[a]*cx[a]+cy[a]*cy[a];
                if(r+2*b+c>0)continue;
                double q=(-b-std::sqrt(std::max(0.,b*b-c*r)))/c;
                if(!(q>0 && q<=1.00000001))throw std::runtime_error("invalid link");
                links.push_back({k,a,cx[a]+nx*cy[a],q});
            }
        }
    }
    void collide(){
        double e=even,o=odd;
        double *__restrict__ p0=g[0].data(), *__restrict__ p1=g[1].data(),
        *__restrict__ p2=g[2].data(), *__restrict__ p3=g[3].data(),
        *__restrict__ p4=g[4].data(), *__restrict__ p5=g[5].data(),
        *__restrict__ p6=g[6].data(), *__restrict__ p7=g[7].data(), *__restrict__ p8=g[8].data();
        #pragma omp simd
        for(int i=0;i<n;i++){
            double r=p0[i]+p1[i]+p2[i]+p3[i]+p4[i]+p5[i]+p6[i]+p7[i]+p8[i],inv=constant_density?1:1/r;
            double x=(p1[i]-p3[i]+p5[i]-p6[i]-p7[i]+p8[i])*inv;
            double y=(p2[i]-p4[i]+p5[i]+p6[i]-p7[i]-p8[i])*inv;
            double id=constant_density?1:r;
            double c=constant_density?r-1.5*(x*x+y*y):1-1.5*(x*x+y*y);
            p0[i]-=e*(p0[i]-id*w[0]*c);
            // Opposite pairs. The even relaxation sets viscosity.
            double s=e*(.5*(p1[i]+p3[i])-id*w[1]*(c+4.5*x*x));
            double t=o*(.5*(p1[i]-p3[i])-3*id*w[1]*x);
            p1[i]=p1[i]-s-t;p3[i]=p3[i]-s+t;
            s=e*(.5*(p2[i]+p4[i])-id*w[2]*(c+4.5*y*y));
            t=o*(.5*(p2[i]-p4[i])-3*id*w[2]*y);
            p2[i]=p2[i]-s-t;p4[i]=p4[i]-s+t;
            double a=x+y,b=y-x;
            s=e*(.5*(p5[i]+p7[i])-id*w[5]*(c+4.5*a*a));
            t=o*(.5*(p5[i]-p7[i])-3*id*w[5]*a);
            p5[i]=p5[i]-s-t;p7[i]=p7[i]-s+t;
            s=e*(.5*(p6[i]+p8[i])-id*w[6]*(c+4.5*b*b));
            t=o*(.5*(p6[i]-p8[i])-3*id*w[6]*b);
            p6[i]=p6[i]-s-t;p8[i]=p8[i]-s+t;
        }
        f.swap(g);
    }
    void stream(){
        for(int a=0;a<9;a++){
            int d=cx[a]+nx*cy[a],off=std::max(0,-d);
            std::copy_n(f[a].data()+off,n-std::abs(d),g[a].data()+off+d);
        }
        for(int i=0;i<nx;i++)for(int a:{2,5,6}){
            int k=i+nx*(ny-1);
            g[a][i]=f[opp[a]][i];g[opp[a]][k]=f[a][k];
        }
    }
    void inlet(double t,double rise){
        double ramp=.5-.5*std::cos(pi*std::min(t/rise,1.));
        for(int j=0;j<ny;j++){
            int i=j*nx;
            double z=(j+.5)/ny,u=ramp*6*U*z*(1-z)*(1+(t<10?.025*(2*z-1):0.));
            double r=(g[0][i]+g[2][i]+g[4][i]+2*(g[3][i]+g[6][i]+g[7][i]))/(1-u);
            if(constant_density)r=1;
            double v=.5*(g[2][i]-g[4][i]);
            g[1][i]=g[3][i]+2*r*u/3;
            g[5][i]=g[7][i]+r*u/6-v;g[8][i]=g[6][i]+r*u/6+v;
        }
    }
    void outlet(double t,double rise,bool impedance){
        auto plus=[&](int h){return g[0][h]+g[2][h]+g[4][h]+2*(g[1][h]+g[5][h]+g[8][h]);};
        double r=1;
        if(impedance){
            double a=0;
            for(int j=1;j<=ny;j++)a+=plus(j*nx-1);
            double target=U*(.5-.5*std::cos(pi*std::min(t/rise,1.)))*(1+.5/(ny*ny));
            r=constant_density?1+(a/ny-1-target)/(1+sound):(sound+a/ny)/(1+target+sound);
        }
        for(int j=1;j<=ny;j++){
            int h=j*nx-1;
            double m=plus(h)-r,v=.5*(g[2][h]-g[4][h]);
            g[3][h]=g[1][h]-2*m/3;
            g[7][h]=g[5][h]-m/6+v;g[6][h]=g[8][h]-m/6-v;
        }
    }
    Force body(bool second=false,const std::vector<double>* blend=nullptr){
        size_t index=0;
        Force F;
        for(auto L:links){
            int a=L.a,b=opp[a],i=L.i;
            double q=2*L.q;
            double back=q<1?q*f[a][i]+(1-q)*f[a][i-L.d]:(f[a][i]+(q-1)*f[b][i])/q;
            if(second){
                double linear=back;
                // Quadratic interpolation of the same incoming population.
                if(q<1)back=.5*q*(q+1)*f[a][i]+(1-q*q)*f[a][i-L.d]+.5*q*(q-1)*f[a][i-2*L.d];
                else back=2*f[a][i]/(q*(q+1))+2*(q-1)*f[b][i]/q-(q-1)*f[b][i-L.d]/(q+1);
                if(blend)back=linear+blend->at(index++)*(back-linear);
            }
            g[b][i]=back;
            F.x+=cx[a]*(back+f[a][i]);F.y+=cy[a]*(back+f[a][i]);
        }
        for(int i:solid)for(int a=0;a<9;a++)g[a][i]=w[a];
        return F;
    }
    double density(int i)const{
        double r=0;for(int a=0;a<9;a++) r+=f[a][i];return r;
    }
    bool sample(int s,Force F,int probe)const{
        double r=density(probe);
        if(!std::isfinite(F.x+F.y)||!(r>.7 && r<1.3))return false;
        std::cout<<s<<','<<2*F.x/(U*U*D)<<','<<2*F.y/(U*U*D)<<','<<r<<'\n';
        return true;
    }
};
