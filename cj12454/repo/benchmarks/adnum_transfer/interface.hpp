#pragma once
// Nonoverlapping two-rate channel. Coarse volume = 4 fine volumes.
// One crossing per fine y slot per fine substep. Coarse donor held for two steps.
#include "select.hpp"
using Row=std::array<double,9>;
using Budget=std::array<long double,9>;
struct Ledger{
    Budget peak{};
    double mass=0,x=0,y=0;
    void record(const Budget& r){
        long double s=0,u=0,v=0;
        for(int a=0;a<9;a++){
            peak[a]=std::max(peak[a],std::abs(r[a]));
            s+=r[a];u+=cx[a]*r[a];v+=cy[a]*r[a];
        }
        mass=std::max(mass,std::abs(double(s)));
        x=std::max(x,std::abs(double(u)));
        y=std::max(y,std::abs(double(v)));
    }
};
void close_x(Grid &m,int side){
    for(int j=0;j<m.ny;j++){
        int i=j*m.nx+(side>0?m.nx-1:0);
        for(int a=1;a<9;a++)if(cx[a]==side)m.g[opp[a]][i]=m.f[a][i];
    }
}
long double total(const Grid& m){
    long double t=0;for(auto &a:m.f)for(double v:a)t+=v;
    return t;
}
// D2^T D2 with zero exterior rows and pairwise conservative x diffusion.
// Same filter strengths as the successful R25 overlap control.
void pairwise(Grid& m,int x){
    for(auto &v:m.f)for(int j=0;j<m.ny;j++){
        int i=x+j*m.nx;
        double d=.25*(v[i+1]-v[i]);v[i]+=d;v[i+1]-=d;
    }
}
void fourth(Grid& m){
    std::vector<double> t(m.ny);
    for(auto &v:m.f)for(int x=0;x<m.nx;x++){
        for(int j=1;j+1<m.ny;j++){
            int i=x+j*m.nx;
            t[j]=(v[i-m.nx]-2*v[i]+v[i+m.nx])/32;
        }
        for(int j=1;j+1<m.ny;j++){
            int i=x+j*m.nx;
            v[i-m.nx]-=t[j];v[i]+=2*t[j];v[i+m.nx]-=t[j];
        }
    }
}
// Every outgoing population enters the budget in its original direction,
// except wall reflections which enter in the reflected direction.
Force cycle(Grid& f,Grid& c,int s,bool closed,bool damp,Ledger& ledger,const std::vector<int>& mask){
    std::vector<Row> received(c.ny);
    Budget diff{};
    c.stream();
    if(closed)close_x(c,1);else c.outlet(s*f.U/f.D,30,false);
    Force F;
    for(int sub=0;sub<2;sub++){
        f.stream();
        if(closed)close_x(f,-1);else f.inlet((s-1+sub)*f.U/f.D,30);
        for(int j=0;j<f.ny;j++){
            int i=(j+1)*f.nx-1,k=(j/2)*c.nx;
            // Debit independent sender-side fluxes including the corner bounce.
            for(int a:{1,5,8,3,6,7}){
                int h=j+cy[a];
                int direction=h<0||h>=f.ny?opp[a]:a;
                diff[direction]-=cx[a]>0?f.f[a][i]:c.f[a][k];
            }
            // Pull from the opposite grid. Out-of-channel pulls use local bounce.
            for(int a:{3,6,7}){
                int h=j-cy[a];
                f.g[a][i]=(h<0||h>=f.ny)?f.f[opp[a]][i]:c.f[a][(h/2)*c.nx];
                diff[a]+=f.g[a][i];
            }
            for(int a:{1,5,8}){
                int h=j-cy[a];
                received[j/2][a]+=.25*((h<0||h>=f.ny)?c.f[opp[a]][k]:f.f[a][(h+1)*f.nx-1]);
            }
        }
        F=mask.empty()?f.body():selective(f,mask);
        f.collide();
        if(damp)pairwise(f,f.nx-2);
    }
    for(int k=0;k<c.ny;k++)for(int a:{1,5,8}){
        c.g[a][k*c.nx]=received[k][a];
        diff[a]+=4*c.g[a][k*c.nx];
    }
    ledger.record(diff);
    c.collide();
    if(damp){
        if(s%4==0)fourth(c);
        for(int i:{0,1,c.nx-3,c.nx-2})pairwise(c,i);
    }
    return F;
}
