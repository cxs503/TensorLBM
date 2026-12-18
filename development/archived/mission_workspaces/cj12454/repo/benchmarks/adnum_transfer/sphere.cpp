// Linearized D3Q19 BGK (tau=1) stored as post-collision density perturbation
// and momentum. Periodic halo. Independent tangent field for forward AD.
#include <array>
#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <utility>
#include <stdexcept>

namespace sphere {
constexpr int x[]={0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0};
constexpr int y[]={0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1};
constexpr int z[]={0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1};
constexpr double w(int a){return !a?1./3:a<7?1./18:1./36;}
struct Dual{
    double v,t;
    Dual(double value=0,double tangent=0):v(value),t(tangent){}
};
Dual operator+(Dual a,Dual b){return {a.v+b.v,a.t+b.t};}
Dual operator-(Dual a,Dual b){return {a.v-b.v,a.t-b.t};}
Dual operator*(Dual a,Dual b){return {a.v*b.v,a.t*b.v+a.v*b.t};}
Dual operator/(Dual a,Dual b){return {a.v/b.v,(a.t*b.v-a.v*b.t)/(b.v*b.v)};}
Dual root(Dual a){double s=std::sqrt(a.v);return {s,.5*a.t/s};}

struct Edge{int i,a,d;Dual h;};
using State=std::array<std::vector<double>,4>;
using Force=std::array<Dual,3>;
struct Cell{
    int l,p,n;
    double drive;
    std::vector<int> solid;
    std::vector<std::pair<int,int>> halo;
    std::vector<Edge> edges;
    State u,v,du,dv;
    Cell(int side,double radius,double load,double dx=0,double dy=0,double dz=0):l(side),p(side+2),n(p*p*p),drive(load){
        for(auto s:{&u,&v,&du,&dv})for(auto &k:*s)k.assign(n,0.);
        Dual R(radius,1);
        for(int k=0;k<p;k++)for(int j=0;j<p;j++)for(int i=0;i<p;i++){
            int b=i+p*(j+p*k);
            auto wrap=[&](int h){return (h+l-1)%l+1;};
            int src=wrap(i)+p*(wrap(j)+p*wrap(k));
            if(src!=b){halo.emplace_back(b,src);continue;}
            double X=i-.5-.5*l-dx,Y=j-.5-.5*l-dy,Z=k-.5-.5*l-dz;
            Dual r=X*X+Y*Y+Z*Z-R*R;
            if(r.v<=0){solid.push_back(b);continue;}
            for(int a=1;a<19;a++){
                double m=X*x[a]+Y*y[a]+Z*z[a],c=x[a]*x[a]+y[a]*y[a]+z[a]*z[a];
                if(r.v+2*m+c>0)continue;
                Dual h=2*(-m-root(m*m-c*r))/c;
                if(!(h.v>0&&h.v<=2))throw std::runtime_error("crossing");
                edges.push_back({b,a,x[a]+p*(y[a]+p*z[a]),h});
            }
        }
    }
    // Reconstruct the streamed populations from equilibrium moments.
    template<int a> inline void add(const State &s,int i,double& r,double& X,double& Y,double& Z){
        int j=i-x[a]-p*(y[a]+p*z[a]);
        double f=w(a)*(s[0][j]+3*(x[a]*s[1][j]+y[a]*s[2][j]+z[a]*s[3][j]));
        r+=f;X+=x[a]*f;Y+=y[a]*f;Z+=z[a]*f;
    }
    template<int...a> void advance(State &s,State &out,double g,std::integer_sequence<int,a...>){
        for(auto &h:s)for(auto [b,src]:halo)h[b]=h[src];
        for(int k=1;k<=l;k++)for(int j=1;j<=l;j++){
            int start=p*(j+p*k);
            #pragma omp simd
            for(int t=1;t<=l;t++){
                int i=start+t;
                double r=0,X=0,Y=0,Z=0;
                (add<a>(s,i,r,X,Y,Z),...);
                out[0][i]=r;out[1][i]=X+g;out[2][i]=Y;out[3][i]=Z;
            }
        }
        for(auto &h:out)for(int i:solid)h[i]=0;
    }
    Dual pop(int a,int i){
        auto f=[&](const State &s){return w(a)*(s[0][i]+3*(x[a]*s[1][i]+y[a]*s[2][i]+z[a]*s[3][i]));};
        return {f(u),f(du)};
    }
    Force step(bool tangent){
        advance(u,v,drive,std::make_integer_sequence<int,19>{});
        if(tangent)advance(du,dv,0,std::make_integer_sequence<int,19>{});
        Force F{};
        for(auto [i,a,d,h]:edges){
            int b=(a%2)?a+1:a-1;
            Dual send=pop(a,i);
            Dual back=h.v<1?h*send+(1-h)*pop(a,i-d):(send+(h-1)*pop(b,i))/h;
            // The pull from a solid cell was zero in the perturbation representation.
            int c[]={1,x[b],y[b],z[b]};
            for(int j=0;j<4;j++){
                v[j][i]+=c[j]*back.v;
                if(tangent)dv[j][i]+=c[j]*back.t;
                if(j)F[j-1]=F[j-1]-c[j]*(send+back);
            }
        }
        u.swap(v);
        if(tangent)du.swap(dv);
        return F;
    }
    double sum(const State &s,int a){
        double r=0;
        for(int k=1;k<=l;k++)for(int j=1;j<=l;j++)for(int i=1;i<=l;i++)
            r+=s[a][i+p*(j+p*k)];
        return r;
    }
};
}
int main(int argc,char** argv){
    using namespace sphere;
    if(argc!=6&&argc!=9)return 2;
    double shift[3]={};
    if(argc==9)for(int j=0;j<3;j++){
        shift[j]=std::stod(argv[6+j]);
        if(!(std::abs(shift[j])<=.5))return 2;
    }
    int l=std::stoi(argv[1]),steps=std::stoi(argv[3]),ad=std::stoi(argv[4]);
    double r=std::stod(argv[2]),load=std::stod(argv[5]);
    if(l<12||l>64||!(r>1&&r<.3*l)||steps<=0||steps>100*l*l||
        !(std::abs(load)<=.01)||(ad!=0&&ad!=1))return 2;
    int N=l*l*l;
    Cell m(l,r,load/N,shift[0],shift[1],shift[2]);
    int nf=N-int(m.solid.size()),lower=0;
    double gap=1;
    for(auto L:m.edges){lower+=L.h.v<1;gap=std::min(gap,std::abs(L.h.v-1));}
    std::cout<<std::setprecision(17)<<"step,fluid,links,lower,min_abs_2q_minus_1,U,dU_dr,Fx,dFx_dr,Fy,Fz,mass_per_fluid\n";
    for(int s=1;s<=steps;s++){
        auto f=m.step(ad);
        if(s==1||s%l==0||s==steps){
            double U=(m.sum(m.u,1)-.5*nf*m.drive)/N;
            if(!std::isfinite(U+f[0].v))return 3;
            std::cout<<s<<','<<nf<<','<<m.edges.size()<<','<<lower<<','<<gap<<','<<U<<','
                <<m.sum(m.du,1)/N<<','<<f[0].v<<','<<(ad?f[0].t:0)<<','<<f[1].v<<','<<f[2].v
                <<','<<m.sum(m.u,0)/nf<<'\n';
        }
    }
}
