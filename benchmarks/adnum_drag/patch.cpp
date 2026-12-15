// Two rate overlapping grids. Coarse column 1 and fine column N-3 coincide.
// Ghost reconstruction keeps primitive fields and the symmetric nonequilibrium
// stress. It is not a conservative refluxing operator. Report the flux defect.
#include "kinetics.hpp"

// A bounded variant sends only equilibrium moments with linear interpolation.
bool bounded=false;
using M=std::array<double,6>;
using Plane=std::vector<M>;
M moments(const Grid &m,int i,int j){
    bool mirror=j<0 || j>=m.ny;
    int h=mirror?(j<0?-1-j:2*m.ny-1-j):j;
    M v{};
    for(int a=0;a<9;a++){
        double z=m.f[a][i+m.nx*h];
        v[0]+=z;v[1]+=z*cx[a];v[2]+=z*cy[a];
        v[3]+=z*cx[a]*cx[a];v[4]+=z*cy[a]*cy[a];v[5]+=z*cx[a]*cy[a];
    }
    v[3]-=v[0]/3+v[1]*v[1]/v[0];
    v[4]-=v[0]/3+v[2]*v[2]/v[0];
    v[5]-=v[1]*v[2]/v[0];
    if(mirror){v[1]=-v[1];v[2]=-v[2];}
    return v;
}
Plane transfer(const Grid &from,int x,const Grid &to){
    Plane p(to.ny);
    double scale=double(from.D)/to.D*(1/to.even-1)/(1/from.even-1);
    for(int j=0;j<to.ny;j++){
        double y=(j+.5)*from.D/to.D-.5;
        int k=std::floor(y);
        double a=y-k;
        // Four point Lagrange interpolation in the tangential direction.
        const double l[]={-a*(1-a)*(2-a)/6,(1+a)*(1-a)*(2-a)/2,
                          (1+a)*a*(2-a)/2,-(1+a)*a*(1-a)/6};
        for(int b=0;b<4;b++){
            M v=moments(from,x,k+b-1);
            for(int c=0;c<6;c++)p[j][c]+=v[c]*(bounded?(b==1?1-a:b==2?a:0):l[b]);
        }
        for(int c=3;c<6;c++)p[j][c]*=bounded?0:scale;
    }
    return p;
}
void replace(Grid &m,int x,const Plane &v,const Plane &u){
    for(int j=0;j<m.ny;j++){
        M h;
        for(int a=0;a<6;a++)h[a]=.5*(v[j][a]+u[j][a]);
        double r=h[0],vx=h[1]/r,vy=h[2]/r;
        for(int a=0;a<9;a++){
            double z=cx[a]*vx+cy[a]*vy;
            double stress=(cx[a]*cx[a]-1./3)*h[3]+(cy[a]*cy[a]-1./3)*h[4]+2*cx[a]*cy[a]*h[5];
            m.f[a][x+j*m.nx]=w[a]*(r*(1+3*z+4.5*z*z-1.5*(vx*vx+vy*vy))+4.5*stress);
        }
    }
}
double flux(const Grid &m,int x){
    double v=0;
    for(int j=0;j<m.ny;j++)v+=moments(m,x,j)[1];
    return v/(m.ny*m.U);
}
// Pairwise dissipative exchange along x on either side of the transfer and outlet.
// Column pair sums of all nine populations are invariant. This adds local diffusion.
void pair_filter(Grid &m,int x){
    for(int a=0;a<9;a++)for(int j=0;j<m.ny;j++){
        double *v=m.f[a].data()+j*m.nx+x;
        double diff=.25*(v[1]-v[0]);
        v[0]+=diff;v[1]-=diff;
    }
}
// Binomial transverse filter with zero exterior diffusive flux.
void transverse(Grid &m,int x){
    for(int a=0;a<9;a++){
        double last=0;
        for(int j=0;j<m.ny;j++){
            double *v=m.f[a].data()+j*m.nx+x;
            double diff=j+1<m.ny?.25*(v[m.nx]-*v):0.;
            *v+=diff-last;
            last=diff;
        }
    }
}
// Dissipate under-resolved transverse oscillations with a conservative
// fourth difference on each coarse column (D2 transpose times D2).
void damp(Grid &m){
    std::vector<double> lap(m.ny);
    for(int a=0;a<9;a++)for(int x=1;x<m.nx;x++){
        double *p=m.f[a].data()+x;
        for(int j=1;j+1<m.ny;j++)lap[j]=p[(j-1)*m.nx]-2*p[j*m.nx]+p[(j+1)*m.nx];
        for(int j=1;j+1<m.ny;j++){
            double v=lap[j]/32;
            p[(j-1)*m.nx]-=v;p[j*m.nx]+=2*v;p[(j+1)*m.nx]-=v;
        }
    }
}
// D U duration stride rise impedance split_in_diameters
int main(int argc,char **argv){
    if(argc!=8 && argc!=9)return 2;
    bool dissipate=argc==9 && std::string(argv[8])=="damp";
    bool smooth=argc==9 && std::string(argv[8])=="smooth";
    bool filter=dissipate || smooth || (argc==9 && std::string(argv[8])=="filtered");
    bool project=argc==9 && std::string(argv[8])=="project";
    if(argc==9){if(!filter && !project && std::string(argv[8])!="bounded")return 2;bounded=!project && !filter;}
    int d=std::stoi(argv[1]),stride=std::stoi(argv[4]),bc=std::stoi(argv[6]),cut=std::stoi(argv[7]);
    double u=std::stod(argv[2]),end=std::stod(argv[3]),rise=std::stod(argv[5]);
    if(d<20||d>100||d%20||stride<=0||stride%2||!(u>=.01&&u<=.08&&end>0&&end<=500&&rise>0)
        ||(bc!=0&&bc!=1)||cut<4||cut>19)return 2;
    int n=std::ceil(end*d/u);
    if(n%2)return 2;
    Grid fine(d,cut*d+3,u,true),coarse(d/2,(22-cut)*d/2+2,u,false);
    std::cout<<std::setprecision(16)<<"step,cd,cl,probe_rho\n";
    if(project)coarse.odd=1;
    double peak=0,sum=0;
    int count=0;
    for(int s=2;s<=n;s+=2){
        Plane left=transfer(fine,cut*d-2,coarse);
        replace(coarse,0,left,left);
        Plane old=transfer(coarse,2,fine);
        coarse.stream();
        coarse.outlet(s*u/d,rise,bc);
        // Discard invalid exterior pulls at ghost nodes.
        for(int j=0;j<coarse.ny;j++)for(int a=0;a<9;a++)coarse.g[a][j*coarse.nx]=w[a];
        coarse.collide();
        if(dissipate && s%4==0)damp(coarse);
        if(filter){
            if(smooth){
                transverse(coarse,1); transverse(coarse,2);
                transverse(coarse,coarse.nx-2);
            }
            pair_filter(coarse,1);pair_filter(coarse,2);
            pair_filter(coarse,coarse.nx-3);pair_filter(coarse,coarse.nx-2);
        }
        Plane next=transfer(coarse,2,fine);
        Force force;
        for(int j=0;j<2;j++){
            replace(fine,fine.nx-1,old,j?next:old);
            fine.stream();fine.inlet((s-1+j)*u/d,rise);
            force=fine.body();
            for(int k=1;k<=fine.ny;k++)for(int a=0;a<9;a++)fine.g[a][k*fine.nx-1]=w[a];
            fine.collide();
            if(smooth)transverse(fine,fine.nx-2);
            if(filter)pair_filter(fine,fine.nx-3);
        }
        if(s%stride==0||s==n){
            if(!fine.sample(s,force,4*d+fine.nx*(2*d)))return 3;
            double error=std::abs(flux(fine,cut*d)-flux(coarse,1));
            if(!std::isfinite(error))return 3;
            peak=std::max(peak,error);sum+=error*error;count++;
        }
    }
    std::cerr<<std::setprecision(16)<<peak<<" "<<std::sqrt(sum/count)<<"\n";
    return 0;
}
