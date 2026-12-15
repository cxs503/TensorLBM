// Independent CPU D2Q9 TRT check of periodic shedding in the DFG 2D-2 channel.
// Build with g++ -std=c++17 -O3 -march=native channel.cpp -o channel
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int cx[]{0,1,0,-1,0,1,-1,-1,1}, cy[]{0,0,1,0,-1,1,1,-1,-1};
constexpr int opp[]{0,3,4,1,2,7,8,5,6};
constexpr double w[]{4./9,1./9,1./9,1./9,1./9,1./36,1./36,1./36,1./36};
// Optional unit tangent with respect to Reynolds number at fixed U,D.
#ifdef RE_TANGENT
struct Dual {
    double x,g;
    Dual(double value=0,double derivative=0):x(value),g(derivative){}
    Dual& operator+=(Dual y){x+=y.x;g+=y.g;return *this;}
};
inline Dual operator+(Dual a,Dual b){return {a.x+b.x,a.g+b.g};}
inline Dual operator-(Dual a,Dual b){return {a.x-b.x,a.g-b.g};}
inline Dual operator*(Dual a,Dual b){return {a.x*b.x,a.g*b.x+a.x*b.g};}
inline Dual operator/(Dual a,Dual b){return {a.x/b.x,(a.g-(a.x/b.x)*b.g)/b.x};}
inline double primal(Dual a){return a.x;}
inline Dual seed(double re){return {re,1.};}
using Real=Dual;
#else
using Real=double;
inline double primal(double a){return a;}
inline double seed(double re){return re;}
#endif
using Field = std::array<std::vector<Real>,9>;
struct Link { int i, a, d; double q; };

void collide(Field &g, int count, Real even, Real odd) {
    for(int i=0;i<count;i++) {
        Real f[9], r=0;
        for(int a=0;a<9;a++){ f[a]=g[a][i]; r+=f[a]; }
        Real inv=1/r;
        Real x=(f[1]-f[3]+f[5]-f[6]-f[7]+f[8])*inv;
        Real y=(f[2]-f[4]+f[5]+f[6]-f[7]-f[8])*inv;
        Real c=1-1.5*(x*x+y*y);
        g[0][i]=f[0]-even*(f[0]-r*w[0]*c);
        for(int a : {1,2,5,6}) {
            int b=opp[a];
            Real u=cx[a]*x+cy[a]*y;
            Real e=even*(.5*(f[a]+f[b])-r*w[a]*(c+4.5*u*u));
            Real o=odd*(.5*(f[a]-f[b])-3*r*w[a]*u);
            g[a][i]=f[a]-e-o;
            g[b][i]=f[b]-e+o;
        }
    }
}

int main(int argc,char **argv) {
    if(argc!=6 && argc!=7){ std::cerr<<"channel D U Re duration_in_D_over_U output_stride [ramp_duration]\n";return 2; }
    int D=std::stoi(argv[1]), stride=std::stoi(argv[5]);
    double U=std::stod(argv[2]), re=std::stod(argv[3]), end=std::stod(argv[4]);
    if(D<10 || D>100 || D%10 || !(U>=.02 && U<=.08 && re>=40 && re<=120
         && end>0 && end<=500) || stride<1) return 2;
    int nx=22*D+1, ny=41*D/10, n=nx*ny;
    Real tau=.5+3*U*D/seed(re), even=1/tau, odd=1/(.5+(3./16)/(tau-.5));
    double rise=argc==7?std::stod(argv[6]):5.;
    if(!(rise>0 && rise<=100))return 2;
    int steps=std::ceil(end*D/U);
    std::vector<int> solid;
    std::vector<Link> links;
    for(int j=0;j<ny;j++) for(int i=0;i<nx;i++){
        double x=i-2.*D,y=j+.5-2*D, r=x*x+y*y-.25*D*D;
        int k=i+nx*j;
        if(r<=0){solid.push_back(k);continue;}
        for(int a=1;a<9;a++){
            double b=x*cx[a]+y*cy[a], c=cx[a]*cx[a]+cy[a]*cy[a];
            if(r+2*b+c>0)continue;
            double q=(-b-std::sqrt(std::max(0.,b*b-c*r)))/c;
            if(!(q>0 && q<=1.00000001))throw std::runtime_error("link");
            links.push_back({k,a,cx[a]+nx*cy[a],q});
        }
    }
    Field f,g;
    for(int a=0;a<9;a++){ f[a].assign(n,w[a]);g[a]=f[a]; }
    std::cout<<std::setprecision(16)<<"step,cd,cl,probe_rho";
#ifdef RE_TANGENT
    std::cout<<",dcd,dcl";
#endif
    std::cout<<'\n';
    for(int s=1;s<=steps;s++){
        // Streaming. Spurious flattened-array wraps are overwritten at the edges.
        for(int a=0;a<9;a++){
            int shift=cx[a]+nx*cy[a];
            int off=std::max(0,-shift);
            std::copy_n(f[a].data()+off,n-std::abs(shift),g[a].data()+off+shift);
        }
        for(int i=0;i<nx;i++)for(int a : {2,5,6}){
            int k=i+nx*(ny-1);
            g[a][i]=f[opp[a]][i]; g[opp[a]][k]=f[a][k];
        }
        double t=s*U/D, ramp=.5-.5*std::cos(3.141592653589793*std::min(t/rise,1.));
        for(int j=0;j<ny;j++){
            int l=j*nx,h=l+nx-1;
            double z=(j+.5)/ny;
            Real u=ramp*6*U*z*(1-z)*(1+(t<10?.025*(2*z-1):0.));
            Real r=(g[0][l]+g[2][l]+g[4][l]+2*(g[3][l]+g[6][l]+g[7][l]))/(1-u);
            Real v=.5*(g[2][l]-g[4][l]);
            g[1][l]=g[3][l]+2*r*u/3;
            g[5][l]=g[7][l]+r*u/6-v;
            g[8][l]=g[6][l]+r*u/6+v;
            // Zou-He density outlet, zero tangential velocity.
            u=g[0][h]+g[2][h]+g[4][h]+2*(g[1][h]+g[5][h]+g[8][h])-1;
            v=.5*(g[2][h]-g[4][h]);
            g[3][h]=g[1][h]-2*u/3;
            g[7][h]=g[5][h]-u/6+v;
            g[6][h]=g[8][h]-u/6-v;
        }
        Real fx=0,fy=0;
        for(auto L:links){
            int a=L.a,b=opp[a],i=L.i;
            double q2=2*L.q;
            Real back=(q2<1)?q2*f[a][i]+(1-q2)*f[a][i-L.d]
                                :(f[a][i]+(q2-1)*f[b][i])/q2;
            g[b][i]=back;
            fx+=cx[a]*(back+f[a][i]); fy+=cy[a]*(back+f[a][i]);
        }
        for(int i:solid)for(int a=0;a<9;a++)g[a][i]=w[a];
        if(s%stride==0 || s==steps){
            Real rho=0;
            for(int a=0;a<9;a++)rho+=g[a][4*D+nx*(2*D)];
            if(!std::isfinite(primal(fx+fy)) || !(primal(rho)>.7 && primal(rho)<1.3))return 3;
            std::cout<<s<<','<<2*primal(fx)/(U*U*D)<<','<<2*primal(fy)/(U*U*D)<<','<<primal(rho);
#ifdef RE_TANGENT
            if(!std::isfinite(fx.g+fy.g))return 4;
            std::cout<<','<<2*fx.g/(U*U*D)<<','<<2*fy.g/(U*U*D);
#endif
            std::cout<<'\n';
        }
        collide(g,n,even,odd);
        f.swap(g);
    }
}
