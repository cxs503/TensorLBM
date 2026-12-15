// Directional acoustic probe on the common t=100 checkpoint.
// The two outlet closures each receive the same symmetric pair of pulses.
#include "kinetics.hpp"

int main(int argc,char **argv){
    if(argc!=4)return 2;
    int bc=std::stoi(argv[2]);
    double amp=std::stod(argv[3]);
    if((bc!=0&&bc!=1)||!(std::abs(amp)<=1.e-4))return 2;
    Grid m(20,441,.05,true);
    std::ifstream is(argv[1],std::ios::binary);
    for(auto &v:m.f)is.read(reinterpret_cast<char*>(v.data()),8*m.n);
    if(!is||is.peek()!=EOF)return 2;
    for(int j=0;j<m.ny;j++)for(int i=220;i<=340;i++){
        double z=(i-14*m.D)/10.;
        double pulse=amp*std::exp(-.5*z*z);
        int k=i+j*m.nx;
        double rho=m.density(k),x=0,y=0;
        for(int a=0;a<9;a++){
            x+=m.f[a][k]*cx[a];y+=m.f[a][k]*cy[a];
        }
        x/=rho;y/=rho;
        for(int a=0;a<9;a++){
            auto eq=[&](double r,double u){
                double v=u*cx[a]+y*cy[a];
                return w[a]*r*(1+3*v+4.5*v*v-1.5*(u*u+y*y));
            };
            m.f[a][k]+=eq(rho+pulse,x+sound*pulse/rho)-eq(rho,x);
        }
    }
    std::cout<<std::setprecision(16)<<"step,rho18,ux18,cd\n";
    for(int s=1;s<=1400;s++){
        double t=100+s*.05/20;
        m.stream();m.inlet(t,30);m.outlet(t,30,bc);
        Force f=m.body();m.collide();
        if(s%2)continue;
        double r=0,x=0;
        for(int j=0;j<m.ny;j++){
            int k=18*m.D+j*m.nx;
            double rho=m.density(k);
            if(!(rho>.7&&rho<1.3))return 3;
            r+=rho;
            for(int a=0;a<9;a++)x+=m.f[a][k]*cx[a]/rho;
        }
        if(!std::isfinite(x+f.x))return 3;
        std::cout<<s<<','<<r/m.ny<<','<<x/m.ny<<','<<2*f.x/(m.U*m.U*m.D)<<'\n';
    }
    return 0;
}
