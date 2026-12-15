#include "interface.hpp"
int main(int argc,char **argv){
    if(argc!=5&&argc!=6)return 2;
    int cut=std::stoi(argv[1]),n=std::stoi(argv[2]),filter=std::stoi(argv[3]);
    std::string mode=argv[4];
    bool closed=mode=="pulse"||mode=="rest";
    if(cut<4||cut>19||n<10||n>60000||n%10||(filter!=0&&filter!=1)||
       (!closed&&mode!="channel"))return 2;
    Grid f(20,cut*20+1,.05,!closed),c(10,(22-cut)*10,.05,false);
    if(mode=="pulse"){
        for(int j=0;j<f.ny;j++)for(int i=0;i<f.nx;i++){
            double X=i-f.nx+15,Y=j-26;
            for(int a=0;a<9;a++)f.f[a][i+j*f.nx]+=w[a]*1.e-4*std::exp(-(X*X+Y*Y)/36);
        }
    }
    std::vector<int> mask;
    if(argc==6){
        if(closed||std::string(argv[5])!="mask")return 2;
        Grid full(20,441,.05,true);
        // The two grids enumerate the same cylinder in row-major order.
        if(read_mask(full,mask)||mask.size()!=f.links.size())return 2;
        for(size_t k=0;k<mask.size();k++){
            auto a=full.links[k],b=f.links[k];
            if(a.i/full.nx!=b.i/f.nx||a.i%full.nx!=b.i%f.nx||a.a!=b.a||a.q!=b.q)return 2;
        }
    }
    long double ref=total(f)+4*total(c);
    Ledger ledger;
    std::cout<<std::setprecision(17)<<(closed?"step,relative_drift,coarse_density,fine_density\n":"step,cd,cl,probe_rho\n");
    for(int s=2;s<=n;s+=2){
        auto F=cycle(f,c,s,closed,filter,ledger,mask);
        if(s%10==0){
            if(closed){
                double r=(total(f)+4*total(c)-ref)/ref;
                std::cout<<s<<','<<r<<','<<c.density(5+13*c.nx)<<','<<f.density(f.nx-15+26*f.nx)<<'\n';
            }else if(!f.sample(s,F,4*f.D+f.nx*2*f.D))return 3;
        }
    }
    std::cerr<<std::setprecision(17)<<ledger.mass<<' '<<ledger.x<<' '<<ledger.y;
    for(auto v:ledger.peak)std::cerr<<' '<<v;
    std::cerr<<'\n';
}
