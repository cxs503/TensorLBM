// At t*=30 retain all fine populations and volume-average each downstream
// 2x2 block into a single coarse cell. No discard, overlap or ghost column.
#include "interface.hpp"
int main(int argc,char **argv){
    if(argc!=4)return 2;
    int cut=std::stoi(argv[1]);
    if(cut<4||cut>19)return 2;
    int use_mask=std::stoi(argv[3]);
    if(use_mask!=0&&use_mask!=1)return 2;
    Grid init(20,441,.05,true),f(20,cut*20+1,.05,true),c(10,(22-cut)*10,.05,false);
    std::ifstream file(argv[2],std::ios::binary);
    for(auto &a:init.f)file.read(reinterpret_cast<char*>(a.data()),8*init.n);
    if(!file||file.peek()!=EOF)return 2;
    std::vector<int> mask;
    if(use_mask&&read_mask(init,mask))return 2;
    if(init.links.size()!=f.links.size())return 2;
    for(int a=0;a<9;a++){
        auto &v=init.f[a];
        for(int j=0;j<f.ny;j++)std::copy_n(v.data()+j*init.nx,f.nx,f.f[a].data()+j*f.nx);
        for(int j=0;j<c.ny;j++)for(int x=0;x<c.nx;x++){
            int i=f.nx+2*x+2*j*init.nx;
            c.f[a][x+j*c.nx]=.25*(v[i]+v[i+1]+v[i+init.nx]+v[i+1+init.nx]);
        }
    }
    std::cerr<<std::setprecision(17);
    for(int a=0;a<9;a++){
        long double diff=0;
        for(double x:init.f[a])diff-=x;
        for(double x:f.f[a])diff+=x;
        for(double x:c.f[a])diff+=4*x;
        if(!std::isfinite(diff)||std::abs(diff)>1.e-10)return 4;
        std::cerr<<diff<<' ';
    }
    Ledger ledger;
    std::cout<<std::setprecision(17)<<"step,cd,cl,probe_rho\n";
    for(int s=12002;s<=44000;s+=2){
        auto F=cycle(f,c,s,false,true,ledger,mask);
        if(s%10==0&&!f.sample(s,F,4*f.D+f.nx*2*f.D))return 3;
    }
    std::cerr<<ledger.mass<<' '<<ledger.x<<' '<<ledger.y;
    for(auto v:ledger.peak)std::cerr<<' '<<v;
    std::cerr<<'\n';
}
