#include "select.hpp"
int main(int argc,char**argv){
    if(argc!=3)return 2;
    int d=std::stoi(argv[1]),n=std::stoi(argv[2]);
    if((d!=20&&d!=40)||n<0||n>6000*d)return 2;
    double u=constant_density?.025:.05;
    Grid m(d,22*d+1,u,true);
    if(constant_density)m.odd=1;
    std::cout<<std::setprecision(16);
    if(!n){
        for(auto l:m.links){
            double x=l.i%m.nx-2*d+cx[l.a]*l.q,y=l.i/m.nx+.5-2*d+cy[l.a]*l.q;
            std::cout<<l.i<<','<<l.a<<','<<l.q<<','<<std::atan2(y,x)<<'\n';
        }
        return 0;
    }
    std::vector<int> mask;
    if(read_mask(m,mask))return 2;
    std::cout<<"step,cd,cl,probe_rho\n";
    for(int s=1;s<=n;s++){
        double t=s*u/d;
        m.stream();m.inlet(t,30);m.outlet(t,30,constant_density);
        auto F=selective(m,mask);m.collide();
        if(s%(constant_density?d:d/2)==0&&!m.sample(s,F,4*d+m.nx*2*d))return 3;
    }
}
