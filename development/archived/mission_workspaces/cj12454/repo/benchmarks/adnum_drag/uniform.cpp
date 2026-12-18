#include "kinetics.hpp"
// D U duration stride rise impedance [trt|bgk|project] OR [snapshot step path]
int main(int argc,char **argv){
    if(argc!=7 && argc!=8 && argc!=9)return 2;
    int d=std::stoi(argv[1]),stride=std::stoi(argv[4]),bc=std::stoi(argv[6]);
    double u=std::stod(argv[2]),end=std::stod(argv[3]),rise=std::stod(argv[5]);
    if(d<10||d>100||d%10||stride<=0||!(u>=.01&&u<=.08&&end>0&&end<=500&&rise>0)
        ||(bc!=0&&bc!=1))return 2;
    int n=std::ceil(end*d/u);
    int cut=argc==9?std::stoi(argv[7]):-1;
    if(argc==9&&(cut<=0||cut>n))return 2;
    Grid m(d,22*d+1,u,true);
    bool second=false;
    if(argc==8){
        std::string mode=argv[7];
        second=mode=="quadratic"||mode=="quadproject";
        if(mode=="bgk")m.odd=m.even;
        else if(mode=="project"||mode=="quadproject")m.odd=1;
        else if(mode!="trt" && !second)return 2;
    }
    std::cout<<std::setprecision(16)<<"step,cd,cl,probe_rho\n";
    for(int s=1;s<=n;s++){
        double t=s*u/d;
        m.stream();m.inlet(t,rise);m.outlet(t,rise,bc);
        Force f=m.body(second);m.collide();
        if((s%stride==0||s==n)&&!m.sample(s,f,4*d+m.nx*(2*d)))return 3;
        if(s==cut){
            std::ofstream os(argv[8],std::ios::binary);
            for(auto &v:m.f)os.write(reinterpret_cast<const char*>(v.data()),8*m.n);
            os.close();if(!os)return 4;
        }
    }
    return 0;
}
