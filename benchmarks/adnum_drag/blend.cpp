// Re-evaluate per-link scheme changes against a fixed developed checkpoint.
// Input order is deliberately independent of C++ link traversal.
#include "kinetics.hpp"
#include <map>
int main(int argc,char **argv){
    if(argc!=2 && argc!=3)return 2;
    int start=argc==3?std::stoi(argv[2]):40000;
    if(start!=40000 && start!=42000)return 2;
    Grid m(20,441,.05,true);
    std::ifstream is(argv[1],std::ios::binary);
    for(auto &v:m.f)is.read(reinterpret_cast<char*>(v.data()),8*m.n);
    if(!is || is.peek()!=EOF)return 2;
    std::map<std::pair<int,int>,double> mask;
    for(size_t t=0;t<m.links.size();t++){
        int k,a;
        double value;
        if(!(std::cin>>k>>a>>value)||!std::isfinite(value)||std::abs(value)>1)return 2;
        if(!mask.emplace(std::make_pair(k,a),value).second)return 2;
    }
    std::cin>>std::ws;
    if(!std::cin.eof())return 2;
    std::vector<double> blend;
    for(auto link:m.links){
        auto it=mask.find({link.i,link.a});
        if(it==mask.end())return 2;
        blend.push_back(it->second);
    }
    std::cout<<std::setprecision(16)<<"step,cd,cl,probe_rho\n";
    for(int s=start+1;s<=start+1600;s++){
        double time=s*.05/20;
        m.stream();m.inlet(time,30);m.outlet(time,30,false);
        Force f=m.body(true,&blend);m.collide();
        if(s%10==0&&!m.sample(s,f,80+m.nx*40))return 3;
    }
    return 0;
}
