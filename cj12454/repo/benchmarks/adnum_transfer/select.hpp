#pragma once
#include "../adnum_drag/kinetics.hpp"
#include <map>

// Preserve the unmodified R25 collision, inlet, force and sampling conventions.
// Evaluate the second-order correction only on the selected links.
Force selective(Grid& m,const std::vector<int>& mask){
    Force F;
    int k=0;
    for(auto L:m.links){
        int i=L.i,a=L.a,b=opp[a];
        double q=2*L.q;
        auto &p=m.f[a],&r=m.f[b];
        double z;
        if(mask[k++]){
            if(q<1)z=.5*q*(q+1)*p[i]+(1-q*q)*p[i-L.d]+.5*q*(q-1)*p[i-2*L.d];
            else z=2*p[i]/(q*(q+1))+2*(q-1)*r[i]/q-(q-1)*r[i-L.d]/(q+1);
        }else z=q<1?q*p[i]+(1-q)*p[i-L.d]:(p[i]+(q-1)*r[i])/q;
        m.g[b][i]=z;
        F.x+=cx[a]*(p[i]+z);F.y+=cy[a]*(p[i]+z);
    }
    for(int i:m.solid)for(int a=0;a<9;a++)m.g[a][i]=w[a];
    return F;
}
int read_mask(const Grid& m,std::vector<int>& mask){
    std::map<std::pair<int,int>,int> entries;
    int i,a,v;
    for(size_t id=0;id<m.links.size();id++){
        if(!(std::cin>>i>>a>>v))return 2;
        if((v!=0&&v!=1)||!entries.emplace(std::make_pair(i,a),v).second)return 2;
    }
    std::cin>>std::ws;if(!std::cin.eof())return 2;
    for(auto l:m.links){
        auto it=entries.find({l.i,l.a});if(it==entries.end())return 2;
        mask.push_back(it->second);
    }
    return 0;
}
