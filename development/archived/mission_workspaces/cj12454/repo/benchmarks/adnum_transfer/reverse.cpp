// Discrete reverse of the fixed R25 variable-density TRT trajectory.
// No finite difference enters the VJP. Checkpoints are postcollision states.
#include "../adnum_drag/kinetics.hpp"
#include <string>

struct Tape{
    std::vector<double> x,y,delta;
    void save(const Grid& m){
        x.resize(m.n);y.resize(m.n);
        auto &p=m.g;
        #pragma omp simd
        for(int i=0;i<m.n;i++){
            double r=p[0][i]+p[1][i]+p[2][i]+p[3][i]+p[4][i]+p[5][i]+p[6][i]+p[7][i]+p[8][i];
            x[i]=(p[1][i]-p[3][i]+p[5][i]-p[6][i]-p[7][i]+p[8][i])/r;
            y[i]=(p[2][i]-p[4][i]+p[5][i]+p[6][i]-p[7][i]-p[8][i])/r;
        }
        delta.clear();
        for(auto [i,a,d,h]:m.links){
            double q=2*h;
            auto &v=m.f[a],&u=m.f[opp[a]];
            double quad=q<1?.5*q*(q+1)*v[i]+(1-q*q)*v[i-d]+.5*q*(q-1)*v[i-2*d]
                :2*v[i]/(q*(q+1))+2*(q-1)*u[i]/q-(q-1)*u[i-d]/(q+1);
            delta.push_back(quad-p[opp[a]][i]);
        }
    }
};
// Collision transpose uses only the forward velocity. m = momentum, r = density.
// S = sum_a w_a c_a c_a^T lambda_a. The density derivative holds m fixed.
void collide_vjp(const Grid& m,const Tape& t,Field& b){
    double e=m.even,o=m.odd;
    auto* __restrict__ p0=b[0].data();auto* __restrict__ p1=b[1].data();
    auto* __restrict__ p2=b[2].data();auto* __restrict__ p3=b[3].data();
    auto* __restrict__ p4=b[4].data();auto* __restrict__ p5=b[5].data();
    auto* __restrict__ p6=b[6].data();auto* __restrict__ p7=b[7].data();
    auto* __restrict__ p8=b[8].data();
    #pragma omp simd
    for(int i=0;i<m.n;i++){
        double x=t.x[i],y=t.y[i];
        double x1=(p1[i]+p3[i])/9,y1=(p2[i]+p4[i])/9;
        double s=(p5[i]+p7[i])/36,d=(p6[i]+p8[i])/36;
        double h=p0[i]*(4./9)+x1+y1+s+d;
        double sx=(x1+s+d)*x+(s-d)*y,sy=(y1+s+d)*y+(s-d)*x;
        double ax=(p1[i]-p3[i])/9,ay=(p2[i]-p4[i])/9;
        double u=(p5[i]-p7[i])/36,v=(p6[i]-p8[i])/36;
        double mx=e*(9*sx-3*h*x)+3*o*(ax+u-v);
        double my=e*(9*sy-3*h*y)+3*o*(ay+u+v);
        double r=e*(h*(1+1.5*(x*x+y*y))-4.5*(x*sx+y*sy));
        double A=1-.5*(e+o),B=.5*(o-e);
        p0[i]=(1-e)*p0[i]+r;
        double a=p1[i],b3=p3[i];
        p1[i]=A*a+B*b3+r+mx;p3[i]=A*b3+B*a+r-mx;
        a=p2[i];b3=p4[i];
        p2[i]=A*a+B*b3+r+my;p4[i]=A*b3+B*a+r-my;
        a=p5[i];b3=p7[i];
        p5[i]=A*a+B*b3+r+mx+my;p7[i]=A*b3+B*a+r-mx-my;
        a=p6[i];b3=p8[i];
        p6[i]=A*a+B*b3+r-mx+my;p8[i]=A*b3+B*a+r+mx-my;
    }
}
void ends_vjp(const Grid& m,Field& b){
    for(int j=0;j<m.ny;j++){
        int i=j*m.nx;
        double z=(j+.5)/m.ny,u=6*m.U*z*(1-z);
        double t=(2*b[1][i]/3+(b[5][i]+b[8][i])/6)*u/(1-u),v=.5*(b[8][i]-b[5][i]);
        b[0][i]+=t;b[2][i]+=t+v;b[4][i]+=t-v;
        b[3][i]+=2*t+b[1][i];b[7][i]+=2*t+b[5][i];b[6][i]+=2*t+b[8][i];
        b[1][i]=b[5][i]=b[8][i]=0;
        i+=m.nx-1;
        t=-2*b[3][i]/3-(b[7][i]+b[6][i])/6;v=.5*(b[7][i]-b[6][i]);
        b[0][i]+=t;b[2][i]+=t+v;b[4][i]+=t-v;
        b[1][i]+=2*t+b[3][i];b[5][i]+=2*t+b[7][i];b[8][i]+=2*t+b[6][i];
        b[3][i]=b[7][i]=b[6][i]=0;
    }
}
void propagate(const Grid& m,const Tape& t,Field& b,Field& prev,double seed,std::vector<double>& grad){
    collide_vjp(m,t,b);
    for(int i:m.solid)for(auto &h:b)h[i]=0;
    std::vector<double> qbar;
    for(auto L:m.links){
        auto &z=b[opp[L.a]][L.i];
        qbar.push_back(z+seed*cx[L.a]);z=0;
    }
    ends_vjp(m,b);
    for(int a=0;a<9;a++){
        int d=cx[a]+m.nx*cy[a],off=std::max(0,-d);
        if(d<0)std::fill_n(prev[a].data(),-d,0.);
        if(d>0)std::fill_n(prev[a].data()+m.n-d,d,0.);
        std::copy_n(b[a].data()+off+d,m.n-std::abs(d),prev[a].data()+off);
        // Remove the pulls overwritten by wall bounce.
        if(cy[a]>0&&d<m.nx)prev[a][0]=0;
        if(cy[a]<0&&-d<m.nx)prev[a][m.n-1]=0;
    }
    for(int i=0;i<m.nx;i++)for(int a:{2,5,6}){
        int k=i+m.nx*(m.ny-1);
        prev[opp[a]][i]+=b[a][i];prev[a][k]+=b[opp[a]][k];
    }
    int k=0;
    for(auto [i,a,d,h]:m.links){
        double q=2*h,p=qbar[k];
        grad[k]+=p*t.delta[k];
        prev[a][i]+=seed*cx[a];
        if(q<1){prev[a][i]+=q*p;prev[a][i-d]+=(1-q)*p;}
        else{prev[a][i]+=p/q;prev[opp[a]][i]+=(q-1)*p/q;}
        k++;
    }
    b.swap(prev);
}
void indicator(const Grid& m,const Field& adj,int t){
    std::vector<double> tiles(22);
    std::vector<char> solid(m.n);
    for(int i:m.solid)solid[i]=1;
    for(int j=0;j<m.ny;j+=2)for(int i=0;i<m.nx-1;i+=2){
        int k=j*m.nx+i;
        double v[4]={};
        int node[4]={k,k+1,k+m.nx,k+m.nx+1};
        for(int a=0;a<9;a++){
            auto &f=m.f[a];
            double avg=.25*(f[node[0]]+f[node[1]]+f[node[2]]+f[node[3]]);
            for(int b=0;b<4;b++)v[b]+=(avg-f[node[b]])*adj[a][node[b]];
        }
        for(int b=0;b<4;b++)if(!solid[node[b]])tiles[i/m.D]+=std::abs(v[b]);
    }
    std::cerr<<t;for(double v:tiles)std::cerr<<','<<v;
    std::cerr<<'\n';
}
double advance(Grid& m,Tape* t=nullptr){
    m.stream();m.inlet(100,30);m.outlet(100,30,false);
    auto F=m.body();
    if(t)t->save(m);
    m.collide();
    return 2*F.x/(m.U*m.U*m.D);
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    int n=std::stoi(argv[2]);
    if(n<20||n>1600||n%20)return 2;
    Grid m(20,441,.05,true);
    std::ifstream in(argv[1],std::ios::binary);
    for(auto &a:m.f)in.read(reinterpret_cast<char*>(a.data()),8*m.n);
    if(!in||in.peek()!=EOF)return 2;
    for(auto &a:m.f)for(double z:a)if(!std::isfinite(z))return 2;
    constexpr int block=16;
    std::vector<Field> checkpoints;
    double obj=0;
    for(int t=0;t<n;t++){
        if(t%block==0)checkpoints.push_back(m.f);
        double cd=advance(m);
        if((t+1)%10==0&&t+1>n/2)obj+=cd*20/n;
    }
    Field b,prev;
    for(auto p:{&b,&prev})for(auto &a:*p)a.resize(m.n);
    std::vector<Tape> tape(block);
    std::vector<double> grad(m.links.size());
    std::cerr<<std::setprecision(17);
    for(int start=((n-1)/block)*block;start>=0;start-=block){
        int count=std::min(block,n-start);
        m.f=checkpoints[start/block];
        for(int t=0;t<count;t++)advance(m,&tape[t]);
        for(int t=count-1;t>=0;t--){
            int s=start+t+1;
            double seed=s%10==0&&s>n/2?40/(n*m.U*m.U*m.D):0;
            propagate(m,tape[t],b,prev,seed,grad);
        }
        m.f.swap(checkpoints[start/block]);
        indicator(m,b,start);
    }
    std::cout<<std::setprecision(17)<<"index,a,dJ_dblend,objective\n";
    int k=0;
    for(auto L:m.links)std::cout<<L.i<<','<<L.a<<','<<grad[k++]<<','<<obj<<'\n';
}
