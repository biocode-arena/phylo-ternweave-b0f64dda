#pragma once
#include "model.hpp"
constexpr int B=16;
constexpr double minEdge=2e-6,maxEdge=6.0;
template<int Q> struct alignas(64) Block{
    float x[Q][B];
};
template<int Q> using Profile=vector<Block<Q>>;
template<int Q>
inline void multiply(const Block<Q> &a,const Block<Q> &b,Block<Q> &c){
    for(int i=0;i<Q;i++)for(int k=0;k<B;k++)c.x[i][k]=a.x[i][k]*b.x[i][k];
}
template<int Q>
inline void matvec(const float * __restrict__ p,const Block<Q> & __restrict__ a,
                   Block<Q> & __restrict__ out){
    if constexpr(Q==4){
        for(int i=0;i<4;i++)for(int k=0;k<B;k++)
            out.x[i][k]=(a.x[0][k]*p[i*4]+a.x[1][k]*p[i*4+1])+
                        (a.x[2][k]*p[i*4+2]+a.x[3][k]*p[i*4+3]);
    }else{
        for(int i=0;i<Q;i+=4){
            float v[4][B]={};
            for(int j=0;j<Q;j++){
                for(int h=0;h<4;h++)
                    for(int k=0;k<B;k++)v[h][k]+=p[(i+h)*Q+j]*a.x[j][k];
            }
            memcpy(out.x[i],v,sizeof(v));
        }
    }
}
template<int Q> inline void normalize(Block<Q> &a,float *logscale=nullptr){
    float m[B]={};
    for(int i=0;i<Q;i++)for(int k=0;k<B;k++)m[k]=max(m[k],a.x[i][k]);
    if(logscale)for(int k=0;k<B;k++)logscale[k]+=logf(max(m[k],1e-35f));
    for(int k=0;k<B;k++)m[k]=1.f/max(m[k],1e-35f);
    for(int i=0;i<Q;i++)for(int k=0;k<B;k++)a.x[i][k]*=m[k];
}
// Cached transitions, with interpolation on a geometric time axis.
template<int Q> struct Library{
    using Matrix=array<float,Q*Q>;
    const Model<Q>& model;
    vector<Matrix> cache;
    static constexpr int steps=1024;
    Library(const Model<Q>& m):model(m),cache(steps+1){
        for(int i=0;i<=steps;i++)m.transition(cache[i].data(),exp(-20.+i*(25./steps)));
    }
    void get(double t,float *p)const{
        double x=clamp((log(max(t,1e-10))+20.)*(steps/25.),0.,steps-.0000001);
        int h=x;
        float u=x-h;
        for(int i=0;i<Q*Q;i++)p[i]=cache[h][i]+u*(cache[h+1][i]-cache[h][i]);
    }
};
struct Order{
    int root;
    vector<int> parent,down,up,height;
    vector<vector<int>> layers;
    explicit Order(const Tree &t):root(t.center()),parent(t.size(),-1),height(t.size()){
        layers.push_back({root});
        for(int k=0;k<(int)layers.size();k++){
            vector<int> nxt;
            for(int u:layers[k]){
                down.push_back(u);
                if(u>=t.n)for(int v:t[u].adj)if(v!=parent[u]){
                    parent[v]=u; nxt.push_back(v);
                }
            }
            if(!nxt.empty())layers.push_back(move(nxt));
        }
        up.assign(down.rbegin(),down.rend());
        for(int u:up)if(u!=root)height[parent[u]]=max(height[parent[u]],height[u]+1);
    }
};

// Estimate site rates by marginalizing over a log-spaced grid. The
// mixing proportions are fitted by pooling evidence across sites.
template<int Q> Vec siteRates(const Data& d,const Tree& t,const Library<Q> &lib){
    Order order(t);
    const int g=17;
    const int count=(d.sites+B-1)/B;
    const int chunk=32;
    const int pieces=(count+chunk-1)/chunk;
    const double step=log(1.56);
    Vec grid(g);
    for(int i=0;i<g;i++)grid[i]=exp(step*(i-11));
    vector<vector<float>> logs(g,vector<float>(count*B));
    // Stack allocation plan for a postorder traversal
    vector<int> slot(t.size()),post;
    vector<int> spare;
    int high=0;
    auto plan=[&](auto &&self,int u)->void{
        if(u>=t.n){
            vector<int> kids;
            for(int v:t[u].adj)if(v!=order.parent[u])kids.push_back(v);
            sort(kids.begin(),kids.end(),[&](int a,int b){return order.height[a]>order.height[b];});
            for(int v:kids)self(self,v);
            for(int v:kids)spare.push_back(slot[v]);
        }
        if(spare.empty())spare.push_back(high++);
        slot[u]=spare.back();spare.pop_back();
        post.push_back(u);
    };
    plan(plan,order.root);
    int threads=min(omp_get_max_threads(),max(1,int(1.+double(d.sites)*d.n*Q/150000)));
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for(int job=0;job<g*pieces;job++){
        int r=job/pieces,lo=job%pieces*chunk,hi=min(count,lo+chunk);
        vector<Profile<Q>> stack(high,Profile<Q>(hi-lo));
        for(int u:post){
            int p=order.parent[u];
            auto &out=stack[slot[u]];
            float tr[Q*Q];
            if(p!=-1)lib.get(t.length(u,p)*grid[r],tr);
            if(u<d.n){
                const auto &tip=d.seq[u];
                for(int b=lo;b<hi;b++){
                    auto &z=out[b-lo];
                    for(int k=0;k<B;k++){
                        int a=b*B+k<d.sites?tip[b*B+k]:gap;
                        for(int i=0;i<Q;i++)z.x[i][k]=(a==gap?1.f:tr[i*Q+a]);
                    }
                }
            }else{
                int idx=p<0?2:t[u].slot(p);
                auto &a=stack[slot[t[u].adj[(idx+1)%3]]],&c=stack[slot[t[u].adj[(idx+2)%3]]];
                for(int b=lo;b<hi;b++){
                    Block<Q> l;
                    multiply(a[b-lo],c[b-lo],l);
                    float *logp=logs[r].data()+b*B;
                    if(p<0){
                        auto &z=stack[slot[t[u].adj[2]]][b-lo];
                        float h[B]={};
                        for(int i=0;i<Q;i++)for(int k=0;k<B;k++)h[k]+=float(lib.model.pi[i])*l.x[i][k]*z.x[i][k];
                        for(int k=0;k<B;k++)logp[k]+=logf(max(h[k],1e-35f));
                    }else{
                        normalize(l,logp);
                        matvec(tr,l,out[b-lo]);
                    }
                }
            }
        }
    }
    Vec weight(g),prior(g),rates(d.sites);
    for(int i=0;i<g;i++)weight[i]=prior[i]=pow(grid[i],.9)*exp(-.9*grid[i]);
    for(int j=0;j<d.sites;j++){
        double hi=-1e30;
        for(auto &x:logs)hi=max(hi,double(x[j]));
        for(auto &x:logs)x[j]=exp(x[j]-hi);
    }
    for(int it=0;it<15;it++){
        Vec mass(g);
        for(int j=0;j<d.sites;j++){
            double z=0,s=0;
            for(int i=0;i<g;i++){
                double a=logs[i][j]*weight[i];z+=a;s+=a*grid[i];
            }
            for(int i=0;i<g;i++)mass[i]+=logs[i][j]*weight[i]/z;
            rates[j]=s/z;
        }
        for(int i=0;i<g;i++)weight[i]=.9*mass[i]+.05*(mass[max(0,i-1)]+mass[min(g-1,i+1)])+prior[i];
    }
    double avg=accumulate(rates.begin(),rates.end(),0.)/d.sites;
    for(auto &x:rates)x=clamp(x/avg,.008,12.);
    return rates;
}

template<int Q> struct Kernel {
    using M=Model<Q>;
    using P=Profile<Q>;
    using Bl=Block<Q>;
    const Library<Q> &lib;
    const M &model;
    const Data &d;
    int blocks;
    struct Group{int lo,hi;double rate;};
    vector<Group> groups;
    vector<vector<Byte>> tips;
    vector<int> perm;
    Kernel(const Library<Q>& l,const Data &data,const Vec &rates):lib(l),model(l.model),d(data){
        // Keep directional likelihoods and the per-worker scratch
        // profiles within a common memory budget. For very long alignments
        // thin evenly across the input, before rate sorting. This limit
        // applies independently to each per-locus search.
        int slots=3*d.n+40*omp_get_max_threads();
        int capacity=(16LL<<30)/(sizeof(Bl)*slots);
        int cols=min(d.sites,B*max(1,capacity));
        perm.resize(cols);
        if(cols==d.sites)iota(perm.begin(),perm.end(),0);
        else{
            mt19937 rng(417);
            for(int i=0;i<cols;i++){
                int lo=int64_t(i)*d.sites/cols;
                int hi=int64_t(i+1)*d.sites/cols;
                perm[i]=lo+rng()%(hi-lo);
            }
            cerr<<"memory-limited search  "<<cols<<" of "<<d.sites<<" columns\n";
        }
        stable_sort(perm.begin(),perm.end(),[&](int i,int j){return rates[i]<rates[j];});
        blocks=(cols+B-1)/B;
        for(int b=0;b<blocks;){
            int end=min(cols,(b+1)*B);
            double s=0;
            for(int k=b*B;k<end;k++)s+=rates[perm[k]];
            double avg=s/(end-b*B);
            int j=b+1;
            while(j<blocks&&rates[perm[min(cols,(j+1)*B)-1]]<=avg*1.17){
                for(int k=j*B;k<min(cols,(j+1)*B);k++)s+=rates[perm[k]];
                j++;
            }
            groups.push_back({b,j,s/(min(cols,j*B)-b*B)});
            b=j;
        }
        tips.assign(d.n,vector<Byte>(blocks*B,gap));
        for(int u=0;u<d.n;u++)for(int i=0;i<cols;i++)tips[u][i]=d.seq[u][perm[i]];
    }
    void leaf(int u,P &out)const{
        out.resize(blocks);
        const auto &a=tips[u];
        if(!d.bias[u].empty()){
            // Approximate a terminal shift by a mixture of the ordinary
            // observation and an independent draw from an enriched profile.
            // Make the mixture weaker for conserved columns.
            auto &f=d.bias[u];
            double eps=0;
            for(int i=0;i<Q;i++)eps=max(eps,(model.pi[i]-f[i])/(model.pi[i]+(Q==4?.01:.015)));
            eps=min(eps,Q==4?.65:.32);
            double mean=0;
            for(auto &g:groups)mean+=(g.hi-g.lo)*(1-exp(-g.rate));
            mean/=blocks;
            for(auto &g:groups){
                double w=min(.83/max(eps,.001),(1-exp(-g.rate))/mean);
                double extra[Q],sum=0;
                for(int i=0;i<Q;i++){
                    extra[i]=max(0.,f[i]-(1-eps)*model.pi[i]);sum+=extra[i];
                }
                w=min(w,.85/max(sum,.001));
                for(int b=g.lo;b<g.hi;b++)for(int j=0;j<B;j++){
                    int x=a[b*B+j];
                    float val=x==gap?1:float(w*extra[x]/(1-w*sum+w*extra[x]));
                    for(int i=0;i<Q;i++)out[b].x[i][j]=i==x?1.f:val;
                }
            }
            return;
        }

        for(int b=0;b<blocks;b++)for(int i=0;i<Q;i++)for(int k=0;k<B;k++)
            out[b].x[i][k]=(a[b*B+k]==i||a[b*B+k]==gap)?1.f:0.f;
    }
    void product(const P &a,const P &b,P &out,bool scale=false)const{
        out.resize(blocks);
        for(int i=0;i<blocks;i++){
            multiply(a[i],b[i],out[i]);
            if(scale)normalize(out[i]);
        }
    }
    void pass(const P &raw,double t,P &out)const{
        out.resize(blocks);
        for(auto &g:groups){
            float tr[Q*Q];
            lib.get(g.rate*t,tr);
            for(int b=g.lo;b<g.hi;b++)matvec(tr,raw[b],out[b]);
        }
    }
    // L(t) = L(0) + sum_{i>0} coeff_i * expm1(rate*eigenvalue_i*t).
    // Using L(0) directly improves conditioning near polytomies.
    void table(const P &a,const P &b,P &out)const{
        out.resize(blocks);
        for(int s=0;s<blocks;s++){
            Bl u,v;
            matvec(model.project,a[s],u);
            matvec(model.project,b[s],v);
            auto &z=out[s];
            float same[B]={};
            for(int i=0;i<Q;i++)for(int k=0;k<B;k++)
                same[k]+=float(model.pi[i])*a[s].x[i][k]*b[s].x[i][k];
            for(int k=0;k<B;k++)z.x[0][k]=same[k];
            for(int i=1;i<Q;i++)for(int k=0;k<B;k++)z.x[i][k]=u.x[i][k]*v.x[i][k];
        }
    }
    template<bool deriv> double eval(const P &tab,double t,double &curv)const{
        double sum=0;
        curv=0;
        for(auto &g:groups){
            float h[Q],dh[Q],ddh[Q];
            for(int i=1;i<Q;i++){
                double r=g.rate*model.ev[i];
                double e=exp(t*r);
                h[i]=e-1;dh[i]=e*r;ddh[i]=e*r*r;
            }
            for(int b=g.lo;b<g.hi;b++){
                const auto &z=tab[b];
                float l[B],dl[B]={},ddl[B]={};
                memcpy(l,z.x[0],sizeof(l));
                for(int i=1;i<Q;i++)for(int k=0;k<B;k++){
                    l[k]+=z.x[i][k]*h[i];
                    if constexpr(deriv){
                        dl[k]+=z.x[i][k]*dh[i];
                        ddl[k]+=z.x[i][k]*ddh[i];
                    }
                }
                float a=0,f=0;
                if constexpr(deriv){
                    for(int k=0;k<B;k++){
                        float inv=1.f/max(1e-28f,l[k]);
                        float v=dl[k]*inv;
                        a+=v;f+=ddl[k]*inv-v*v;
                    }
                }else{
                    for(int k=0;k<B;k++)l[k]=logf(max(l[k],1e-28f));
                    for(int k=0;k<B;k++)a+=l[k];

                }
                sum+=a;curv+=f;
            }
        }
        return sum;
    }
    double logL(const P &tab,double t)const{
        double tmp;
        return eval<false>(tab,t,tmp);
    }
    double optimize(const P &tab,double t,int iters=6)const{
        double lo=minEdge,hi=maxEdge;
        t=clamp(t,lo,hi);
        for(int it=0;it<iters;it++){
            double dd;
            double slope=eval<true>(tab,t,dd);
            if(abs(slope)<.0001)break;
            if(slope>0)lo=t;
            else hi=t;
            double next=dd<0?t-slope/dd:(slope>0?hi:lo);
            if(slope>0){
                if(next>=hi&&hi<maxEdge)next=.5*(hi+t);
                next=min(next,min(hi,t*3+.01));
            }else{
                if(next<=lo)next=lo==minEdge?max(lo,t*.12):.5*(lo+t);
            }
            if(abs(next-t)<.001*t+1e-6){t=next;break;}
            t=next;
        }
        return t;
    }
};
