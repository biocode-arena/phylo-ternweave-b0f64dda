#pragma once
#include "base.hpp"
using Matrix=vector<vector<float>>;
#ifdef __AVX2__
#include <immintrin.h>
#endif

// 32 columns per word for nucleotides, or per SIMD register for proteins.
// In both encodings, compare only the pairwise intersection of known sites.
struct Pack {
    struct Segment{int lo,hi;};
    struct Word{uint64_t value,mask;};
    vector<Segment> segments;
    vector<vector<Word>> nt;
    vector<vector<Byte>> aa;
    bool complete=true;
    explicit Pack(const Data &d){
        int count=0;
        for(const auto &p:d.loci){
            int next=count+(p.end-p.start+31)/32;
            segments.push_back({count,next});count=next;
        }
        if(d.q==4)nt.resize(d.n,vector<Word>(count));
        else aa.resize(d.n,vector<Byte>(32*count,gap));
        for(int u=0;u<d.n;u++){
            for(size_t i=0;i<segments.size();i++){
                int lo=d.loci[i].start;
                for(int j=lo;j<d.loci[i].end;j++){
                    int state=d.seq[u][j];
                    if(state==gap){complete=false;continue;}
                    int pos=segments[i].lo*32+j-lo;
                    if(d.q==4){
                        Word &w=nt[u][pos/32];
                        int shift=2*(pos%32);
                        w.value|=uint64_t(state)<<shift;
                        w.mask|=uint64_t(1)<<shift;
                    }else aa[u][pos]=state;
                }
            }
        }
    }
    template<bool DNA,bool full> pair<int,int> counts(int i,int j,Segment s,int width)const{
        int valid=0,delta=0;
        if constexpr(DNA){
            for(int k=s.lo;k<s.hi;k++){
                auto a=nt[i][k],b=nt[j][k];
                uint64_t word=a.value^b.value;
                uint64_t mask=full?0x5555555555555555ULL:a.mask&b.mask;
                delta+=__builtin_popcountll((word|(word>>1))&mask);
                if(!full)valid+=__builtin_popcountll(mask);
            }
        }else{
            const Byte *u=aa[i].data(),*v=aa[j].data();
#ifdef __AVX2__
            for(int k=s.lo;k<s.hi;k++){
                auto a=_mm256_loadu_si256((const __m256i*)(u+k*32));
                auto b=_mm256_loadu_si256((const __m256i*)(v+k*32));
                unsigned eq=_mm256_movemask_epi8(_mm256_cmpeq_epi8(a,b));
                if constexpr(full)delta+=__builtin_popcount(~eq);
                else{
                    unsigned ok=~_mm256_movemask_epi8(_mm256_or_si256(a,b));
                    valid+=__builtin_popcount(ok);
                    delta+=__builtin_popcount(ok&~eq);
                }
            }
#else
            for(int k=s.lo*32;k<s.hi*32;k++){
                int ok=u[k]!=gap&&v[k]!=gap;
                valid+=ok;delta+=ok&(u[k]!=v[k]);
            }
#endif
        }
        return {full?width:valid,delta};
    }
};
template<bool DNA,bool full> Matrix comparePairs(const Data &d,const Pack &pack){
    int n=d.n;
    Matrix D(n,vector<float>(n));
    double sat=1-inner_product(d.freq.begin(),d.freq.end(),d.freq.begin(),0.);
    double shape=DNA?.85:1.25;
    auto correction=[&](double x,int m){
        double p=(x+.5)/(m+1.);
        double z=1-p/sat;
        return min(5.,sat*shape*(pow(max(.08,z),-1/shape)-1));
    };
    vector<Vec> lookup;
    if(full)for(auto &p:d.loci){
        int width=p.end-p.start;
        Vec a(width+1);
        for(int i=0;i<=width;i++)a[i]=correction(i,width);
        lookup.emplace_back(move(a));
    }
    // Estimate relative rates for incomplete supermatrices. The expected
    // amount of evolution in a pair depends on the loci they share.
    Vec relative(d.loci.size(),1.);
    if(!full&&relative.size()>1&&n>4){
        double weighted=0;
        mt19937 rng(197);
        vector<pair<int,int>> sample;
        for(int it=0;it<min(2048,4*n);it++){
            int a=rng()%n,b=rng()%(n-1);
            sample.emplace_back(a,b+(b>=a));
        }
        for(size_t p=0;p<relative.size();p++){
            int width=d.loci[p].end-d.loci[p].start;
            double mean=0,weight=0;
            for(auto [i,j]:sample){
                auto [m,x]=pack.counts<DNA,false>(i,j,pack.segments[p],width);
                if(m<max(1,width/8))continue;
                mean+=correction(x,m)*m;
                weight+=m;
            }
            relative[p]=(mean+width*2)/(weight+width*2);
            weighted+=width*relative[p];
        }
        for(auto &v:relative)v=clamp(v*d.sites/weighted,.12,6.);
    }
    int threads=min(omp_get_max_threads(),max(1,int(1.+double(n)*n*d.sites/10000000)));
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for(int i=0;i<n;i++){
        for(int j=0;j<i;j++){
            double dist=0,w=0;
            double scale=1,offset=0;
            if(d.biased&&(!d.bias[i].empty()||!d.bias[j].empty())){
                auto &p=d.bias[i].empty()?d.freq:d.bias[i];
                auto &q=d.bias[j].empty()?d.freq:d.bias[j];
                double same=inner_product(p.begin(),p.end(),q.begin(),0.);
                double a=1-inner_product(p.begin(),p.end(),p.begin(),0.);
                double b=1-inner_product(q.begin(),q.end(),q.begin(),0.);
                scale=sat/sqrt(a*b);
                offset=sat-scale*(1-same);
            }
            for(size_t p=0;p<pack.segments.size();p++){
                auto [m,x]=pack.counts<DNA,full>(i,j,pack.segments[p],d.loci[p].end-d.loci[p].start);
                if(m){
                    double r;
                    if(scale!=1||offset!=0)r=correction(max(.55*x,scale*x+offset*m),m);
                    else r=full?lookup[p][x]:correction(x,m);
                    dist+=m*r;w+=m*relative[p];
                }
            }
            D[i][j]=D[j][i]=w?dist/w:-1;
        }
    }
    if(!full){
        // A short path through a taxon overlapping both endpoints gives
        // a distance estimate. Restrict this to nearby intermediates in
        // large alignments, keeping a separate read-only upper triangle.
        vector<vector<int>> pivots(n);
        #pragma omp parallel for schedule(dynamic,16) num_threads(threads)
        for(int i=0;i<n;i++){
            if(find(D[i].begin(),D[i].end(),-1.f)==D[i].end())continue;
            auto &v=pivots[i];
            for(int k=0;k<n;k++)if(k!=i&&D[i][k]>=0)v.push_back(k);
            if(v.size()>64){
                nth_element(v.begin(),v.begin()+64,v.end(),[&](int a,int b){return D[i][a]<D[i][b];});
                v.resize(64);
            }
        }
        #pragma omp parallel for schedule(dynamic,8) num_threads(threads)
        for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(D[i][j]<0){
            float s=5;
            for(int a:{i,j})for(int k:pivots[a]){
                float x=D[min(i,k)][max(i,k)],y=D[min(j,k)][max(j,k)];
                if(x>=0&&y>=0)s=min(s,x+y);
            }
            D[i][j]=-1-s;
        }
        for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(D[i][j]<0)D[i][j]=D[j][i]=-1-D[i][j];
    }
    return D;
}
Matrix distances(const Data &d){
    Pack p(d);
    if(d.q==4)return p.complete?comparePairs<true,true>(d,p):comparePairs<true,false>(d,p);
    return p.complete?comparePairs<false,true>(d,p):comparePairs<false,false>(d,p);
}
// Save a few near neighbors of each terminal before matrix reduction.
// Include a second ranking that discounts pendant divergence.
Anchors anchorTips(const Matrix &D){
    int n=D.size();
    if(n<12)return {};
    Anchors out(n);
    Vec mean(n);
    for(int i=0;i<n;i++)mean[i]=accumulate(D[i].begin(),D[i].end(),0.)/(n-2);
    #pragma omp parallel for schedule(static) if(n>512)
    for(int i=0;i<n;i++){
        array<pair<double,int>,5> plain,adjusted;
        plain.fill({1e10,-1});adjusted=plain;
        auto add=[](auto &list,double dist,int j){
            if(dist>=list.back().first)return;
            int k=list.size()-1;
            while(k>0&&list[k-1].first>dist){list[k]=list[k-1];k--;}
            list[k]={dist,j};
        };
        for(int j=0;j<n;j++)if(i!=j){
            add(plain,D[i][j],j);
            add(adjusted,D[i][j]-.9*mean[j],j);
        }
        auto &top=out[i];
        for(auto p:plain)top.push_back(p.second);
        for(auto p:adjusted)if(find(top.begin(),top.end(),p.second)==top.end())top.push_back(p.second);
    }
    return out;
}
// Variance-weighted neighbor joining. Maintain a lower bound on each
// row minimum using the largest change in the column correction.
Tree join(Matrix D){
    int n=D.size();
    Tree t(n);
    if(n<3)return t;
    Matrix V=D;
    vector<int> id(n);
    iota(id.begin(),id.end(),0);
    Vec sums(n),bias(n),bound(n,-1e10),change(n);
    for(int i=0;i<n;i++){
        sums[i]=accumulate(D[i].begin(),D[i].end(),0.);
        bias[i]=sums[i]/(n-2);
    }
    for(int m=n;m>3;m--){
        int z=m-1;
        int a=-1,b=-1;
        double best=1e12;
        int first=min_element(bound.begin(),bound.begin()+m)-bound.begin();
        for(int r=0;r<m;r++){
            int i=first+r;if(i>=m)i-=m;
            if(bound[i]>best+1e-9)continue;
            double x=1e10;
            auto row=D[i].data();
            #pragma omp simd reduction(min:x)
            for(int j=0;j<m;j++)x=min(x,j==i?1e10:row[j]-bias[j]);
            bound[i]=x-bias[i];
            if(bound[i]<best){
                best=bound[i];a=i;
                for(int j=0;j<m;j++)if(i!=j&&row[j]-bias[j]<=x+1e-10){b=j;break;}
            }
        }
        if(a>b)swap(a,b);
        double dij=D[a][b],delta=bias[a]-bias[b];
        double la=.5*(dij+delta),lb=dij-la;
        int u=n+(n-m);
        t.link(id[a],u,la);t.link(id[b],u,lb);
        double dv=0;
        for(int k=0;k<m;k++)dv+=V[b][k]-V[a][k];
        double w=V[a][b]>1e-9?clamp(.5+.5*dv/((m-2)*V[a][b]),0.,1.):.5;
        sums[a]=0;
        double largest=-1e10,vab=V[a][b];
        for(int k=0;k<m;k++)if(k!=a&&k!=b){
            float h=w*(D[a][k]-la)+(1-w)*(D[b][k]-lb);
            float v=w*V[a][k]+(1-w)*V[b][k]-w*(1-w)*vab;
            sums[k]+=double(h)-D[a][k]-D[b][k];
            sums[a]+=h;
            D[k][a]=D[a][k]=h;
            V[k][a]=V[a][k]=v;
            double next=sums[k]/(m-3);
            change[k]=next-bias[k];bias[k]=next;
            largest=max(largest,change[k]);
        }
        bias[a]=sums[a]/(m-3);id[a]=u;
        bound[a]=1e10;
        for(int k=0;k<m;k++)if(k!=a&&k!=b){
            double q=D[a][k]-bias[k]-bias[a];
            bound[k]=min(q,bound[k]-change[k]-largest);
            bound[a]=min(bound[a],q);
        }
        if(b!=z){
            swap(D[b],D[z]);swap(V[b],V[z]);
            for(int k=0;k<z;k++){D[k][b]=D[k][z];V[k][b]=V[k][z];}
            id[b]=id[z];bias[b]=bias[z];sums[b]=sums[z];bound[b]=bound[z];
        }
    }
    for(int i=0;i<3;i++)t.link(id[i],2*n-3,.5*(D[i][(i+1)%3]+D[i][(i+2)%3]-D[(i+1)%3][(i+2)%3]));
    return t;
}
