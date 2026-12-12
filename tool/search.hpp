#pragma once
#include "likelihood.hpp"
struct Move{
    int u=-1,v=-1;
    array<int,4> side{};
    array<double,5> lengths{};
    double gain=0;
};
template<int Q> struct Search {
    using P=Profile<Q>;
    using K=Kernel<Q>;
    Tree &t;
    const Data &d;
    const K &ker;
    int n,workers;
    vector<array<P,3>> incoming;
    Search(Tree &tree,const K &k):t(tree),d(k.d),ker(k),n(t.n),incoming(t.size()-n){
        workers=min(omp_get_max_threads(),max(1,int(1.+double(n)*k.blocks*B*Q/150000)));
    }
    P &message(int u,int from){return incoming[u-n][t[u].slot(from)];}
    const P &message(int u,int from)const{return incoming[u-n][t[u].slot(from)];}
    void raw(int u,int excl,P &p)const{
        if(u<n)ker.leaf(u,p);
        else{
            auto &m=incoming[u-n];
            int s=t[u].slot(excl);
            ker.product(m[(s+1)%3],m[(s+2)%3],p,true);
        }
    }
    // Pass messages both ways. A branch can be fitted once conditional
    // likelihoods at both its ends are available.
    // Partition the two traversals at small clades. Their interiors run
    // as independent jobs, with the connectors visited in dependency order.
    void sweep(bool upfit,bool downfit,const vector<int>* local=nullptr){
        Order order(t);
        vector<int> size(t.size(),1),job(t.size(),-1),trunk;
        for(int u:order.up)if(u!=order.root)size[order.parent[u]]+=size[u];
        int threads=min(workers,max(1,int(1.+double(n)*kSize()/360000)));
        int limit=max(12,int(t.size())/(threads*5));
        vector<vector<int>> pieces;
        for(int u:order.down)if(u!=order.root){
            int p=order.parent[u];
            if(threads>1&&size[u]<=limit){
                if(job[p]<0){job[u]=pieces.size();pieces.emplace_back();}
                else job[u]=job[p];
            }
            if(local&&!(*local)[u]&&!(*local)[p])continue;
            // Both child edges of p must share a job. Fitting either
            // reads the incoming message written by its sibling.
            if(job[p]<0)trunk.push_back(u);
            else pieces[job[p]].push_back(u);
        }
        auto run=[&](const vector<int>&work,bool down,P&x,P&y,P&tab){
            bool fit=down?downfit:upfit;
            for(int i=0;i<(int)work.size();i++){
                int u=work[down?i:work.size()-1-i],v=order.parent[u];
                if(down)swap(u,v);
                if(!fit&&v<n)continue;
                raw(u,v,x);
                double len=t.length(u,v);
                if(fit){
                    raw(v,u,y);
                    ker.table(x,y,tab);
                    len=ker.optimize(tab,max(len,.0003));
                    t.setlen(u,v,len);
                }
                if(v>=n)ker.pass(x,len,message(v,u));
            }
        };
        if(pieces.empty()){
            P x,y,tab;
            run(trunk,false,x,y,tab);
            run(trunk,true,x,y,tab);
            return;
        }
        #pragma omp parallel num_threads(threads)
        {
            P x,y,tab;
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<(int)pieces.size();i++)run(pieces[i],false,x,y,tab);
            #pragma omp single
            {
                run(trunk,false,x,y,tab);
                run(trunk,true,x,y,tab);
            }
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<(int)pieces.size();i++)run(pieces[i],true,x,y,tab);
        }
    }
    int kSize()const{return ker.blocks*B*Q;}
    struct Trial{
        array<P,4> outer,prop;
        P tmp1,tmp2,tab,other;
        array<const P*,4> in;
        array<double,5> len;
        array<int,4> side;
        const Search &s;
        const K &k;
        Trial(const Search &s):s(s),k(s.ker){}
        double central(){
            k.product(*in[0],*in[1],tmp1);
            k.product(*in[2],*in[3],tmp2);
            k.table(tmp1,tmp2,tab);
            len[4]=k.optimize(tab,len[4]);
            return k.logL(tab,len[4]);
        }
        void arms(int iterations){
            for(int pass=0;pass<iterations;pass++){
                for(int a=0;a<=2;a+=2){
                    k.product(*in[a^2],*in[a^3],tmp1);
                    k.pass(tmp1,len[4],other);
                    int first=int(len[a]<len[a+1]);for(int w=0;w<2;w++){
                        int j=a+(w^first);
                        k.product(*in[j^1],other,tmp2);
                        k.table(outer[j],tmp2,tab);
                        len[j]=k.optimize(tab,max(len[j],.0003),5);
                        k.pass(outer[j],len[j],prop[j]);in[j]=&prop[j];
                    }
                }
                if(pass+1<iterations)central();
            }
        }
        Move test(int u,int v,int thorough,array<double,3>* evidence=nullptr){
            const Tree& t=s.t;
            int x=t[u].slot(v),y=t[v].slot(u);
            array<int,4> orig={t[u].adj[(x+1)%3],t[u].adj[(x+2)%3],
                               t[v].adj[(y+1)%3],t[v].adj[(y+2)%3]};
            array<double,5> start;
            array<const P*,4> initial;
            for(int j=0;j<4;j++){
                int p=j<2?u:v;
                initial[j]=&s.message(p,orig[j]);start[j]=t.length(p,orig[j]);
            }
            start[4]=t.length(u,v);
            in=initial;len=start;
            double ref=central(),zero=k.logL(tab,minEdge);
            start[4]=len[4];
            Move best;
            if(evidence)*evidence={ref,zero,zero};
            if(ref-zero>(evidence?22:thorough?30:13))return best;
            for(int j=0;j<4;j++)s.raw(orig[j],j<2?u:v,outer[j]);
            double maxll=ref;
            if(thorough){
                arms(1);
                ref=max(ref,central());
                maxll=ref;
                if(evidence)(*evidence)[0]=ref;
            }
            for(int alt=2;alt<=3;alt++){
                in=initial;side=orig;len=start;
                swap(side[1],side[alt]);swap(in[1],in[alt]);
                swap(outer[1],outer[alt]);swap(len[1],len[alt]);
                len[4]=.02;
                double ll=central();
                if(thorough||ll>zero+.01||ref-zero<3){
                    if(len[4]<.0001&&start[4]>.01)len[4]=.015;
                    arms(thorough?2:1);
                    ll=central();
                }
                if(evidence)(*evidence)[alt-1]=ll;
                if(ll>maxll+.0005){
                    maxll=ll;best={u,v,side,len,ll-ref};
                }
                swap(outer[1],outer[alt]);
            }
            return best;
        }
    };
    int nni(int thorough,vector<int>&active){
        vector<pair<int,int>> tasks;
        for(int u=n;u<(int)t.size();u++)for(int v:t[u].adj)
            if(v>u&&(active.empty()||active[u]||active[v]))tasks.emplace_back(u,v);
        vector<Move> moves(tasks.size());
        #pragma omp parallel num_threads(workers)
        {
            Trial tr(*this);
            #pragma omp for schedule(dynamic,2)
            for(int i=0;i<(int)tasks.size();i++){
                auto [u,v]=tasks[i];
                moves[i]=tr.test(u,v,thorough);
            }
        }
        return apply(t,moves,active);
    }
    static int apply(Tree &t,vector<Move> &moves,vector<int>&active){
        int n=t.n;
        stable_sort(moves.begin(),moves.end(),[](auto &a,auto &b){return a.gain>b.gain;});
        vector<bool> used(t.size(),false);
        active.assign(t.size(),0);
        int done=0;
        for(auto &m:moves){
            if(m.gain<.002)break;
            int u=m.u,v=m.v;
            if(used[u]||used[v])continue;
            used[u]=used[v]=true;
            for(int a:m.side)used[a]=true;
            int old=(t[u].adj[0]==m.side[2]||t[u].adj[1]==m.side[2]||t[u].adj[2]==m.side[2])?m.side[2]:m.side[3];
            t.swapSides(u,old,v,m.side[1]);
            for(int j=0;j<4;j++)t.setlen(m.side[j],j<2?u:v,m.lengths[j]);
            t.setlen(u,v,m.lengths[4]);
            auto mark=[&](auto &&self,int a,int p,int h)->void{
                if(a<n)return;
                active[a]=1;
                if(h)for(int b:t[a].adj)if(b!=p)self(self,b,a,h-1);
            };
            mark(mark,u,v,3);mark(mark,v,u,3);
            done++;
        }
        return done;
    }
    void refine(int rounds,bool quick=true){
        sweep(false,true);
        sweep(true,true);
        sweep(true,false);
        vector<int> active;
        bool finalPass=!quick;
        for(int i=0;i<rounds&&timeLeft();i++){
            int moves=nni(finalPass,active);
            cerr<<"NNI "<<moves<<"   "<<elapsed()<<"s\n";
            if(!moves&&finalPass)break;
            if(!finalPass&&(moves<=max(n/250,1)||i>=rounds/2)){
                finalPass=true;active.clear();
            }
            const auto *region=active.empty()?nullptr:&active;
            sweep(false,true,region);
            sweep(true,false,region);
        }
        if(!active.empty()&&timeLeft())sweep(true,false);
    }
};
