#pragma once
#include "search.hpp"

// Fixed-backbone, independent local likelihoods for each locus. Saturate
// strong evidence so a single long or fast gene has at most one vote.
template<int Q> void voteLoci(Tree &t,const Data &data,const Library<Q> &lib,const Vec &rates){
    if(data.loci.size()<2)return;
    using S=Search<Q>;
    vector<int> active;
    for(int round=0;round<4;round++){
        vector<pair<int,int>> edges;
        for(int u=t.n;u<int(t.size());u++)for(int v:t[u].adj)
            if(v>u&&(active.empty()||active[u]||active[v]))edges.emplace_back(u,v);
        vector<array<double,3>> votes(edges.size());
        vector<double> informative(edges.size());
        Order order(t);
        for(const auto &l:data.loci){
            if(!timeLeft())return;
            Data local(data,l);
            Vec r(rates.begin()+l.start,rates.begin()+l.end);
            Kernel<Q> kernel(lib,local,r);
            Tree gene=t;
            S search(gene,kernel);
            // Count terminals with at least one known character in each
            // component. A missing component cannot discriminate the NNI.
            vector<int> known(t.size());
            for(int u:order.up){
                if(u<t.n)known[u]=any_of(local.seq[u].begin(),local.seq[u].end(),[](Byte x){return x!=gap;});
                if(u!=order.root)known[order.parent[u]]+=known[u];
            }
            if(known[order.root]<4)continue;
            search.sweep(false,true);
            search.sweep(true,false);
            #pragma omp parallel num_threads(search.workers)
            {
                typename S::Trial tr(search);
                #pragma omp for schedule(dynamic,3)
                for(int j=0;j<int(edges.size());j++){
                    auto [u,v]=edges[j];
                    bool present=true;
                    for(int a:{u,v})for(int b:t[a].adj)if(b!=u&&b!=v){
                        int count=order.parent[b]==a?known[b]:known[order.root]-known[a];
                        if(!count)present=false;
                    }
                    if(!present)continue;
                    array<double,3> score;
                    tr.test(u,v,1,&score);
                    double maxll=*max_element(score.begin(),score.end());
                    double z=0;
                    for(double &x:score){x=exp(.9*(x-maxll));z+=x;}
                    for(int h=0;h<3;h++)votes[j][h]+=score[h]/z;
                    informative[j]+=1.;
                }
            }
        }
        vector<Move> moves;
        for(int j=0;j<int(edges.size());j++){
            auto [u,v]=edges[j];
            auto &w=votes[j];
            int best=w[1]>w[2]?1:2;
            double gain=w[best]-w[0];
            if(informative[j]<2||gain<.12+.035*round||w[best]-w[3-best]<.04)continue;
            int x=t[u].slot(v),y=t[v].slot(u);
            array<int,4> side={t[u].adj[(x+1)%3],t[u].adj[(x+2)%3],
                               t[v].adj[(y+1)%3],t[v].adj[(y+2)%3]};
            array<double,5> len;
            for(int h=0;h<4;h++)len[h]=t.length(h<2?u:v,side[h]);
            swap(side[1],side[best+1]);swap(len[1],len[best+1]);
            len[4]=clamp(t.length(u,v),.001,.1);
            moves.push_back({u,v,side,len,gain});
        }
        int changed=S::apply(t,moves,active);
        cerr<<"locus vote "<<changed<<"   "<<elapsed()<<"s\n";
        if(!changed)break;
    }
}
