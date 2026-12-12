#pragma once
#include "search.hpp"

// Reattach a subtree to a different edge of the remaining tree. The
// likelihood ratio for inserting the subtree is local once the messages
// of the remaining tree are known. Only the cut-to-target path changes.
struct Shift {
    int u,a,b,c,x,y;
    double span,ta,tx,ty,gain=0;
    vector<int> path;
};
template<int Q> struct Regraft{
    using P=Profile<Q>;
    const Search<Q> &search;
    const Kernel<Q> &k;
    const Tree &t;
    const Anchors &anchors;
    const Order &order;
    int depth,quota,budget;
    struct Candidate{
        double gain;
        int x,y;
        vector<int> path;
        P left,right;
    };
    struct Frame{P forward,back;};
    vector<Frame> stack;
    vector<Candidate> best;
    vector<int> path;
    P query,tab,tmp,left,right,mid1,mid2,trans,aux;
    const P *observed;
    double base;
    Regraft(const Search<Q> &s,int depth,int quota,const Anchors &a,const Order &o):search(s),k(s.ker),t(s.t),anchors(a),order(o),
        depth(depth),quota(quota),stack(depth+1){}

    double conditional(const P &a,const P &b,const P &q)const{
        double result=0;
        for(int z=0;z<k.blocks;z++){
            float top[B]={},bot[B]={};
            for(int i=0;i<Q;i++){
                float p=k.model.pi[i];
                for(int j=0;j<B;j++){
                    float v=p*a[z].x[i][j]*b[z].x[i][j];
                    top[j]+=v*q[z].x[i][j];bot[j]+=v;
                }
            }
            float r=0;
            for(int j=0;j<B;j++)r+=logf(max(top[j],1e-35f)/max(bot[j],1e-35f));
            result+=r;
        }
        return result;
    }
    double optimizeLeg(const P &a,const P &b,const P &raw,double t,P &msg){
        k.product(a,b,tmp);
        k.table(tmp,raw,tab);
        t=k.optimize(tab,max(.0003,t),6);
        k.pass(raw,t,msg);
        return t;
    }
    void visit(int p,int u,int h,const P &from,double tolerance){
        if(u<t.n||h>depth||budget<=0)return;
        --budget;
        int slot=t[u].slot(p);
        int nbr[2]={t[u].adj[(slot+1)%3],t[u].adj[(slot+2)%3]};
        auto &f=stack[h];
        k.product(search.message(u,nbr[0]),search.message(u,nbr[1]),tmp,true);
        double node=conditional(tmp,from,*observed)-base;
        if(node < -tolerance)return;
        path.push_back(u);
        for(int j=0;j<2;j++){
            int v=nbr[j];
            double tedge=t.length(u,v);
            k.product(from,search.message(u,nbr[1-j]),f.back,true);
            if(h>1){
                double improvement=node;
                search.raw(v,u,right);
                if(tedge>.001){
                    k.pass(f.back,tedge*.5,mid1);k.pass(right,tedge*.5,mid2);
                    improvement=conditional(mid1,mid2,*observed)-base;
                }
                if(improvement> -min(6.,tolerance) && (best.size()<3||improvement>best.back().gain)){
                    if(best.size()>=3)best.pop_back();
                    best.push_back({improvement,u,v,path,f.back,right});
                    sort(best.begin(),best.end(),[](const auto &a,const auto &b){return a.gain>b.gain;});
                }
            }
            if(h<depth&&v>=t.n&&budget>0){
                k.pass(f.back,tedge,f.forward);
                visit(u,v,h+1,f.forward,tolerance*.93);
            }
        }
        path.pop_back();
    }
    // A misleading terminal edge can lie behind several well-supported
    // splits. Screen nonlocal placements using cached node posteriors,
    // then remove the query's contribution along the entire chosen path.
    void distant(int u,int a,int b,int c,double span){
        if(a>=t.n||anchors.empty()||(t.length(u,a)<.24&&k.d.bias[a].empty()))return;
        double bestScore=-9;
        if(t.length(u,a)>1.2){
            search.raw(a,u,query);
            k.pass(query,1.2,aux);
            observed=&aux;
        }
        vector<int> target;
        vector<int> pathUp,tail;
        for(int v=u;v!=-1;v=order.parent[v])pathUp.push_back(v);
        for(int y:anchors[a]){
            int x=t[y].adj[0];
            if(x==u||x==b||x==c)continue;
            tail.clear();
            for(int v=x;v!=-1;v=order.parent[v])tail.push_back(v);
            int i=int(pathUp.size())-1,j=int(tail.size())-1;
            while(i>0&&j>0&&pathUp[i-1]==tail[j-1]){i--;j--;}
            if(i+j<4)continue;
            search.raw(x,y,left);
            double score=conditional(left,search.message(x,y),*observed)-base;
            if(t.length(x,y)>.15){
                search.raw(y,x,right);
                k.pass(left,t.length(x,y)*.5,mid1);
                k.pass(right,t.length(x,y)*.5,mid2);
                score=max(score,conditional(mid1,mid2,*observed)-base);
            }
            if(score>bestScore){
                bestScore=score;
                target.assign(pathUp.begin()+1,pathUp.begin()+1+i);
                for(int l=j-1;l>=0;l--)target.push_back(tail[l]);
            }
        }
        if(target.empty())return;
        search.raw(target[0]==b?c:b,u,left);
        k.pass(left,span,trans);
        path.clear();
        int prev=u;
        for(size_t h=0;h+1<target.size();h++){
            int x=target[h],next=target[h+1];
            int third=t[x].adj[3-t[x].slot(prev)-t[x].slot(next)];
            k.product(trans,search.message(x,third),tmp,true);
            k.pass(tmp,t.length(x,next),trans);
            path.push_back(x);
            prev=x;
        }
        budget=1;
        visit(prev,target.back(),depth,trans,1e12);
        path.clear();
    }
    Shift examine(int u,int i){
        int a=t[u].adj[i],b=t[u].adj[(i+1)%3],c=t[u].adj[(i+2)%3];
        Shift ans{};
        if((b<t.n&&c<t.n)||(a>=t.n&&t.length(u,a)>4.))return ans;
        observed=&search.message(u,a);
        const P& fromB=search.message(u,b),&fromC=search.message(u,c);
        base=conditional(fromB,fromC,*observed);
        // Join the two other arms and propagate the changed message outward.
        search.raw(b,u,left);search.raw(c,u,right);
        k.table(left,right,tab);
        double span=t.length(u,b)+t.length(u,c);
        double opt=k.optimize(tab,span);
        base-=k.logL(tab,opt)-k.logL(tab,span);
        path.clear();best.clear();
        for(int j=0;j<2;j++){
            int target=j?c:b;
            if(target<t.n)continue;
            search.raw(j?b:c,u,left);
            k.pass(left,opt,trans);
            budget=quota;
            visit(u,target,1,trans,quota>25?14.:8.);
        }
        distant(u,a,b,c,opt);
        if(best.empty())return ans;
        search.raw(a,u,query);
        for(auto &cand:best){
            double len=t.length(cand.x,cand.y);
            double tx=len*.5,ty=tx,ta=t.length(u,a);
            k.table(cand.left,cand.right,tab);
            double pairLL=k.logL(tab,len);
            k.pass(cand.left,tx,mid1);k.pass(cand.right,ty,mid2);
            double diff=0;
            for(int it=0;it<3;it++){
                ta=optimizeLeg(mid1,mid2,query,ta,aux);
                tx=optimizeLeg(aux,mid2,cand.left,tx,mid1);
                ty=optimizeLeg(aux,mid1,cand.right,ty,mid2);
                diff=k.logL(tab,ty)-pairLL-base;
                if(diff<-.5&&it>=1)break;
            }
            if(diff>max(.03,ans.gain))ans={u,a,b,c,cand.x,cand.y,opt,ta,tx,ty,diff,cand.path};
        }
        return ans;
    }
};
template<int Q> int regraft(Search<Q> &s,int depth,int quota,const Anchors &a){
    Order order(s.t);
    auto &t=s.t;
    vector<Shift> moves((t.size()-t.n)*3);
    #pragma omp parallel num_threads(s.workers)
    {
        Regraft<Q> r(s,depth,quota,a,order);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<(int)moves.size();i++)moves[i]=r.examine(t.n+i/3,i%3);
    }
    sort(moves.begin(),moves.end(),[](const Shift &a,const Shift &b){return a.gain>b.gain;});
    vector<bool> used(t.size());
    int count=0;
    for(auto &m:moves){
        if(m.gain<=0)break;
        vector<int> area=m.path;
        int a=m.a,b=m.b,c=m.c,x=m.x,y=m.y,u=m.u;
        for(int v:{a,b,c,x,y,u})area.push_back(v);
        bool ok=true;
        for(int v:area)if(used[v])ok=false;
        if(!ok)continue;
        for(int v:area)used[v]=true;
        auto cut=[&](int v,int w){t[v].adj[t[v].slot(w)]=-1;};
        cut(b,u);cut(c,u);cut(x,y);cut(y,x);cut(u,b);cut(u,c);
        t.link(b,c,m.span);t.link(u,x,m.tx);t.link(u,y,m.ty);
        t.setlen(u,a,m.ta);
        count++;
    }
    cerr<<"SPR "<<count<<"   "<<elapsed()<<"s\n";
    return count;
}
