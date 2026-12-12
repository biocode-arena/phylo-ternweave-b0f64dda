#pragma once
#include "regraft.hpp"
#include "loci.hpp"

template<int Q> void infer(const Data &d,Tree &t,const Anchors &near){
    Model<Q> model(d,t);
    Library<Q> lib(model);
    if(!timeLeft())return;
    Vec rates=siteRates(d,t,lib);
    if(!timeLeft())return;
    {
        Kernel<Q> k(lib,d,rates);
        cerr<<"model  "<<k.groups.size()<<" rates  "<<elapsed()<<"s\n";
        Search<Q> search(t,k);
        search.refine(12);
        for(int i=0;i<2&&timeLeft();i++){
            int count=regraft(search,8,32,near);
            if(count==0||!timeLeft())break;
            search.refine(6,false);
        }
    }
    voteLoci(t,d,lib,rates);
}
