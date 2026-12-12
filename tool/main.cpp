#include "join.hpp"
#include "infer.hpp"
int main(int argc,char**argv){
    try{
        if(argc!=4)throw runtime_error("usage: run.sh <msa.fasta> <out.nwk> <threads>");
        omp_set_num_threads(max(1,atoi(argv[3])));
        Data d(argv[1]);
        Matrix dist=distances(d);
        Anchors near=anchorTips(dist);
        Tree t=join(move(dist));
        cerr<<"joined "<<elapsed()<<"s\n";
        if(d.n>3){if(d.q==4)infer<4>(d,t,near);else infer<20>(d,t,near);}
        t.write(argv[2],d);
        return 0;
    }catch(const exception &e){cerr<<e.what()<<endl;return 1;}
}
