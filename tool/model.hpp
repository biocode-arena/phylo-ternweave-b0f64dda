#pragma once
#include "base.hpp"

// Rounded exchangeabilities from Le & Gascuel (2008), triangular order
// ARNDCQEGHILKMFPSTWYV. Used only as a prior for sparse protein counts.
constexpr double lgPrior[]={
 .425,
 .277,.752,
 .395,.124,5.076,
 2.489,.535,.529,.063,
 .970,2.808,1.696,.523,.085,
 1.039,.364,.542,5.244,.0035,4.129,
 2.066,.390,1.438,.845,.569,.268,.349,
 .359,2.427,4.509,.927,.641,4.814,.424,.311,
 .150,.127,.192,.011,.321,.073,.044,.009,.109,
 .395,.302,.068,.015,.594,.582,.070,.044,.366,4.145,
 .537,6.326,2.145,.283,.013,3.234,1.807,.297,.697,.159,.138,
 1.124,.484,.371,.026,.894,1.673,.174,.140,.442,4.274,6.312,.657,
 .254,.053,.090,.017,1.105,.036,.019,.090,.682,1.113,2.593,.024,1.799,
 1.178,.333,.162,.394,.075,.624,.419,.197,.509,.078,.249,.390,.100,.094,
 4.727,.858,4.008,1.240,2.784,1.224,.612,1.740,.990,.064,.182,.749,.347,.362,1.338,
 2.140,.579,2.001,.426,1.143,1.080,.605,.130,.584,1.034,.303,1.137,2.020,.165,.571,6.472,
 .181,.594,.045,.030,.670,.236,.078,.268,.597,.112,.620,.050,.696,2.457,.095,.249,.141,
 .219,.314,.612,.135,1.166,.257,.120,.055,5.307,.233,.300,.132,.481,7.804,.090,.401,.246,3.152,
 2.548,.171,.084,.038,1.959,.210,.245,.077,.119,10.649,1.703,.185,1.899,.655,.297,.098,2.188,.190,.249
};
static_assert(sizeof(lgPrior)/sizeof(double)==190);

// Reversible rate matrix and its symmetric spectral decomposition.
template<int Q> struct Model {
    using Mat=array<double,Q*Q>;
    using Row=array<double,Q>;
    Mat exchange{}, U{};
    Row pi{},ev{},root{};
    float project[Q*Q];
    void decompose(){
        Mat a{};
        double rate=0;
        for(int i=0;i<Q;i++){
            root[i]=sqrt(pi[i]);
            for(int j=0;j<Q;j++)if(i!=j){
                a[i*Q+j]=exchange[i*Q+j]*sqrt(pi[i]*pi[j]);
                a[i*Q+i]-=exchange[i*Q+j]*pi[j];
            }
            rate-=pi[i]*a[i*Q+i];
        }
        for(auto& x:a)x/=rate;
        U.fill(0);
        for(int i=0;i<Q;i++)U[i*Q+i]=1;
        for(int iter=0;iter<40;iter++){
            bool changed=false;
            for(int i=0;i<Q;i++)for(int j=i+1;j<Q;j++){
                double b=a[i*Q+j];
                if(abs(b)<1e-14)continue;
                changed=true;
                double h=(a[j*Q+j]-a[i*Q+i])/(2*b);
                double t=copysign(1/(abs(h)+sqrt(1+h*h)),h);
                double c=1/sqrt(1+t*t),s=t*c;
                a[i*Q+i]-=t*b;a[j*Q+j]+=t*b;
                a[i*Q+j]=a[j*Q+i]=0;
                for(int k=0;k<Q;k++){
                    if(k!=i&&k!=j){
                        double x=a[k*Q+i],y=a[k*Q+j];
                        a[i*Q+k]=a[k*Q+i]=c*x-s*y;
                        a[j*Q+k]=a[k*Q+j]=s*x+c*y;
                    }
                    double x=U[k*Q+i],y=U[k*Q+j];
                    U[k*Q+i]=c*x-s*y;U[k*Q+j]=s*x+c*y;
                }
            }
            if(!changed)break;
        }
        int top=0;
        for(int i=0;i<Q;i++){
            ev[i]=a[i*Q+i];if(ev[i]>ev[top])top=i;
        }
        swap(ev[top],ev[0]);ev[0]=0;
        for(int i=0;i<Q;i++){
            swap(U[i*Q+top],U[i*Q]);
            for(int j=0;j<Q;j++)project[j*Q+i]=U[i*Q+j]*root[i];
        }
    }
    // P(t) acting on a column of conditional probabilities
    template<class F> void transition(F *p,double t,double shape=0)const{
        Row ex;
        for(int k=0;k<Q;k++)ex[k]=shape>0?pow(1-t*ev[k]/shape,-shape):exp(t*ev[k]);
        for(int i=0;i<Q;i++){
            double a[Q]={};
            for(int k=0;k<Q;k++){
                double w=U[i*Q+k]*ex[k];
                for(int j=0;j<Q;j++)a[j]+=w*U[j*Q+k];
            }
            for(int j=0;j<Q;j++)p[i*Q+j]=max(0.,a[j]*root[j]/root[i]);
        }
    }
    Model(const Data &d,const Tree &tree){
        for(int i=0;i<Q;i++)pi[i]=d.freq[i];
        Mat prior,uniform;
        uniform.fill(1);prior.fill(1);
        if constexpr(Q==20){
            int k=0;
            for(int i=1;i<Q;i++)for(int j=0;j<i;j++)
                prior[i*Q+j]=prior[j*Q+i]=lgPrior[k++];
        }
        // Sample edge-disjoint leaf paths. Pool mismatch counts within
        // distance bands; account for repeated substitutions in each band.
        const int bins=20;
        Mat counts[bins]={};
        double obs[bins]={},dif[bins]={};
        auto addpair=[&](int a,int b){
            Mat c{};
            int m=0,x=0;
            for(int l=0;l<d.sites;l++){
                int u=d.seq[a][l],v=d.seq[b][l];
                if(u==gap||v==gap)continue;
                m++;
                if(u!=v){x++;c[u*Q+v]++;c[v*Q+u]++;}
            }
            if(!m)return;
            int k=min(bins-1,x*bins/m);
            double w=1/(1+pow((double)x/m/(Q==4?.45:.6),4));
            obs[k]+=m*w;dif[k]+=x*w;
            for(int h=0;h<Q*Q;h++)counts[k][h]+=w*c[h];
        };
        auto match=[&](auto &&self,int u,int p)->int{
            if(u<d.n)return u;
            int f=-1;
            for(int v:tree[u].adj)if(v!=p){
                int a=self(self,v,u);
                if(a>=0){if(f>=0){addpair(f,a);f=-1;}else f=a;}
            }
            return f;
        };
        match(match,tree.center(),-1);
        auto expected=[&](Mat &expCount,Mat &observed){
            double score=0;
            expCount.fill(0);observed.fill(0);
            decompose();
            for(int k=0;k<bins;k++)if(dif[k]){
                double l=0,r=8;
                Mat P;
                for(int it=0;it<21;it++){
                    transition(P.data(),(l+r)*.5,1.);
                    double same=0;
                    for(int i=0;i<Q;i++)same+=P[i*Q+i]*pi[i];
                    if((1-same)*obs[k]<dif[k])l=(l+r)*.5;
                    else r=(l+r)*.5;
                }
                for(int i=0;i<Q;i++)for(int j=0;j<Q;j++)if(i!=j){
                    int h=i*Q+j;
                    double e=2*pi[i]*P[h]*obs[k];
                    expCount[h]+=e;observed[h]+=counts[k][h];
                    score+=.5*counts[k][h]*log(e+1e-10);
                }
            }
            return score;
        };
        Mat e,o;
        if constexpr(Q==20){
            exchange=prior;
            double s=expected(e,o);
            exchange=uniform;
            double delta=s-expected(e,o);
            double mass=accumulate(dif,dif+bins,0.);
            double w=clamp(.35+delta/(1+.28*mass),.0,1.);
            if(mass<50)w=.85;
            for(double &x:prior)x=w*x+(1-w);
        }
        exchange=prior;
        for(int iter=0;iter<7;iter++){
            expected(e,o);
            Mat next{};
            double z=0;
            for(int i=0;i<Q;i++)for(int j=0;j<Q;j++)if(i!=j){
                int h=i*Q+j;
                double reg=(Q==4?16:1500)*2*pi[i]*pi[j];
                double a=(o[h]+reg*prior[h]+.12)/(e[h]+reg*exchange[h]+.12);
                next[h]=clamp(exchange[h]*pow(a,.92),.002,40.);
                z+=next[h]*pi[i]*pi[j];
            }
            for(int h=0;h<Q*Q;h++)exchange[h]=next[h]/z;
        }
        decompose();
    }
};
