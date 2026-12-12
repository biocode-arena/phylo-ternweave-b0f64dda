#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <omp.h>
using namespace std;
using Byte=unsigned char;
using Vec=vector<double>;
using Anchors=vector<vector<int>>;
constexpr Byte gap=255;
double startTime=omp_get_wtime();
double elapsed(){return omp_get_wtime()-startTime;}
// No time-limit argument is supplied. Stop optional search stages with
// headroom below even the shortest allocation on the panel.
bool timeLeft(){return elapsed()<3200.;}
struct Locus{
    string name;
    int start,end;
};
string strip(string x){
    int b=x.find_first_not_of(" \t\n\r");
    return b<0?"":x.substr(b,x.find_last_not_of(" \t\n\r")-b+1);
}
struct Data{
    int n,sites,q;
    vector<string> name;
    vector<vector<Byte>> seq;
    vector<Locus> loci;
    Vec freq;
    vector<Vec> bias;
    int biased=0;
    // Estimate deviations relative to the columns observed at each tip.
    // Suppress sampling noise and downweight rare residue counts.
    void estimateBias(){
        vector<vector<double>> shift(n,Vec(q));
        vector<int> length(n);
        Vec total(q),counts(q);
        for(int j=0;j<sites;j++){
            int known=0;
            fill(counts.begin(),counts.end(),0);
            for(const auto &s:seq)if(s[j]!=gap){counts[s[j]]++;known++;}
            if(!known)continue;
            for(int i=0;i<q;i++){
                counts[i]/=known;total[i]+=counts[i];
            }
            if(known<n)for(int u=0;u<n;u++)if(seq[u][j]==gap)
                for(int i=0;i<q;i++)shift[u][i]+=counts[i];
        }
        for(int u=0;u<n;u++){
            for(int i=0;i<q;i++)shift[u][i]-=total[i];
            for(Byte c:seq[u])if(c!=gap){
                length[u]++;
                shift[u][c]++;
            }
        }
        bias.assign(n,Vec());
        for(int u=0;u<n;u++){
            if(length[u]<40)continue;
            double chi=0;
            for(int i=0;i<q;i++)chi+=shift[u][i]*shift[u][i]/(length[u]*freq[i]+1);
            if(chi<2.*q+6)continue;
            double shrink=.9*(1.-(q+4.)/chi);
            double norm=0;
            for(int i=0;i<q;i++){
                double x=shift[u][i]/length[u]*shrink;
                shift[u][i]=clamp(x,-.85*freq[i],.85);
                norm+=freq[i]+shift[u][i];
            }
            bias[u].resize(q);
            for(int i=0;i<q;i++)bias[u][i]=(freq[i]+shift[u][i])/norm;
            biased++;
        }
    }

    Data(const Data &a,const Locus &l):n(a.n),sites(l.end-l.start),q(a.q),seq(n),freq(a.freq),bias(a.bias),biased(a.biased){
        loci.push_back({l.name,0,sites});
        for(int i=0;i<n;i++)seq[i].assign(a.seq[i].begin()+l.start,a.seq[i].begin()+l.end);
    }
    Data(string path){
        ifstream in(path);
        string s;
        size_t total=0,nuc=0,nonNuc=0;
        while(getline(in,s)){
            if(s.empty())continue;
            if(s[0]=='>'){name.push_back(strip(s.substr(1)));seq.emplace_back();}
            else if(!seq.empty())for(unsigned char c:s)if(!isspace(c)){
                c=toupper(c);
                seq.back().push_back(c);
                if(isalpha(c)&&c!='X'&&c!='N'){
                    total++; nuc+=strchr("ACGTU",c)!=nullptr;
                    nonNuc+=strchr("EFILPQZJO",c)!=nullptr;
                }
            }
        }
        n=seq.size();
        if(!n||seq[0].empty())throw runtime_error("empty alignment");
        sites=seq[0].size();
        bool dna=nuc>=0.85*total||(nonNuc==0&&nuc>=0.5*total);
        string alphabet=dna?"ACGT":"ARNDCQEGHILKMFPSTWYV";
        q=alphabet.size();
        freq.assign(q,0.5);
        int code[256];fill_n(code,256,gap);
        for(int i=0;i<q;i++)code[(int)alphabet[i]]=i;
        if(dna)code['U']=3;
        for(auto &v:seq){
            if(v.size()!=size_t(sites))throw runtime_error("unequal lengths");
            for(auto &c:v){c=code[c];if(c!=gap)freq[c]++;}
        }
        double norm=accumulate(freq.begin(),freq.end(),0.);
        for(double &f:freq)f/=norm;
        ifstream parts(path.substr(0,path.find_last_of('/')+1)+"loci.tsv");
        int pos=0;
        if(getline(parts,s))while(getline(parts,s)){
            if(strip(s).empty())continue;
            istringstream row(s);
            string label,b,e;
            if(!getline(row,label,'\t')||!getline(row,b,'\t')||!getline(row,e,'\t'))throw runtime_error("bad loci.tsv");
            int lo=stoi(b)-1,hi=stoi(e);
            if(lo<pos||hi<=lo||hi>sites)throw runtime_error("bad locus boundaries");
            if(lo>pos)loci.push_back({"",pos,lo});
            loci.push_back({label,lo,hi});
            pos=hi;
        }
        if(pos<sites)loci.push_back({"",pos,sites});
        estimateBias();
        cerr<<"TernWeave  "<<n<<" taxa  "<<sites<<" sites  "<<alphabet<<"  "<<loci.size()<<" partition(s), "<<biased<<" composition outliers\n";
    }
};
string quoteName(const string &s){
    if(s.find_first_of(" \n\r\t(),:;[]'") == string::npos)return s;
    string t="'";
    for(char c:s){if(c=='\'')t+=c;t+=c;}
    return t+"'";
}
struct Node{
    int adj[3]={-1,-1,-1};
    double len[3]={0,0,0};
    int slot(int u) const{
        if(adj[0]==u)return 0;
        if(adj[1]==u)return 1;
        assert(adj[2]==u);
        return 2;
    }
    void add(int u,double t){
        int i=adj[0]<0?0:adj[1]<0?1:2;
        adj[i]=u;len[i]=t;
    }
};
struct Tree:vector<Node>{
    int n;
    Tree(int m):vector<Node>(max(m,m*2-2)),n(m){}
    void link(int a,int b,double t){
        t=clamp(t,1e-6,5.);
        at(a).add(b,t);at(b).add(a,t);
    }
    double length(int a,int b)const{return at(a).len[at(a).slot(b)];}
    void setlen(int a,int b,double t){
        at(a).len[at(a).slot(b)]=at(b).len[at(b).slot(a)]=t;
    }
    void swapSides(int u,int a,int v,int b){
        int i=at(u).slot(a),j=at(v).slot(b);
        std::swap(at(u).adj[i],at(v).adj[j]);std::swap(at(u).len[i],at(v).len[j]);
        at(a).adj[at(a).slot(u)]=v;at(b).adj[at(b).slot(v)]=u;
    }
    int center()const{
        int best=n,score=n;
        auto dfs=[&](auto &&self,int u,int p)->int{
            if(u<n)return 1;
            int sum=0,m=0;
            for(int v:at(u).adj)if(v!=p){
                int k=self(self,v,u);m=max(m,k);sum+=k;
            }
            m=max(m,n-sum);
            if(m<score){score=m;best=u;}
            return sum;
        };
        if(n>=3)dfs(dfs,n,-1);
        return best;
    }
    void write(string path,const Data& d)const{
        ofstream out(path);
        if(!out)throw runtime_error("cannot open output");
        auto dfs=[&](auto&&self,int u,int p)->void{
            if(u<n){out<<quoteName(d.name[u]);return;}
            bool first=true;
            out<<'(';
            for(int v:at(u).adj)if(v!=p){
                if(!first)out<<',';
                first=false;
                self(self,v,u);
            }
            out<<')';
        };
        if(n==1)out<<quoteName(d.name[0]);
        else if(n==2)out<<"("<<quoteName(d.name[0])<<","<<quoteName(d.name[1])<<")";
        else dfs(dfs,center(),-1);
        out<<";\n";
    }
};
