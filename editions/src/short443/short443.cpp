// Offline labels only. Rebuild a draft from the public observation and stop at settlement.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "engine.hpp"
#include <cmath>
#include <vector>
namespace py=pybind11;
using namespace azul;
using Array=py::array_t<float,py::array::c_style|py::array::forcecast>;

int count_at(float v,int scale,int limit) {
    if (!std::isfinite(v) || v<0 || v*scale>float(limit)+.001f)
        throw std::invalid_argument("invalid public count");
    return int(std::round(v*scale));
}

State restore_public(const float* x) {
    State s;
    s.phase=Phase::draft;
    s.round=count_at(x[170],10,10000);
    s.token_available=count_at(x[164],1,1);
    s.next_start=1-count_at(x[165],1,1);
    s.bag_size=count_at(x[171],100,100);
    unsigned n=0;
    for(int j=0;j<5;++j){
        s.bag[j]=count_at(x[154+j],20,20);
        s.discard[j]=count_at(x[159+j],20,20);
        for(int k=0;k<6;++k){
            s.sources[k][j]=count_at(x[k*5+j],20,20);
            n+=s.sources[k][j];
        }
    }
    if(n==0 || n>20)throw std::invalid_argument("expected a live draft");
    s.tiles_remaining=n;
    for(int seat=0;seat<2;++seat){
        auto& p=s.players[seat];
        const auto* z=x+30+seat*62;
        for(int j=0;j<25;++j)if(z[j]>.5f)p.wall|=1u<<j;
        for(int r=0;r<5;++r){
            for(int c=0;c<5;++c)if(z[25+r*5+c]>.5f)p.pattern_color[r]=c;
            p.pattern_count[r]=count_at(z[50+r],r+1,r+1);
            p.floor_tiles[r]=count_at(z[55+r],7,7);
        }
        p.floor_count=count_at(z[60],7,7);
        p.score=count_at(z[61],200,65535);
    }
    if(!validate(s))throw std::invalid_argument("inconsistent public board");
    float check[observation_size];
    observe(s,0,check);
    for(int j=0;j<observation_size;++j)
        if(!std::isfinite(x[j])||std::abs(x[j]-check[j])>1e-6f)
            throw std::invalid_argument("observation mismatch");
    return s;
}

// Public board features for low-latency move ranking. A projection scores only tiles
// already committed, ignores all future deals and never replaces the authoritative rules.
#include <algorithm>
#include <cmath>
namespace short443 {
constexpr int D=88;
constexpr int pen[]={0,1,2,4,6,8,11,14};
void project(const State& s,Action a,float* out){
    int i=0;
    auto put=[&](float z){out[i++]=z;};
    const int src=source_of(a),c=color_of(a),d=destination_of(a);
    const bool drop=d==5,mark=src==center && s.token_available;
    const auto& own=s.players[0]; const int n=s.sources[src][c];
    int need=drop?0:d+1-own.pattern_count[d],kept=std::min(n,need),rem=need-kept;
    int rate=pen[std::min(7,own.floor_count+n-kept+mark)]-pen[own.floor_count];
    auto wall=own.wall;
    const int r=drop?0:d,y=column_of(r,c);
    State post=s;apply_unchecked(post,a);
    State proj=post;if(proj.phase==Phase::draft)settle_round(proj);
    int t=0,rest=0,centerbest=0,otherbest=0,stacks=0,shopcount=0;
    for(int k=0;k<=5;++k){
        int in=0;
        for(int l=0;l<5;++l){
            const auto v=post.sources[k][l];in+=v;
            if(!v)continue;
            ++stacks;
            if(l==c){rest+=v;t=std::max(t,int(v));}
            if(k==5)centerbest=std::max(centerbest,int(v));
            else otherbest=std::max(otherbest,int(v));
        }
        shopcount+=int(k!=5 && in>0);
    }
    for(int j=0;j<6;++j)put(d==j);
    put(n*.25f);put(need*.2f);put(kept*.25f);put(rem*.2f);put(need==n);put(!rem&&!drop);
    put(src==center);put(mark);put(s.token_available);put(s.next_start==0);
    put((n-kept)*.2f);put(rate/7.f);put(s.tiles_remaining*.05f);put(stacks/10.f);
    put(t*.25f);put(rest*.2f);put(rem>0&&rest>=rem);put(rem>0&&t>=rem);put(centerbest*.25f);
    put(otherbest*.25f);put(shopcount*.2f);put(s.round*.2f);put(s.round>=4);put(s.round>=5);
    put((int(own.score)-s.players[1].score)*.08f);put(proj.phase==Phase::terminal);
    put((int(proj.players[0].score)-proj.players[1].score)*.08f);
    put(post.phase!=Phase::draft);
    for(int p=0;p<2;++p){
        const auto& q=s.players[p];auto w=q.wall;
        auto w2=proj.players[p].wall;
        int count=0,done=0,avail=0,exact=0,maxGain=0,open=0,urgent=0,together=0,minneed=6;
        for(int j=0;j<5;++j){
            done+=q.pattern_count[j]==j+1;
            if(accepts(q,j,c)){
                ++open;int m=j+1-q.pattern_count[j];minneed=std::min(m,minneed);
                if(m<=n){
                    ++avail;exact+=m==n;auto copy=q;
                    int gain=place_and_score(copy,j,c);
                    maxGain=std::max(maxGain,gain+end_bonus(copy.wall)-end_bonus(w));
                    urgent+=std::popcount(w&row_mask(j))==4;
                }
            }
            if(q.pattern_color[j]==c)together+=q.pattern_count[j];
            count+=q.pattern_count[j];
        }
        put(q.floor_count/7.f);put(q.score/50.f);put(count/12.f);put(done*.25f);
        put(open*.2f);put(avail*.2f);put(exact*.25f);put(maxGain/8.f);put(urgent);put(together*.2f);
        put(minneed*.2f);put(std::popcount(w)*.05f);put(std::popcount(w&color_mask(c))*.2f);
        put(std::popcount(w&column_mask(y))*.2f);put(std::popcount(w&row_mask(r))*.2f);
        put(complete_rows(w2));put(end_bonus(w2)*.07f);put((int(proj.players[p].score)-q.score)/10.f);
        put(std::popcount(w2&color_mask(c))*.2f);put(std::popcount(w2&column_mask(y))*.2f);
    }
    Player temp=own;
    int gain=drop?0:place_and_score(temp,d,c);
    put(gain*.125f);put(!rem?gain*.125f:0);put((end_bonus(temp.wall)-end_bonus(wall))/10.f);
    put(std::popcount(wall&row_mask(r))==4);put(std::popcount(wall&column_mask(y))==4);
    put(std::popcount(wall&color_mask(c))==4);
    put(r==0);put(y==0||y==4);put(r>0&&!!(wall&cell(r-1,y)));put(r<4&&!!(wall&cell(r+1,y)));
    put(y>0&&!!(wall&cell(r,y-1)));put(y<4&&!!(wall&cell(r,y+1)));
    put(drop?0:own.pattern_count[d]*.2f);put(drop?0:own.pattern_count[d]>0);
    if(i!=D)throw std::logic_error("feature width");
}
py::array_t<float> encode(const Array& x) {
    if(x.ndim()!=2||x.shape(1)!=172||x.shape(0)>1024)throw std::invalid_argument("observations");
    py::array_t<float> out({int(x.shape(0)),180,D});
    std::fill_n(out.mutable_data(),out.size(),0.f);
    for(int i=0;i<x.shape(0);++i){
        auto s=restore_public(x.data(i,0));
        for(auto a:legal_actions(s))project(s,a,out.mutable_data(i,int(a),0));
    }
    return out;
}
py::array_t<float> features(const Array& x,const py::array_t<int,py::array::c_style|py::array::forcecast>& act){
    if(x.ndim()!=1||x.size()!=172||act.ndim()!=1||act.size()>180)throw std::invalid_argument("short feature input");
    State s=restore_public(x.data(0));
    py::array_t<float> out({int(act.size()),D});
    for(int i=0;i<act.size();++i){
        const int a=act.data()[i];if(a<0||a>=180||!legal(s,Action(a)))throw std::invalid_argument("action");
        project(s,Action(a),out.mutable_data(i,0));
    }
    return out;
}
}
PYBIND11_MODULE(short443,m){m.def("encode",&short443::encode).def("features",&short443::features);}
