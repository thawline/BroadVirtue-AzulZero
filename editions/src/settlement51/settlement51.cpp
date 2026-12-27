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

py::tuple expand(const Array& x) {
    if(x.ndim()!=2 || x.shape(1)!=172 || x.shape(0)>1024)
        throw std::invalid_argument("expected at most 1024 boards of width 172");
    std::vector<State> states;
    int n=0;
    for(int i=0;i<x.shape(0);++i){
        states.push_back(restore_public(x.data(i,0)));
        n+=legal_actions(states.back()).size;
    }
    py::array_t<int> owner(n),actions(n),sign(n);
    py::array_t<float> out({n,172}),result(n);
    int k=0;
    for(int i=0;i<int(states.size());++i){
        for(auto a:legal_actions(states[i])){
            auto child=states[i];
            apply_unchecked(child,a);
            if(!validate(child))throw std::logic_error("illegal public successor");
            owner.mutable_data()[k]=i;
            actions.mutable_data()[k]=a;
            bool done=child.phase==Phase::terminal;
            sign.mutable_data()[k]=done?0:child.current?-1:1;
            result.mutable_data()[k]=done?terminal_reward(child,0):0;
            observe(child,child.current,out.mutable_data(k,0));
            ++k;
        }
    }
    return py::make_tuple(owner,actions,out,sign,result);
}
PYBIND11_MODULE(settlement51,m){m.def("expand",&expand);}
