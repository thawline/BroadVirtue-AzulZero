// Cross-check a public Ceramic position against a separate upstream state.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "azul/search.hpp"
namespace py = pybind11;
using namespace azul;
static int local_id(int a) {return ((a/30+1)%6)*30 + (a/6%5)*6 + (a%6+1)%6;}
static Action external_id(int a){return encode((a/30+5)%6, a/6%5, (a%6+5)%6);}
static void ensure(bool ok, const char* what){if(!ok)throw std::runtime_error(what);}
using Floats=py::array_t<float,py::array::c_style>;
using Flags=py::array_t<bool,py::array::c_style>;
struct Match {
    std::vector<State> states;
    std::vector<SearchTree> trees;
    std::vector<int> active, requests;
    explicit Match(int n): states(n),trees(n){
        for(auto& s:states){s.bag.fill(20);s.bag_size=100;}
    }
    void check(int id, int actor, int round, Floats features, Flags mask){
        ensure(features.size()==280 && mask.size()==300,"bad shape");
        auto& s=states.at(id);
        auto x=features.data();
        if(s.phase==Phase::chance){
            // The real deal comes only from the referee. Verify conservation separately.
            ++s.round; s.token_available=1; s.phase=Phase::draft;
            for(int i=0;i<5;++i) for(int c=0;c<5;++c){
                s.sources[i][c]=std::lround(x[5*(i+1)+c]*4);
                s.tiles_remaining+=s.sources[i][c];
            }
            ensure(s.tiles_remaining>0,"empty deal");
            s.bag_size=0;
            for(int c=0;c<5;++c){
                int total=s.bag[c]+s.discard[c];
                for(int i=0;i<5;++i)total-=s.sources[i][c];
                s.bag[c]=std::lround(x[50+c]*20);
                s.discard[c]=std::lround(x[55+c]*20);
                ensure(total==s.bag[c]+s.discard[c],"bad refill");
                s.bag_size+=s.bag[c];
            }
        }
        ensure(s.current==actor,"acting player");
        ensure(s.round==round && validate(s),"invalid state or round");
        ensure(s.token_available==x[60],"token");
        for(int c=0;c<5;++c){
            for(int i=0;i<6;++i)
                ensure(s.sources[(i+5)%6][c]==std::lround(x[5*i+c]*4),"source mismatch");
            ensure(s.bag[c]==std::lround(x[50+c]*20),"bag");
            int discard=s.discard[c]+s.players[0].floor_tiles[c]+s.players[1].floor_tiles[c];
            ensure(discard==std::lround(x[55+c]*20),"discard");
        }
        for(int k=0;k<2;++k){
            auto& p=s.players[actor^k]; auto y=x+64+54*k;
            ensure(p.score==std::lround(y[50]*100),"score");
            ensure(p.floor_count==std::lround(y[51]*7),"floor");
            ensure((!s.token_available && s.next_start==(actor^k))==bool(y[52]),"marker holder");
            for(int j=0;j<25;++j){
                ensure(((p.wall>>j)&1)==y[j],"wall");
                int count=p.pattern_color[j/5]==j%5?p.pattern_count[j/5]:0;
                ensure(count==std::lround(y[25+j]*5),"pattern");
            }
        }
        for(int a=0;a<300;++a)
            ensure(mask.data()[a]==(a<180 && legal(s,external_id(a))),"legal actions");
    }
    bool step(int id,int a){
        auto& s=states.at(id);
        ensure(a>=0 && a<180 && apply(s,external_id(a)),"bad move");
        return s.phase==Phase::terminal;
    }
    py::list result(int id){
        auto& s=states.at(id);
        ensure(s.phase==Phase::terminal && validate(s),"bad ending");
        py::list out;
        for(auto& p:s.players) out.append(py::make_tuple(p.score,complete_rows(p.wall)));
        return out;
    }
    void observe_batch(const std::vector<int>& ids, Floats x){
        ensure(x.size()>=ids.size()*172,"short input");
        auto p=x.mutable_data();
        for(auto id:ids){auto& s=states.at(id);observe(s,s.current,p);p+=172;}
    }
    void start(const std::vector<int>& ids,const std::vector<uint64_t>& seeds,int sims){
        ensure(ids.size()==seeds.size() && sims>=16 && sims<=4096,"budget");
        active=ids;
        for(size_t k=0;k<ids.size();++k){
            auto& tree=trees.at(ids[k]);
            // Generation 2300 checkpoint parameters, except for the play settings
            // (matched visits, zero root noise).
            tree.config={sims,16,96,4,256,0.f,0.1f,50.f};
            tree.tuning={1,0.25f,2.f,0.5f,1.f,0.25f,true};
            tree.begin(states.at(ids[k]),seeds[k],1,true);
        }
    }
    int request(Floats x){
        ensure(x.size()>=active.size()*172,"short request");
        requests.clear();
        for(int i:active)
            if(trees[i].request(x.mutable_data()+172*requests.size())) requests.push_back(i);
        return int(requests.size());
    }
    void submit(Floats y){
        ensure(y.size()==181*requests.size(),"short answer");
        auto p=y.data();
        for(int i:requests){trees[i].submit(p,p[180]);p+=181;}
    }
    void more(int n){for(int i:active)trees[i].continue_epoch(n);}
    py::tuple finish(bool partial){
        std::vector<int> moves, counts;
        for(int i:active){
            auto& t=trees[i]; float pi[180],v;Action a;
            t.result(pi,a,v,partial);
            ensure(legal(states[i],a),"bad gumbel result");
            moves.push_back(local_id(a));counts.push_back(t.stats.simulations);
        }
        return py::make_tuple(moves,counts);
    }
};

// Match supplies the public-state checks and action translation used by cross2300.
#include "evaluation_cache.hpp"
struct Tables : Match {
    EvaluationCache cache{32768};
    uint64_t version=0;
    explicit Tables(int n):Match(n){cache.symmetric=true;}
    void begin_batch(const std::vector<int>& ids,const std::vector<uint64_t>& seeds,
                     int budget,float noise,uint64_t tag) {
        ensure(ids.size()==seeds.size() && budget>=16 && budget<=4096 && tag>0,"invalid search");
        version=tag;active=ids;
        for(size_t j=0;j<ids.size();++j){
            auto i=ids[j];auto& t=trees.at(i);
            t.config={budget,16,96,4,256,noise,0.1f,50.f};
            t.tuning={1,.25f,2.f,.5f,1.f,.25f,true};
            t.begin(states.at(i),seeds[j],tag,true);
        }
    }
    int fetch(Floats x){
        ensure(x.size()>=active.size()*172,"short buffer");
        requests.clear();
        for(int i:active){
            auto& t=trees[i];
            while(t.request(x.mutable_data()+requests.size()*172)){
                float logits[180],v;
                if(!cache.get(t.nodes.at(t.pending).state,version,logits,v)){
                    requests.push_back(i);break;
                }
                t.submit(logits,v);
            }
        }
        return int(requests.size());
    }
    void answer(Floats y){
        ensure(y.size()==181*requests.size(),"reply size");
        auto p=y.data();
        for(int i:requests){
            auto& t=trees[i];
            cache.put(t.nodes.at(t.pending).state,version,p,p[180]);
            t.submit(p,p[180]);p+=181;
        }
    }
    py::tuple export_search(){
        int n=int(active.size());
        py::array_t<float> rows({n,180}),values(n);
        std::vector<int> moves;
        uint64_t simulations=0,chance=0,after=0,reuse=0;
        for(int j=0;j<n;++j){
            int i=active[j];auto& t=trees.at(i);
            Action a;float v;
            t.result(rows.mutable_data(j,0),a,v);
            ensure(legal(states[i],a) && t.stats.simulations==t.config.simulations,"invalid search result");
            moves.push_back(a);*values.mutable_data(j)=v;
            simulations+=t.stats.simulations;chance+=t.stats.chance_draws;
            after+=t.stats.afterstate_evaluations;reuse+=t.stats.reused_nodes;
        }
        return py::make_tuple(moves,rows,values,simulations,chance,after,reuse);
    }
    int phase(int i){return int(states.at(i).phase);}
};
PYBIND11_MODULE(duel4,m){
    py::class_<Tables>(m,"Tables")
        .def(py::init<int>())
        .def("check",[](Tables& t,int i,int k,int r,Floats x,Flags m){t.check(i,k,r,x,m);})
        .def("step",[](Tables& t,int i,int a){return t.step(i,a);})
        .def("result",[](Tables& t,int i){return t.result(i);})
        .def("observe",[](Tables& t,const std::vector<int>& ids,Floats x){t.observe_batch(ids,x);})
        .def("phase",&Tables::phase)
        .def("start",&Tables::begin_batch).def("request",&Tables::fetch)
        .def("submit",&Tables::answer).def("finish",&Tables::export_search)
        .def("hits",[](Tables& t){return t.cache.hits;});
}
