// Cross-check a public Ceramic position against a separate upstream state.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "search.hpp"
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
struct Reuse47Tables : Match {
    EvaluationCache cache{32768};
    uint64_t version=0;
    std::vector<int> flags;
    void activate(const std::vector<int>& codes){flags=codes;}
    bool refresh=true;
    float gain=0.f;
    void configure(float s) {
        ensure(active.empty() && !version && (s>=0.f && s<=1.f),"configure before search");
        gain=s;
    }
    static Floats effects(Floats w,Floats bag,Floats groups) {
        ensure(w.ndim()==2 && w.shape(1)==140 && bag.ndim()==2 && bag.shape(1)==5 &&
            groups.ndim()==2 && groups.shape(1)==25 && w.shape(0)==groups.shape(0) && w.shape(0)==bag.shape(0),"sample shape");
        int n=int(w.shape(0));
        Floats out(n);
        for(int i=0;i<n;++i) {
            Counts pool{};effect297::Shops s{};
            for(int c=0;c<5;++c) {
                auto u=bag.data(i,0)[c];
                ensure(u>=0 && u<=20 && std::floor(u)==u,"pool count");
                pool[c]=int(u);
            }
            for(int a=0;a<25;++a) {
                auto u=groups.data(i,0)[a];
                ensure(u>=0 && u<=4 && std::floor(u)==u,"group count");
                s[a/5][a%5]=int(u);
            }
            auto cf=effect297::Coefficients(pool,w.data(i,0));
            *out.mutable_data(i)=float(cf.effect(s));
        }
        return out;
    }
    Floats control() const {
        Floats out({int(active.size()),3});
        for(int j=0;j<active.size();++j) {
            const auto& t=trees[active[j]];
            ensure(t.done() && t.clips297<=t.calls297,"bad adjusted count");
            *out.mutable_data(j,0)=float(t.draw297);
            *out.mutable_data(j,1)=float(t.calls297);
            *out.mutable_data(j,2)=float(t.clips297);
        }
        return out;
    }
    Floats diagnostics() const {
        Floats out({int(active.size()),4});
        for(int j=0;j<active.size();++j) {
            const auto& t=trees.at(active[j]);
            ensure(t.done() && t.stats.simulations==t.config.simulations,"unfinished search");
            *out.mutable_data(j,0)=float(t.seen218);
            *out.mutable_data(j,1)=float(t.repeated218);
            *out.mutable_data(j,2)=float(t.revised218);
            *out.mutable_data(j,3)=float(t.stats.simulations);
        }
        return out;
    }
    // Test from the final tree. Reconstruct the expected sums in double precision
    // with the final refill distribution, independent of the backup increments.
    Floats account() const {
        Floats out({int(active.size()),7});
        for(int j=0;j<active.size();++j) {
            const auto& t=trees.at(active[j]);
            ensure(t.done() && t.stats.simulations==t.config.simulations,"unfinished search");
            double worst=0,rootdiff=0,stale=0,pools=0,direct=0,deep=0,idle=0;
            std::vector<double> mass(t.nodes.size());
            for(int i=int(t.nodes.size())-1;i>=0;--i){
                const auto& n=t.nodes[i];
                ensure(std::isfinite(n.sum0) && std::abs(n.mean0())<=1.0001f,"nonfinite or out-of-range mean");
                if(!n.visits) {
                    // A nested refill can request a prior; resuming from the root
                    // may draw a different parent refill sample before this node is revisited.
                    ensure(i>0 && n.state.phase==Phase::chance && n.expanded &&
                           n.count==0 && n.samples==0 && n.sum0==0.f,"unexpected zero visits");
                    ++idle;
                    mass[i]=0.;
                    continue;
                }
                if(n.state.phase==Phase::chance) {
                    ++pools;
                    double prior=n.expanded?t.tuning.afterstate_prior:0.;
                    double sum=prior*n.raw0;
                    int count=0;
                    for(int k=0;k<n.count;++k) {
                        const auto& ce=t.chance_edges[n.first+k];
                        ensure(ce.child>i && ce.multiplicity>0,"bad chance tree");
                        sum+=ce.multiplicity*mass[ce.child]/t.nodes[ce.child].visits;
                        count+=ce.multiplicity;
                    }
                    ensure(count==n.samples && count>0,"bad pool count");
                    const auto& pool=n.state.bag_size?n.state.bag:n.state.discard;
                    ensure(bool(n.cv297)==(gain>0.f && effect297::count(pool)>=20),"wrong correction condition");
                    if(n.cv297) {
                        double cv=0.;
                        for(int q=0;q<n.count;++q) {
                            const auto& ce=t.chance_edges[n.first+q];
                            cv+=ce.multiplicity*n.cv297->effect(t.nodes[ce.child].state.sources);
                        }
                        ensure(std::abs(cv-n.sum297)<1.e-6,"incorrect weighted total");
                        sum-=(n.state.current?-double(gain):double(gain))*cv;
                    } else ensure(n.sum297==0.,"unexpected adjustment");
                    mass[i]=std::clamp(sum/(count+prior),-1.,1.)*n.visits;
                } else if(n.state.phase==Phase::terminal) {
                    mass[i]=terminal_reward(n.state,0)*double(n.visits);
                } else {
                    int used=0;
                    double sum=0.;
                    for(int k=0;k<n.count;++k) {
                        const auto& e=t.edges[n.first+k];
                        if(!e.visits) {
                            ensure(e.sum0==0.f,"zero-visit mass");
                            if(e.child>=0) {
                                const auto& next=t.nodes.at(e.child);
                                ensure(e.child>i && !next.visits && next.state.phase==Phase::chance &&
                                       next.expanded && !next.count && !next.samples && next.sum0==0.f,
                                       "unexpected detached child");
                            }
                            continue;
                        }
                        ensure(e.child>i && t.nodes[e.child].visits==e.visits,"wrong edge visits");
                        const auto& child=t.nodes[e.child];
                        double delta=std::abs(double(e.sum0)-child.sum0)/e.visits;
                        if(child.state.phase==Phase::chance && e.visits>1) {
                            ++direct;
                            if(delta>1.e-5)++stale;
                        }
                        if(child.state.phase==Phase::draft && std::abs(double(e.sum0)-mass[e.child])/e.visits>1.e-5)++deep;
                        ensure(!refresh || delta<1.e-4,"parent mass differs from child");
                        sum+=mass[e.child];
                        used+=e.visits;
                    }
                    ensure(used<=n.visits,"bad child count");
                    mass[i]=sum+double(n.visits-used)*n.raw0;
                }
                double diff=std::abs(mass[i]-n.sum0)/n.visits;
                if(!i)rootdiff=diff;
                worst=std::max(worst,diff);
            }
            ensure(!refresh || worst<1.e-4,"inconsistent reconstructed mass");
            const double z[]={pools,direct,stale,deep,worst,rootdiff,idle};
            for(int k=0;k<7;++k)*out.mutable_data(j,k)=float(z[k]);
        }
        return out;
    }
    explicit Reuse47Tables(int n):Match(n){cache.symmetric=true;}
    void begin_batch(const std::vector<int>& ids,const std::vector<uint64_t>& seeds,
                     int budget,float noise,uint64_t tag) {
        ensure(ids.size()==seeds.size() && budget>=16 && budget<=10000 && tag>0,"invalid search");
        version=tag;active=ids;cumulative.resize(trees.size()); for(int i:ids)cumulative.at(i)=budget;
        for(size_t j=0;j<ids.size();++j){
            auto i=ids[j];auto& t=trees.at(i);
            t.config={budget,16,96,4,256,noise,0.1f,50.f};
            t.tuning={1,.25f,2.f,.5f,1.f,.25f,true};
            t.pairing=flags.at(j)==2;
            
            t.tuning.subtree_reuse=t.reuse47;
            t.carried47=0;
            t.refresh223=refresh;
            t.gain297=gain;
            t.draw297=t.calls297=t.clips297=0;
            t.seen218=t.repeated218=t.revised218=0;
            
            t.begin(states.at(i),seeds[j],tag,true);
            if(t.stats.reused_nodes) {
                const auto& root=t.nodes.at(0);
                for(int k=0;k<root.count;k++)t.carried47+=t.edges.at(root.first+k).visits;
                ensure(root.visits==1+t.carried47,"invalid inherited edge count");
            }
        }
    }

    std::vector<int> cumulative;


    void retain47(bool enabled){
        ensure(!version && active.empty(),"configure before search");
        for(auto& t:trees)t.reuse47=enabled;
    }
    std::vector<VisitCount> inherited47(){
        std::vector<VisitCount> out;
        for(int i:active)out.push_back(trees.at(i).carried47);
        return out;
    }
    void puct47(int variant,float exploration,float reduction){
        ensure(variant>=0 && variant<=3 && exploration>0.f && exploration<=10.f
               && reduction>=0.f && reduction<=2.f,"invalid puct configuration");
        for(auto& t:trees){
            t.variant47=variant;
            t.cpuct47=exploration;
            t.fpu47=reduction;
        }
    }
    void inject(Floats delta){
        ensure(delta.ndim()==2 && delta.shape(0)==active.size() && delta.shape(1)==180,"bad shift");
        for(int j=0;j<active.size();++j)trees.at(active.at(j)).root43(delta.data(j,0));
    }
    void advance43(const std::vector<int>& ids,int more){
        ensure(more>=16 && more<=10000 && !ids.empty(),"bad extra budget");
        std::vector<bool> allowed(trees.size());
        for(auto id:active)allowed.at(id)=true;
        for(int i:ids){
            ensure(allowed.at(i) && trees.at(i).done() && cumulative.at(i)<=std::numeric_limits<int>::max()-more,"invalid continuation");
            allowed.at(i)=false;
        }
        for(int i:ids){trees.at(i).continue_epoch(more);cumulative.at(i)+=more;}
        active=ids;
    }

    py::tuple snapshot43(){
        int n=int(active.size());
        Floats policies({n,180}),values(n);
        std::vector<int> moves,visits,current;
        for(int j=0;j<n;j++){
            auto& t=trees.at(active[j]);
            ensure(t.pending<0,"cannot sample unfinished network query");
            if(!t.completed){
                std::fill_n(policies.mutable_data(j,0),180,0.f);
                *values.mutable_data(j)=0.f;moves.push_back(-1);
            }else{
                Action a;float v;
                t.result(policies.mutable_data(j,0),a,v,true);
                ensure(legal(states[active[j]],a),"illegal partial action");
                moves.push_back(a);*values.mutable_data(j)=v;
            }
            visits.push_back(int(t.stats.simulations));current.push_back(t.completed);
        }
        return py::make_tuple(moves,policies,values,visits,current);
    }
    void focus441(const std::vector<int>& ids){
        std::vector<bool> seen(trees.size());
        for(int i:ids){
            ensure(i>=0 && i<int(trees.size()) && !seen.at(i) && cumulative.at(i)>0,"bad active index");
            ensure(trees.at(i).pending<0,"outstanding request");
            seen.at(i)=true;
        }
        active=ids;
    }
    std::vector<int> ready441(){
        std::vector<int> finished;
        for(int i:active)if(trees.at(i).done())finished.push_back(i);
        return finished;
    }
    int fetch(Floats x){
        ensure(x.size()>=active.size()*172,"short buffer");
        requests.clear();
        for(int i:active){
            auto& t=trees[i];
            while(t.request(x.mutable_data()+requests.size()*172)){
                float logits[180],v;
                cache.symmetric=t.nodes.at(t.pending).state.phase!=Phase::chance;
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
            cache.symmetric=t.nodes.at(t.pending).state.phase!=Phase::chance;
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
            ensure(legal(states[i],a) && t.stats.simulations==cumulative.at(i),"invalid search result");
            moves.push_back(a);*values.mutable_data(j)=v;
            simulations+=t.stats.simulations;chance+=t.stats.chance_draws;
            after+=t.stats.afterstate_evaluations;reuse+=t.stats.reused_nodes;
        }
        return py::make_tuple(moves,rows,values,simulations,chance,after,reuse);
    }
    int phase(int i){return int(states.at(i).phase);}
};
PYBIND11_MODULE(reuse47,m){
    m.def("effects",&Reuse47Tables::effects);
    py::class_<Reuse47Tables>(m,"Tables")
        .def(py::init<int>())
        .def("check",[](Reuse47Tables& t,int i,int k,int r,Floats x,Flags m){t.check(i,k,r,x,m);})
        .def("step",[](Reuse47Tables& t,int i,int a){return t.step(i,a);})
        .def("result",[](Reuse47Tables& t,int i){return t.result(i);})
        .def("observe",[](Reuse47Tables& t,const std::vector<int>& ids,Floats x){t.observe_batch(ids,x);})
        .def("phase",&Reuse47Tables::phase)
        .def("retain47",&Reuse47Tables::retain47).def("inherited47",&Reuse47Tables::inherited47).def("puct47",&Reuse47Tables::puct47).def("inject",&Reuse47Tables::inject).def("advance43",&Reuse47Tables::advance43).def("snapshot43",&Reuse47Tables::snapshot43).def("focus",&Reuse47Tables::focus441).def("ready",&Reuse47Tables::ready441).def("start",&Reuse47Tables::begin_batch).def("request",&Reuse47Tables::fetch)
        .def("submit",&Reuse47Tables::answer).def("finish",&Reuse47Tables::export_search)
        .def("configure",&Reuse47Tables::configure)
        .def("activate",&Reuse47Tables::activate).def("control",&Reuse47Tables::control).def("diagnostics",&Reuse47Tables::diagnostics).def("account",&Reuse47Tables::account).def("hits",[](Reuse47Tables& t){return t.cache.hits;});
}
