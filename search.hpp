#pragma once
// PUCT over public Ceramic states. No reference to a live Game or its RNG.
namespace azsearch {
using Values = std::array<double,4>;  // absolute seat order everywhere in the tree
enum class Kind { decision, deal, terminal };

struct Node;
struct Edge {
    int id;
    float prior;
    std::unique_ptr<Node> child;
};

struct Node {
    State state;
    Node* parent;
    Kind kind = Kind::decision;
    int visits = 0, pending = 0;
    Values net{}, sum{};
    std::vector<Edge> actions;
    std::vector<std::unique_ptr<Node>> outcomes;

    Node(const State& s, Node* prev=nullptr): state(s), parent(prev) {}
    int actor() const { return state.get_current_player(); }
    int seats() const { return state.get_rules()->player_count; }

    void finish() {
        kind=Kind::terminal;
        Game::score_final(state);
        std::array<std::pair<int,int>,4> rank{};
        for(int i=0;i<seats();++i){
            auto &p=state.get_panel(i);
            rank[i]={p.get_score(),p.get_wall().completed_line_count()};
        }
        auto end=rank.begin()+seats();
        auto high=*std::max_element(rank.begin(),end);
        double share=1.0/std::count(rank.begin(),end,high);
        for(int i=0;i<seats();++i) net[i]=rank[i]==high ? share : 0.;
    }

    Node* follow(Edge& e) {
        if(!e.child){
            auto c=std::make_unique<Node>(state,this);
            State &s=c->state;
            int id=e.id;
            Game::apply(Action{ushort(id/30),Tile(ushort(id/6%5)),ushort(id%6)},s);
            s.next_player();
            if(s.is_round_finished()){
                Game::score_panels(s);
                Game::apply_first_token(s);
                if(s.is_game_finished()) c->finish();
                else c->kind=Kind::deal;
            }
            e.child=std::move(c);
        }
        return e.child.get();
    }

    Edge& select(double cpuct) {
        // Virtual loss for concurrently queued paths. FPU uses this actor's
        // value, never a sign inversion from a parent or another seat.
        const int i=actor();
        double scale=cpuct*std::sqrt(double(visits+pending+1));
        double best=-1e100;
        Edge *pick=nullptr;
        for(auto &e: actions) {
            auto c=e.child.get();
            int v=c ? c->visits+c->pending : 0;
            double q=v ? c->sum[i]/v : std::max(0.,net[i]-.035);
            double score=q+scale*e.prior/(1+v);
            if(score>best){ best=score; pick=&e; }
        }
        return *pick;
    }
    void reserve(int change){
        for(auto p=this;p;p=p->parent) p->pending+=change;
    }
    void backup(){
        for(auto p=this;p;p=p->parent){
            ++p->visits;
            for(int i=0;i<4;++i) p->sum[i]+=net[i];
        }
    }
    int inherited() const {
        int k=0;
        for(auto &e:actions) if(e.child) k+=e.child->visits;
        return k;
    }
};

struct Stats {
    int draws=0, chance=0, terminals=0, expanded=0, depth=0, deepest=0, reuse=0;
};

struct Tree {
    std::unique_ptr<Node> root;
    std::mt19937 random;
    Stats stats;
    bool busy=false;
    Tree(const Episode& e, unsigned seed): root(std::make_unique<Node>(e.position())), random(seed) {}

    Node* sample(Node* p){
        ++stats.chance;
        // Progressive widening: independent deals up to ceil(sqrt(visits)).
        // Replays select uniformly, never by the outcome's estimated strength.
        int k=int(p->outcomes.size());
        if(k*k < p->visits+p->pending+1){
            Game simulator(p->state.get_rules(),int(random() & 0x7fffffff));
            simulator.override_state(p->state);
            simulator.start_round();
            p->outcomes.emplace_back(std::make_unique<Node>(simulator.get_state(),p));
            ++stats.draws;
            return p->outcomes.back().get();
        }
        return p->outcomes[std::uniform_int_distribution<int>(0,k-1)(random)].get();
    }

    bool enqueue(std::vector<Node*>& batch,double cpuct){
        auto p=root.get();
        int depth=0;
        while(p->kind==Kind::decision && !p->actions.empty()){
            p=p->follow(p->select(cpuct));
            ++depth;
            if(p->kind==Kind::deal) p=sample(p);
        }
        if(p->pending) return false; // flush instead of evaluating a duplicate
        stats.deepest=std::max(stats.deepest,depth);
        stats.depth+=depth;
        if(p->kind==Kind::terminal){
            p->backup();
            ++stats.terminals;
        } else {
            batch.push_back(p);
            p->reserve(1);
            ++stats.expanded;
        }
        return true;
    }

    bool advance(int id,const Episode& e){
        if(busy) throw std::logic_error("search busy");
        auto &actual=e.position();
        std::unique_ptr<Node> next;
        for(auto &a:root->actions){
            if(a.id!=id || !a.child) continue;
            if(a.child->kind==Kind::decision && a.child->state==actual)
                next=std::move(a.child);
            else if(a.child->kind==Kind::deal){
                for(auto &sample:a.child->outcomes)
                    if(sample->state==actual){next=std::move(sample);break;}
            }
            break;
        }
        bool reused=bool(next);
        if(!next) next=std::make_unique<Node>(actual);
        next->parent=nullptr;
        root=std::move(next);
        return reused;
    }

    py::dict result(int budget) const {
        const auto &r=*root;
        std::array<int,300> visits{};
        std::array<float,300> prior{};
        std::array<Values,300> q{};
        int move=-1;
        for(auto &a:r.actions){
            int i=a.id;
            prior[i]=a.prior;
            if(a.child && a.child->visits){
                visits[i]=a.child->visits;
                for(int j=0;j<r.seats();++j) q[i][j]=a.child->sum[j]/visits[i];
            }
            int count=budget ? visits[i] : 0;
            int top=move<0 ? -1 : (budget ? visits[move] : 0);
            if(count>top || (count==top && prior[i]>prior[move])) move=i;
        }
        if(r.inherited()!=stats.reuse+budget || r.pending || move<0)
            throw std::logic_error("incorrect root accounting");
        py::array_t<double> values({300,4});
        for(int i=0;i<300;i++) std::copy_n(q[i].data(),4,values.mutable_data(i,0));
        return py::dict("move"_a=move,"actor"_a=r.actor(),"visits"_a=visits,
                        "prior"_a=prior,"q"_a=values,"net"_a=r.net,
                        "reuse"_a=stats.reuse,"expanded"_a=stats.expanded,
                        "terminals"_a=stats.terminals,"draws"_a=stats.draws,
                        "chance"_a=stats.chance,"depth_sum"_a=stats.depth,
                        "max_depth"_a=stats.deepest);
    }
};

// Python does just one batched neural call per wave. The only conversion
// between relative and absolute value order happens here, at the leaf.
inline void infer(const std::vector<Node*>& nodes,const py::function& evaluator,bool initial){
    int size=int(nodes.size());
    if(!size) return;
    py::array_t<float> x({size,280});
    py::array_t<bool> legal({size,300});
    for(int i=0;i<size;++i)
        Episode::encode_position(nodes[i]->state,x.mutable_data(i,0),legal.mutable_data(i,0));
    using Output=py::array_t<float,py::array::c_style | py::array::forcecast>;
    auto y=Output::ensure(evaluator(x,legal));
    if(!y || y.ndim()!=2 || y.shape(0)!=size || y.shape(1)!=304)
        throw std::invalid_argument("expected [batch,304] policy and values");
    for(int i=0;i<size;++i){
        auto p=nodes[i];
        auto f=y.data(i,0);
        auto mask=legal.data(i,0);
        double ps=0,vs=0;
        for(int j=0;j<304;++j){
            if(!std::isfinite(f[j]) || f[j]<0) throw std::invalid_argument("invalid probability");
            if(j<300 && mask[j]) ps+=f[j];
            if(j>=300 && j<300+p->seats()) vs+=f[j];
        }
        if(ps<=0 || vs<=0) throw std::invalid_argument("empty policy/value");
        for(int j=0;j<p->seats();++j)
            p->net[(p->actor()+j)%p->seats()]=f[300+j]/vs;
        for(int j=0;j<300;++j) if(mask[j])
            p->actions.push_back(Edge{j,float(f[j]/ps),nullptr});
        if(!initial){
            p->reserve(-1);
            p->backup();
        }
    }
}

inline py::list search(std::vector<Tree*> trees,int budget,const py::function& evaluate,
                       int width,double cpuct){
    if(budget<0 || budget>100000 || width<1 || width>64 || !std::isfinite(cpuct) || cpuct<=0)
        throw std::invalid_argument("invalid search parameters");
    std::unordered_set<Tree*> distinct;
    for(auto t:trees)
        if(!t || t->busy || !distinct.insert(t).second) throw std::invalid_argument("invalid tree batch");
    std::vector<Node*> leaves;
    std::vector<int> left(trees.size(),budget);
    try {
        for(auto t:trees){
            t->busy=true;
            t->stats=Stats{};
            t->stats.reuse=t->root->inherited();
            if(t->root->actions.empty()) leaves.push_back(t->root.get());
        }
        infer(leaves,evaluate,true);
        bool more=budget>0;
        while(more){
            more=false;
            leaves.clear();
            for(size_t i=0;i<trees.size();++i){
                for(int j=0;j<width && left[i];++j){
                    if(!trees[i]->enqueue(leaves,cpuct)) break;
                    --left[i];
                }
                if(left[i]) more=true;
            }
            infer(leaves,evaluate,false);
        }
        py::list results;
        for(auto t:trees){
            results.append(t->result(budget));
            t->busy=false;
        }
        return results;
    } catch(...){
        for(auto t:trees){
            t->root=std::make_unique<Node>(t->root->state);
            t->busy=false;
        }
        throw;
    }
}

inline void bind(py::module_ &m){
    py::class_<Tree>(m,"SearchTree")
        .def(py::init<const Episode&,unsigned>(), "episode"_a,"seed"_a)
        .def("advance",&Tree::advance);
    m.def("search_many",&search,"trees"_a,"simulations"_a,"evaluate"_a,"width"_a=8,"cpuct"_a=1.35);
}
} // namespace azsearch
