#include <chrono>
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

// Training-only deterministic final-round W/D/L, using the public engine from settlement51.
// The cache is local to one original position. No live game calls this function.
#include <algorithm>
#include <array>
#include <cstdint>
namespace freeproof {
struct Limit {};
struct Key {
    std::uint64_t rows, sources;
    bool operator==(const Key&) const = default;
};
struct Entry {
    Key k{};
    // -1 unknown, 0 false, 1 true for the two Boolean thresholds.
    std::array<signed char,2> result{-1,-1};
};
static Key key(const State& s) {
    // In a locked final round scores and walls do not change until terminal settlement.
    // Floor colors, discard, next starter, bag and turn count do not affect any future
    // legal take or final score. Retain player, marker, floor counts and all pattern lines.
    std::uint64_t r=0;
    std::uint64_t u=2*s.current+s.token_available;
    for(const auto& p:s.players) {
        for(int i=0;i<5;++i)r=(r<<6)|(p.pattern_count[i]*6+p.pattern_color[i]);
        u=(u<<3)|p.floor_count;
    }
    // Each factory is either intact or permanently empty, and is anchored by its
    // original slot. A center color never has more than the 20 tiles of that color.
    for(int i=0;i<5;++i)u=(u<<1)|(s.sources[i]!=Counts{});
    for(auto n:s.sources[center])u=(u<<5)|n;
    return {r,u};
}
struct Move { Action a; int priority; };
static int priority(const State& s,Action a) {
    const auto& p=s.players[s.current];
    int src=source_of(a),d=destination_of(a),c=color_of(a),count=s.sources[src][c];
    int spill=count,bonus=0;
    if(d!=azul::floor) {
        int need=d+1-p.pattern_count[d];
        spill=std::max(0,count-need);
        if(count>=need) {
            auto tmp=p;
            bonus=place_and_score(tmp,d,c);
            auto w=tmp.wall;int col=column_of(d,c);
            if((w&column_mask(col))==column_mask(col))bonus+=7;
            if((w&color_mask(c))==color_mask(c))bonus+=10;
            if((w&row_mask(d))==row_mask(d))bonus+=2;
        }
    }
    constexpr int penalty[8]={0,1,2,4,6,8,11,14};
    const int newfloor=std::min(7,int(p.floor_count)+spill+int(src==center && s.token_available));
    return 32*(bonus+penalty[p.floor_count]-penalty[newfloor])+count-int(d==azul::floor);
}
struct Tree {
    std::vector<Entry> table;
    int limit,work=0,hits=0,boundary; 
    explicit Tree(int cap):table(1<<14),limit(cap){}
    static unsigned slot(Key k) {
        auto value=k.rows*0x9e3779b97f4a7c15ULL + k.sources*0xbf58476d1ce4e5b9ULL;
        value^=value>>29;
        value*=0x94d049bb133111ebULL;
        return unsigned(value>>(64-14));
    }
    bool can(const State& s,int threshold) {
        if(++work>limit)throw Limit{};
        if(s.phase==Phase::terminal)return int(terminal_reward(s,0))>=threshold;
        if(s.phase==Phase::chance)return boundary>=threshold; if(s.phase!=Phase::draft)throw std::logic_error("phase");
        auto k=key(s);
        auto& e=table[slot(k)];
        if(e.k==k && e.result[threshold]!=-1) {++hits;return bool(e.result[threshold]);}
        bool skip[6]={};
        for(int i=1;i<5;++i)for(int j=0;j<i;++j)if(s.sources[i]==s.sources[j])skip[i]=true;
        auto a=legal_actions(s);
        std::array<Move,action_count> moves;
        int n=0;
        for(auto m:a)if(!skip[source_of(m)])moves[n++]={m,priority(s,m)};
        if(!n)throw std::logic_error("empty draft");
        std::sort(moves.begin(),moves.begin()+n,[](auto x,auto y){
            return x.priority!=y.priority?x.priority>y.priority:x.a<y.a;
        });
        // At seat zero it suffices to find a success; at seat one any refutation suffices.
        bool result=s.current!=0;
        for(int i=0;i<n;++i) {
            State next=s;apply_unchecked(next,moves[i].a);
            if(can(next,threshold)==(s.current==0)){result=s.current==0;break;}
        }
        if(!(e.k==k))e=Entry{k};
        e.result[threshold]=result;
        if(result && threshold==1)e.result[0]=1;
        if(!result && threshold==0)e.result[1]=0;
        return result;
    }
};
using Acts=py::array_t<int,py::array::c_style|py::array::forcecast>;

// Public positions always have the mover at relative seat zero. An unknown refill is
// a loss for the lower bound and a win for the upper bound. Never sample it.
static py::tuple pick(const Array& x,int proposed,int probeWork) {
    
    
    if(x.ndim()!=1||x.shape(0)!=172||probeWork<0)throw std::invalid_argument("bad probe or observation");
    State s=restore_public(x.data(0));
    std::vector<Move> moves;
    for(Action a:legal_actions(s)) moves.push_back({a,priority(s,a)});
    std::sort(moves.begin(),moves.end(),[](Move a,Move b){
        return a.priority>b.priority || (a.priority==b.priority && a.a<b.a);
    });
    if(proposed<0) proposed=moves.front().a;
    if(!legal(s,Action(proposed)))throw std::invalid_argument("illegal proposal");
    int chosen=proposed,work=0,lower=-1,upper=1,status=0;
    if(moves.size()==1||probeWork<75)return py::make_tuple(chosen,work,lower,upper,0);
    auto seek=[&](Tree& t,int a,int need){
        State child=s;apply_unchecked(child,Action(a));
        return t.can(child,need);
    };
    { py::gil_scoped_release release;
    Tree low(probeWork);low.boundary=-1;
    bool complete=false;
    int saved=-1;
    try {
        if(seek(low,proposed,1)){
            lower=1;complete=true;
        } else {
            for(auto m:moves){
                if(m.a!=proposed && seek(low,m.a,1)){
                    chosen=m.a;lower=1;break;
                }
            }
            if(lower<1){
                if(seek(low,proposed,0)){lower=0;saved=proposed;}
                else for(auto m:moves)if(m.a!=proposed && seek(low,m.a,0)){saved=m.a;break;}
            }
            complete=true;
        }
    }catch(const Limit&){}
    work=low.work;
    status=lower==1?1:0;
    if(complete && lower<1 && work<probeWork){
        Tree high(probeWork-work);high.boundary=1;
        try{
            if(!seek(high,proposed,0)){
                upper=-1;
                if(saved>=0){chosen=saved;lower=0;status=2;}
            }else if(!seek(high,proposed,1))upper=0;
            // If a draw is proven for the proposed action, confirm no potential win,
            // including branches that leave this round, before stopping the search.
            if(status==0 && lower==0){
                bool possible=false;
                for(auto m:moves)if(seek(high,m.a,1)){possible=true;break;}
                if(!possible)status=3;
            }
        }catch(const Limit&){}
        work+=high.work;
    }
    }
    return py::make_tuple(chosen,work,lower,upper,status);
}
}

// Public, side-relative features. Input dimension per player = 160.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <vector>
#include "factory_symmetry.hpp"
namespace autonn {
constexpr int D=160,H=64,M=16;
using Vec=std::array<float,D>;
struct alignas(32) Pair {Vec side[2];};
struct Pool{
    int all[5]{},mx[5]{},exact[5]{},shops=0,stacks=0;
    explicit Pool(const State& s){
        for(int k=0;k<6;k++){
            int total=0;
            for(int c=0;c<5;c++){
                int q=s.sources[k][c];
                if(!q)continue;
                all[c]+=q;mx[c]=std::max(mx[c],q);exact[c]|=1<<q;
                total+=q;stacks++;
            }
            shops+=int(k<5 && total>0);
        }
    }
};
constexpr int penalty[8]={0,1,2,4,6,8,11,14};
inline void encode_player(const State& s,const Pool& pool,int p,Vec& f){
    const auto& a=s.players[p];auto q=a;
    int gain=0,done=0,waiting=0,available=0,urgent=0,best=0,risks=0;
    for(int k=0;k<25;k++)f[k]=float((a.wall>>k)&1U);
    for(int r=0;r<5;r++){
        int k=a.pattern_count[r],c=a.pattern_color[r],need=r+1-k;
        f[50+r]=k*.2f;
        if(k){
            f[25+5*r+c]=1;
            if(need==0){gain+=place_and_score(q,r,c);done++;f[55+r]=1;}
            else{
                waiting+=k;
                f[60+r]=pool.all[c]>=need;f[65+r]=pool.mx[c]>=need;
                f[70+r]=(pool.exact[c]>>need)&1;
                f[75+r]=std::max(0,need-pool.all[c])*.2f;
                f[80+r]=float(s.bag[c])*.05f;
            }
        }
    }
    const int raw=int(a.score)+gain,loss=std::min(raw,penalty[a.floor_count]);
    int bonus=end_bonus(q.wall);
    for(int c=0;c<5;c++){
        int open=0,cash=0,minimum=8,exact=0;
        const int count=pool.mx[c];
        for(int r=0;r<5;r++)if(accepts(a,r,c)){
            int need=r+1-a.pattern_count[r];
            ++open;minimum=std::min(minimum,need);
            if(count>=need){
                ++cash;
                exact+=int((pool.exact[c]>>need)&1);
                auto tmp=q;
                const int value=place_and_score(tmp,r,c)+end_bonus(tmp.wall)-bonus;
                best=std::max(best,value);
                urgent+=std::popcount(q.wall&row_mask(r))==4;
            }
        }
        f[85+c]=std::popcount(q.wall&row_mask(c))*.2f;
        f[90+c]=std::popcount(q.wall&column_mask(c))*.2f;
        f[95+c]=std::popcount(q.wall&color_mask(c))*.2f;
        f[100+c]=pool.all[c]*.2f;
        f[105+c]=pool.mx[c]*.25f;
        f[110+c]=s.sources[5][c]*.25f;
        f[115+c]=s.bag[c]*.05f;
        f[120+c]=s.discard[c]*.05f;
        f[125+c]=open*.2f;f[130+c]=cash*.2f;
        f[135+c]=exact*.2f;f[140+c]=std::max(0,count-minimum)*.25f;
        available+=cash;risks+=(!open)*pool.all[c];
    }
    f[145]=s.round*.2f;f[146]=s.tiles_remaining*.05f;f[147]=pool.shops*.2f;
    f[148]=pool.stacks*.1f;f[149]=s.token_available;f[150]=!s.token_available&&s.next_start==p;
    f[151]=float(s.phase==Phase::chance);
    f[152]=complete_rows(q.wall);f[153]=done*.25f;f[154]=a.floor_count/7.f;
    f[155]=loss/10.f;f[156]=best*.1f;f[157]=risks*.2f;
    f[158]=(raw-loss)*.05f;f[159]=bonus*.05f;
}
inline Pair featurize(const State& s){
    Pool pool(s);Pair x{};
    encode_player(s,pool,0,x.side[0]);encode_player(s,pool,1,x.side[1]);
    return x;
}
constexpr int F=2*D;
inline void write(const State& s,float* dest){
    Pair p=featurize(s);
    for(int i=0;i<2;i++)std::copy_n(p.side[s.current^i].data(),D,dest+D*i);
}
using Ints=py::array_t<int,py::array::c_style|py::array::forcecast>;
inline py::tuple batch(const Array& x,const Ints& acts){
    if(x.ndim()!=2||x.shape(1)!=172||acts.ndim()!=2||x.shape(0)!=acts.shape(0))
        throw std::invalid_argument("expected N x 172 and N x K");
    int n=int(x.shape(0)),k=int(acts.shape(1));
    py::array_t<float> f({n,k+1,2,D}),sgn({n,k}),win({n,k});
    for(int i=0;i<n;i++){
        State s=restore_public(x.data(i,0));
        write(s,f.mutable_data(i,0,0,0));
        for(int j=0;j<k;j++){
            int a=*acts.data(i,j);
            if(a<0||a>=180||!legal(s,Action(a)))throw std::invalid_argument("illegal training action");
            State t=s;apply_unchecked(t,Action(a));
            bool end=t.phase==Phase::terminal;
            *sgn.mutable_data(i,j)=end?0.f:t.current?-1.f:1.f;
            *win.mutable_data(i,j)=end?terminal_reward(t,0):0.f;
            write(t,f.mutable_data(i,j+1,0,0));
        }
    }
    return py::make_tuple(f,sgn,win);
}
}

// CPU search of the public draft, stopping at uncertain refills.
// Probabilistic values are not proofs. WDL certificates use the independent proof443 path.
#include <limits>
namespace autonn {
using Clock=std::chrono::steady_clock;
using Layer=std::array<float,H>;
struct alignas(32) Acc {Pair input; Layer h[2];};
struct Net{
    alignas(32) float w[D][H],b[H],u[2*H][M],c[M],v[M],z;
    explicit Net(const py::dict& params){
        auto read=[&](const char* name,float* dst,int size){
            auto arr=py::cast<Array>(params[name]);
            if(arr.size()!=size)throw std::invalid_argument("invalid shape");
            for(int i=0;i<size;i++){
                dst[i]=arr.data()[i];
                if(!std::isfinite(dst[i]))throw std::invalid_argument("invalid weights");
            }
        };
        read("w0",&w[0][0],D*H);read("b0",b,H);read("w1",&u[0][0],2*H*M);
        read("b1",c,M);read("w2",v,M);read("b2",&z,1);
    }
    void update(const State& s,Acc& a,const Acc* parent) const{
        a.input=featurize(s);
        for(int p=0;p<2;p++){
            auto& h=a.h[p];const float* in=a.input.side[p].data();
            if(parent)h=parent->h[p];else std::copy_n(b,H,h.data());
            for(int i=0;i<D;i++){
                float d=parent?in[i]-parent->input.side[p][i]:in[i];
                if(d!=0)for(int l=0;l<H;l++)h[l]+=d*w[i][l];
            }
        }
    }
    float score(const Acc& a,int stm)const{
        alignas(32) float m[M];std::copy_n(c,M,m);
        for(int p=0;p<2;p++){
            const auto& h=a.h[stm^p];
            for(int i=0;i<H;i++){
                float r=std::max(0.f,h[i]);auto row=u[p*H+i];
                for(int j=0;j<M;j++)m[j]+=r*row[j];
            }
        }
        const auto& own=a.input.side[stm];const auto& other=a.input.side[1-stm];
        float out=z+1.5f*((own[158]-other[158])+.6f*(own[159]-other[159]));
        for(int i=0;i<M;i++)out+=std::max(0.f,m[i])*v[i];
        return out;
    }
    // Evaluate the same candidate list via both paths. Used only in regression tests.
    py::array_t<float> eval(const Array& obs,const Ints& acts,bool inc) const{
        if(obs.ndim()!=2||obs.shape(1)!=172||acts.ndim()!=2||acts.shape(0)!=obs.shape(0))
            throw std::invalid_argument("bad batch");
        int n=obs.shape(0),k=acts.shape(1);
        py::array_t<float> out({n,k});
        for(int i=0;i<n;i++){
            auto s=restore_public(obs.data(i,0));Acc root;
            if(inc)update(s,root,nullptr);
            for(int j=0;j<k;j++){
                State t=s;int a=*acts.data(i,j);
                if(a<0||a>=180||!apply(t,Action(a)))throw std::invalid_argument("action");
                Acc child;update(t,child,inc?&root:nullptr);
                *out.mutable_data(i,j)=score(child,t.current);
            }
        }
        return out;
    }
};
struct Entry{State state;uint64_t tag=0;float value;int depth;int bound;int best;};
struct Cache{
    std::vector<Entry> entries;
    uint64_t tag=0;
    Cache():entries(16384){}
    Entry& get(const State& s){
        // Hash is just an index. Every hit also compares the full public state.
        uint64_t u=s.current+8*s.next_start+16*s.token_available;
        for(auto& a:s.players){
            uint64_t q=a.floor_count;
            for(int i=0;i<5;i++)q=q*37+6*a.pattern_count[i]+a.pattern_color[i];
            u=u*1000003+q;
        }
        for(auto& shop:s.sources){
            uint64_t x=0;for(auto c:shop)x=x*23+c;
            u=u*1000033+x;
        }
        return entries[(u*11400714819323198485ull)>>(64-14)];
    }
};
thread_local Cache table;
struct Move{int a;float rank;};
struct Timeout{};
struct Search{
    const Net& net;float uncertainty;uint64_t tag;
    int64_t nodes=0,hits=0,leaves=0;
    bool horizon=false;
    bool inc;
    Search(const Net& model,float risk,bool flag):net(model),uncertainty(risk),tag(++table.tag),inc(flag){}
    
    static float order(const State& s,int a){
        const int c=color_of(a),r=destination_of(a),src=source_of(a),n=s.sources[src][c];
        const auto& p=s.players[s.current];int need=r==5?0:r+1-p.pattern_count[r];
        int spill=std::max(0,n-need)+(src==5&&s.token_available);
        float v=1.7f*std::min(need,n)-float(penalty[std::min(7,p.floor_count+spill)]-penalty[p.floor_count]);
        if(need>0&&n>=need){
            Player q=p;v+=place_and_score(q,r,c)+.8f*(end_bonus(q.wall)-end_bonus(p.wall));
        }
        return v+.5f*(src==5&&s.token_available);
    }
    // All scores are absolute relative to player zero at this search root.
    float walk(const State& s,const Acc& parent,int depth,float alpha,float beta){
        nodes++;
        
        if(s.phase==Phase::terminal)return 7.f*terminal_reward(s,0);
        bool maximize=s.current==0;
        if(depth<=0||s.phase==Phase::chance){
            if(s.phase==Phase::draft)horizon=true;
            Acc cur;net.update(s,cur,inc?&parent:nullptr);
            ++leaves;
            float y=std::clamp(net.score(cur,s.current),-4.f,4.f);
            return maximize?y:-y;
        }
        auto& entry=table.get(s);int pv=-1;
        if(entry.tag==tag&&entry.state==s){
            pv=entry.best;
            if(entry.depth==depth&&(entry.bound==0||(entry.bound>0&&entry.value>=beta)||(entry.bound<0&&entry.value<=alpha))){
                hits++;return entry.value;
            }
        }
        Acc cur;net.update(s,cur,inc?&parent:nullptr);
        std::array<Move,180> ms;int count=0;
        for(auto a:legal_actions(s)){
            int k=source_of(a);
            if(k>0&&k<5&&s.sources[k]==s.sources[k-1])continue;
            ms[count++]={int(a),pv==a?1000.f:order(s,a)};
        }
        float start_a=alpha,start_b=beta;
        float best=maximize?-100.f:100.f;int act=-1;
        for(int i=0;i<count;i++){
            int top=i;
            for(int j=i+1;j<count;j++)if(ms[j].rank>ms[top].rank)top=j;
            std::swap(ms[i],ms[top]);
            State t=s;apply_unchecked(t,Action(ms[i].a));
            float score=walk(t,cur,depth-1,alpha,beta);
            if(maximize?score>best:score<best){best=score;act=ms[i].a;}
            if(maximize)alpha=std::max(alpha,best);else beta=std::min(beta,best);
            if(alpha>=beta)break;
        }
        entry={s,tag,best,depth,best<=start_a?-1:best>=start_b?1:0,act};
        return best;
    }
    struct Answer{
        int action=-1,depth=0;
        bool complete=false;
        int64_t nodes=0;
        std::array<float,180> values{};
    };
    void run(State s,const float* prior,float coeff,Answer& accepted){
        Acc root;net.update(s,root,nullptr);
        auto legal_set=legal_actions(s);
        std::vector<Move> list;
        std::array<int,180> rep{};
        for(auto a:legal_set){
            int src=source_of(a);int r=a;
            if(src<5)for(int k=0;k<src;k++)if(s.sources[src]==s.sources[k]){
                r=k*30+a%30;break;
            }
            rep[a]=r;
            if(r==a)list.push_back({int(a),prior[a]});
        }
        for(int depth=1;;depth++){
            horizon=false;
            std::sort(list.begin(),list.end(),[](auto a,auto b){return a.rank>b.rank||(a.rank==b.rank&&a.a<b.a);});
            Answer stage;float best=-1e6;
            for(auto& move:list){
                int a=move.a;State t=s;apply_unchecked(t,Action(a));
                // Full windows at the root: all saved root scores have the same semantics.
                float q=walk(t,root,depth-1,-100.f,100.f);
                stage.values[a]=q;
                move.rank=q+coeff*std::clamp(prior[a],-8.f,0.f);
                if(move.rank>best){best=move.rank;stage.action=a;}
            }
            for(auto a:legal_set)stage.values[a]=stage.values[rep[a]];
            stage.nodes=nodes;stage.depth=depth;stage.complete=!horizon;
            
            const bool stable=accepted.action==stage.action;
            accepted=stage;
            // Compare the next draft layer's predicted branching cost with its
            // utility. An uncertain policy or unstable top choice warrants more work.
            const float next=nodes*std::sqrt(float(list.size()));
            const float demand=(11000.f+51000.f*uncertainty)*(stable?.72f:1.3f);
            if(depth>=2 && next>demand)break;
            // Subsequent rounds are valued at the pre-deal state. MCTS covers refills.
            if(!horizon)break;
        }
    }
};
py::tuple scout(const Net& net,const Array& x,const Array& prior,float risk,float coeff,bool inc){
    
    if(x.ndim()!=1||x.size()!=172||prior.ndim()!=1||prior.size()!=180||!(risk>=0 && risk<=1))
        throw std::invalid_argument("scout inputs");
    auto s=restore_public(x.data(0));
    Search probe(net,risk,inc);
    Search::Answer out;
    {
        py::gil_scoped_release release;
        probe.run(s,prior.data(),coeff,out);
    }
    py::array_t<float> v(180);
    std::copy_n(out.values.data(),180,v.mutable_data());
    return py::make_tuple(out.action,out.depth,out.nodes,probe.nodes,probe.leaves,probe.hits,out.complete,v);
}
}
PYBIND11_MODULE(free45,m){m.def("prove",&freeproof::pick);
    using namespace autonn;
    py::class_<Net>(m,"Net").def(py::init<const py::dict&>()).def("eval",&Net::eval).def("scout",&scout);
}
