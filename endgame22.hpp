#pragma once
// Optional, two-seat proof search on the same public states as PUCT.
// Never draws a tile. Never returns a partial search as an exact result.
namespace exact22 {
using Key = std::array<int,3>;  // outcome, points and completed-row margins for seat 0
constexpr Key lo{-2,0,0}, hi{2,0,0};
struct Line {
    Key key;
    std::array<int,4> scores{};   // points 0, rows 0, points 1, rows 1
    std::vector<int> reverse;
};
struct Exhausted {};

static int encode(Action a) { return 30*a.pick + 6*int(a.color) + a.place; }

static bool eligible(const State& s, int depth) {
    if(s.get_rules()->player_count!=2) return false;
    // Any pick removes at least one nonempty (source,colour) group. Moving
    // remainders to the centre can merge groups but cannot split them.
    int groups=0;
    for(int i=0;i<=s.get_rules()->factory_count();++i){
        auto &t=i ? s.get_factory(i).tiles : s.get_center().tiles;
        for(int q:t.get_quantities()) if(q>0 && ++groups>depth) return false;
    }
    for(int k=0;k<2;++k) {
        auto &p=s.get_panel(k);
        for(int r=1;r<=5;++r){
            if(!p.get_pyramid().is_filled(r)) continue;
            int tiles=0;
            for(int c=1;c<=5;++c) tiles+=p.get_wall().get_placed_at(c,r);
            if(tiles==4) return true;
        }
    }
    return false;
}

static Line finish(State& s) {
    Game::score_panels(s);
    Game::apply_first_token(s);
    if(!s.is_game_finished()) throw std::logic_error("unproven end of game");
    Game::score_final(s);
    auto &a=s.get_panel(0), &b=s.get_panel(1);
    int x=a.get_score(), y=b.get_score();
    int u=a.get_wall().completed_line_count(), v=b.get_wall().completed_line_count();
    int diff=x==y ? u-v : x-y;
    return {{(diff>0)-(diff<0),x-y,u-v},{x,u,y,v},{}};
}

struct Solver {
    int limit, nodes=0;
    Line after(const State& s, Action a, Key alpha, Key beta) {
        if(nodes>=limit) throw Exhausted{};
        ++nodes;
        State child(s);
        Game::apply(a,child);
        child.next_player();
        Line r=child.is_round_finished() ? finish(child) : best(child,alpha,beta);
        r.reverse.push_back(encode(a));
        return r;
    }
    Line best(const State& s, Key alpha, Key beta) {
        bool maximize=s.get_current_player()==0;
        Line value{maximize ? lo : hi};
        for(auto a: Game::all_legal(s)){
            Line r=after(s,a,alpha,beta);
            if(maximize ? r.key>value.key : r.key<value.key) value=std::move(r);
            if(maximize) alpha=std::max(alpha,value.key);
            else beta=std::min(beta,value.key);
            if(alpha>=beta) break;
        }
        if(value.reverse.empty()) throw std::logic_error("no legal response");
        return value;
    }
};

static py::object solve(const Episode& e,int depth,int limit){
    if(depth<1 || depth>7 || limit<1 || limit>1000000)
        throw std::invalid_argument("invalid proof budget");
    auto &s=e.position();
    if(!eligible(s,depth)) return py::none();
    Solver solver{limit};
    py::dict choices;
    try {
        // Separate full windows at the root certify *each* candidate action.
        for(auto a:Game::all_legal(s)){
            Line r=solver.after(s,a,lo,hi);
            std::reverse(r.reverse.begin(),r.reverse.end());
            choices[py::int_(encode(a))]=py::make_tuple(r.key,r.scores,r.reverse);
        }
    } catch(const Exhausted&) { return py::none(); }
    return py::make_tuple(choices,solver.nodes);
}
}

PYBIND11_MODULE(ceramic_endgame,m) {
    py::module_::import("ceramic_rl");
    m.def("solve",&exact22::solve,"episode"_a,"depth"_a=4,"limit"_a=50000);
}
