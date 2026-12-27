// Training-only adapter to Swynfel/ceramic. The library owns transitions and scoring.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <unordered_set>
#include "game/game.hpp"
namespace py = pybind11;
using namespace pybind11::literals;

static std::shared_ptr<Rules> configuration(int n) {
    if (n < 2 || n > 4) throw std::invalid_argument("expected 2-4 seats");
    auto r = std::make_shared<Rules>();
    r->player_count = n;
    r->line_bonus = 2;
    r->column_bonus = 7;
    r->type_bonus = 10;
    return r;
}

class Episode {
    Game game;
    int n;
    bool done = false;
    int rounds = 1;
    int recycled = 0, absent = 0, partial = 0;
    void deal() {
        auto &s = game.get_state();
        int demand = s.get_rules()->factory_count() * s.get_rules()->factory_tiles;
        int bag = s.get_bag().total(), lid = s.get_bin().total();
        if (bag+lid == 0) throw std::runtime_error("no legal decision: empty supply");
        recycled += (bag < demand && lid > 0);
        partial += (bag + lid < demand);
        absent += s.is_running_out_of_tiles();
        game.start_round();
        if (s.get_bag().total()+s.get_bin().total() != std::max(0, bag+lid-demand))
            throw std::runtime_error("incorrect supply after refill");
    }
    void check() const {
        auto counts = game.get_state().get_total_tiles().get_quantities();
        for (int count : counts)
            if (count != 20) throw std::runtime_error("Ceramic tile conservation failed");
    }
public:
    Episode(int seats, int seed) : game(configuration(seats), seed), n(seats) {
        deal();
        check();
    }
    int actor() const { return game.get_state().get_current_player(); }
    int round_number() const { return rounds; }
    std::array<int,3> counters() const { return {recycled, absent, partial}; }
    const State& position() const {
        if (done) throw std::logic_error("episode ended");
        return game.get_state();
    }
    static void encode_position(const State &s, float *x, bool *m) {
        const int n = s.get_rules()->player_count;
        std::fill_n(x, 280, 0.f);
        auto encode = [](float *out, const Tiles &tiles, float norm) {
            for (int i=0;i<5;i++) out[i]=tiles.get_quantities()[i]/norm;
        };
        encode(x, s.get_center().tiles, 4.f);
        for (int i=1; i<=s.get_rules()->factory_count(); i++)
            encode(x+5*i, s.get_factory(i).tiles, 4.f);
        encode(x+50, s.get_bag(), 20.f);
        encode(x+55, s.get_bin(), 20.f);
        x[60]=s.get_center().first_token;
        x[61+n-2]=1.f;
        // All player fields in acting seat order, including subsequent seats.
        for (int k=0;k<n;k++) {
            auto &p = s.get_panel((s.get_current_player()+k)%n);
            float *row=x+64+k*54;
            auto wall=p.get_wall().get_placed();
            std::copy(wall.begin(),wall.end(),row);
            for (int i=1;i<=5;i++)
                encode(row+25+5*(i-1), p.get_pyramid().get_line(i),5.f);
            row[50]=p.get_score()/100.f;
            row[51]=p.get_floor()/7.f;
            row[52]=p.get_first_token();
            row[53]=1.f;
        }
        std::fill_n(m,300,false);
        auto actions=Game::all_legal(s);
        if (actions.empty()) throw std::runtime_error("empty decision");
        for (auto a: actions) m[30*a.pick + 6*int(a.color) + a.place]=true;
    }
    py::tuple observation() const {
        py::array_t<float> features(280);
        py::array_t<bool> legal(300);
        encode_position(position(),features.mutable_data(),legal.mutable_data());
        return py::make_tuple(features, legal);
    }
    bool step(int id) {
        if (done || id<0 || id>=300) throw std::invalid_argument("invalid step");
        Action a{ushort(id/30), Tile(ushort(id/6%5)), ushort(id%6)};
        if (!game.legal(a)) throw std::invalid_argument("illegal action");
        game.apply(a);
        game.next_player();
        if (game.get_state().is_round_finished()) {
            game.end_round();
            done=game.get_state().is_game_finished();
            if (done) game.score_final();
            else {
                if (++rounds>100) throw std::runtime_error("round cap exceeded");
                deal();
            }
            check();
        }
        return done;
    }
    py::list result() const {
        if (!done) throw std::logic_error("unfinished episode");
        py::list out;
        for (int k=0;k<n;k++) {
            auto &p=game.get_state().get_panel(k);
            out.append(py::make_tuple(p.get_score(),p.get_wall().completed_line_count()));
        }
        return out;
    }
};

#ifdef AZ22_ENDGAME
#include "endgame22.hpp"
#else
// Tiny fixtures exercise the library's own refill path without simulating a
// complete match or exposing an API that can alter a live training episode.
static void supply_checks() {
    for (int n : {2,3,4}) {
        auto r = configuration(n);
        int demand = r->factory_count()*4;
        for (int bag : {0,1,2,3,4,6,8,12,20}) {
            for (int lid : {0,1,2,3,4,7,12,20}) {
                if (bag + lid == 0) continue;
                Game g(r, 123);
                State probe(r);
                probe.get_bag_mut() = Tiles(Tile(0), bag);
                probe.get_bin_mut() = Tiles(Tile(1), lid);
                g.override_state(probe);
                auto &s = g.get_state();
                if (s.is_game_finished()) throw std::runtime_error("missing colour ended episode");
                g.start_round();
                for (int i=0; i<r->factory_count(); ++i) {
                    auto qty = s.get_factory(i+1).tiles.get_quantities();
                    int original = std::clamp(bag - i*4, 0, 4);
                    int total = std::clamp(bag+lid - i*4, 0, 4);
                    if (qty[0]!=original || qty[1]!=total-original)
                        throw std::runtime_error("refill order, carry-over or partial supply");
                }
                if (s.get_bin().total() != (bag >= demand ? lid : 0) ||
                    s.get_bag().total() != (bag >= demand ? bag-demand : std::max(0, bag+lid-demand)))
                    throw std::runtime_error("unexpected bag or lid contents");
                if (Game::all_legal(s).empty()) throw std::runtime_error("partial supply not playable");
            }
        }
        State finish(r);
        finish.reset();
        auto &w = finish.get_panel_mut(0).get_wall_mut();
        for (int i=1; i<=5; ++i) w.place_at(1,i);
        if (finish.is_game_finished() || w.final_score_bonus()!=7)
            throw std::runtime_error("column is not terminal");
        for (int i=2; i<=5; ++i) w.place_at(i,1);
        if (!finish.is_game_finished() || w.final_score_bonus()!=9)
            throw std::runtime_error("completed row not terminal");
        int cumulative[] = {0,1,2,4,6,8,11,14};
        for (int i=0; i<=7; ++i)
            if (r->penalty_for_floor(i)!=cumulative[i]) throw std::runtime_error("floor schedule");
    }
}

#include "search.hpp"

PYBIND11_MODULE(ceramic_rl,m) {
    m.def("_supply_checks", &supply_checks);
    m.attr("format")="ceramic-09033bf7-v3";
    // Check the training reward at import, including separated groups in both axes.
    for (int n : {2,3,4}) {
        auto r = configuration(n);
        Wall w(r);
        w.place_at(1,3);
        w.place_at(3,1);
        if (w.place_at(3,3) != 1 || w.place_at(2,3) != 3 ||
            w.place_at(3,2) != 3 || w.place_at(2,2) != 4)
            throw std::runtime_error("training score regression");
    }
    py::class_<Episode>(m,"Episode")
        .def(py::init<int,int>(), "seats"_a, "seed"_a)
        .def_property_readonly("actor",&Episode::actor)
        .def_property_readonly("round_number",&Episode::round_number)
        .def_property_readonly("counters",&Episode::counters)
        .def("observation",&Episode::observation)
        .def("step",&Episode::step)
        .def("result",&Episode::result);
    azsearch::bind(m);
}
#endif
