#include "pipeline.hpp"

using namespace ssp_r2_r5_r8;

namespace {
void require(bool condition, const char* description) {
    if (!condition) throw std::logic_error(description);
}

struct Capture {
    std::ostringstream text;
    std::streambuf* previous = std::cout.rdbuf(text.rdbuf());
    ~Capture() { std::cout.rdbuf(previous); }
    std::vector<J> events() const {
        std::istringstream input(text.str());
        std::vector<J> result;
        for (std::string line; std::getline(input, line);) result.push_back(diagnostic_json::parse(line));
        return result;
    }
};

J base_request(const char* t_max) {
    return diagnostic_json::parse(std::string("{\"t_max\":") + t_max + ",\"final_cap\":2,"
        "\"hgs\":{\"seed\":42,\"population\":20,\"offspring_batch\":40,\"elite\":10,\"closest\":3,\"no_improvement\":0}}");
}
}

int main() {
    try {
        // m - c = 3, so an upper bound of 7 has gap 4 and 8 has gap 5.
        require(choose_route(J(4), 7, 8, 5) == "PE" && choose_route(J(4), 8, 8, 5) == "PI", "Gap 4/5 boundary");
        require(choose_route(J(0), 1, 8, 5) == "PE" && choose_route(J(0), 3, 8, 5) == "PE" &&
                choose_route(J(0), 4, 8, 5) == "PI", "Negative and zero gaps");
        require(choose_route(J("always_pi"), 0, 8, 5) == "PI" && choose_route(J("always_pe"), 99, 8, 5) == "PE",
                "Literal endpoints");
        bool rejected = false;
        try { choose_route(J("sometimes"), 1, 8, 5); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Unknown threshold accepted");

        const Instance easy{2, 2, 1, {{1, 0}, {0, 1}}};
        Budget budget{2., 2., 10000};
        {
            Capture capture;
            auto request = base_request("0.5");
            request["threshold"] = 4;
            require(direct(request, easy, budget, Clock::now()) == "PREPROCESS_PROVEN", "Easy fixture not proven");
            const auto events = capture.events();
            require(events.front().at("event").s() == "preprocess_begin" &&
                    events.back().at("event").s() == "preprocess_end", "A preprocessing proof must skip routing");
        }
        {
            Capture capture;
            const auto expired = preprocess_stage(base_request("0.5"), easy, Budget{1e-9, 1., 10000}, Clock::now());
            require(expired.at("status").s() == "TIME_LIMIT", "Expired preprocessing must time out");
            require(capture.events().size() == 2, "A timed-out stage needs both events");
        }

        // Section 6.3 counterexample with a deliberately weak incumbent.
        const Instance hard{5, 4, 3, {{0, 1, 1, 0}, {1, 0, 1, 0}, {1, 1, 0, 0}, {0, 0, 1, 1}, {1, 0, 0, 1}}};
        const Model model(hard);
        P order{0, 1, 2, 3, 4}, worst = order;
        int optimum = model.ktns(order).first, upper = optimum;
        do {
            const int value = model.ktns(order).first;
            optimum = std::min(optimum, value);
            if (value > upper) { upper = value; worst = order; }
        } while (std::next_permutation(order.begin(), order.end()));
        Engine bounds(hard);
        const int lower = bounds.l3({});
        require(lower <= optimum && optimum < upper, "Fixture must leave work for the final search");
        const auto snapshot = J::object({{"status", "ROUTE_ELIGIBLE"}, {"LB", lower}, {"UB", upper},
                                         {"witness", ints(worst)}, {"sha256", "fixture"}});
        for (const char* algorithm : {"PI", "PE"}) {
            Capture capture;
            auto request = base_request("0.001");
            request["algorithm"] = algorithm;
            request["snapshot"] = snapshot;
            const auto mine = final_stage(request, hard, budget, Clock::now());
            const auto canonical = solve(request, hard, Clock::now(), 2., 10000);
            require(mine.at("status").s() == "PROVEN" && mine.at("optimal_objective").i() == optimum,
                    "Final stage differs from exhaustive search");
            for (const char* field : {"UB", "valid_LB", "witness", "nodes", "optimal_objective"})
                require(mine.at(field).dump() == canonical.at(field).dump(), "Final stage changed the search");
            require(!mine.o.count("branching_policy"), "A classical arm loaded a model");
            const auto late = final_stage(request, hard, Budget{0., 1e-9, 10000}, Clock::now());
            require(late.at("status").s() == "TIME_LIMIT", "Expired final search must time out");
            const auto small = final_stage(request, hard, Budget{0., 2., 1}, Clock::now());
            require(small.at("status").s() == "PROVEN" || small.at("status").s() == "MEMORY_LIMIT",
                    "The memo limit must not become an unexplained error");
            rejected = false;
            request["branching_policy"] = "mlp";
            request["model_path"] = "missing-model";
            try { final_stage(request, hard, budget, Clock::now()); } catch (const std::exception&) { rejected = true; }
            require(rejected, "A missing model must stop the run, not fall back");
        }
        // Direct and matched runs must agree from the same preprocessing result. This fixture has root
        // bound 2 and optimum 3, so a very short stage can leave work for the final search. The exact
        // stage length that does so depends on the machine, so several are tried.
        const Instance gap{5, 5, 3, {{1, 1, 0, 0, 1}, {1, 0, 0, 1, 0}, {0, 0, 1, 1, 1}, {1, 1, 0, 1, 0}, {1, 0, 0, 0, 1}}};
        int compared = 0;
        double stage = 0.000002;
        for (int attempt = 0; attempt < 240 && compared < 4; ++attempt, stage = stage > 0.001 ? 0.000002 : stage * 1.11) {
            const auto t_max = seconds_json(stage).dump();
            for (const char* policy : {"always_pi", "always_pe"}) {
                Capture capture;
                auto request = base_request(t_max.c_str());
                request["threshold"] = policy;
                const auto status = direct(request, gap, budget, Clock::now());
                const auto events = capture.events();
                const auto find = [&](const char* name) {
                    return std::find_if(events.begin(), events.end(), [&](const J& e) { return e.at("event").s() == name; });
                };
                const auto prep = find("preprocess_end"), final = find("final_end");
                if (final == events.end()) continue;
                require(status == "PROVEN", "Direct run did not finish the fixture");
                request["algorithm"] = find("route")->at("route");
                request["snapshot"] = J::object({{"status", "ROUTE_ELIGIBLE"}, {"LB", prep->at("LB")},
                    {"UB", prep->at("UB")}, {"witness", prep->at("witness")}, {"sha256", "native-direct"}});
                const auto matched = final_stage(request, gap, budget, Clock::now());
                for (const char* field : {"UB", "valid_LB", "witness", "nodes", "optimal_objective", "initial_UB"})
                    require(matched.at(field).dump() == final->at(field).dump(), "Direct and matched runs differ");
                ++compared;
            }
        }
        std::cout << "Direct and matched comparisons: " << compared << (compared ? "" : " (not exercised)") << '\n';
        std::cout << "R2/R5/R8 native pipeline checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
