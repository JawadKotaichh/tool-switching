#pragma once
// Direct and matched C-B&B stages for the R5/R8 protocol. All search, pruning and
// preprocessing code comes from the canonical router through its instrumented copy.
#define main ssp_canonical_router_main
#include "instrumented/main.cpp"
#undef main

namespace ssp_r2_r5_r8 {
using namespace ssp_router;

struct Budget {
    double preprocess = 0., final = 0.;
    std::size_t memo = 0;
};

// Each stage is flushed as it begins and ends, so a killed run can still be classified.
inline void mark(const char* event, Clock::time_point began, J value = J::object()) {
    value["native_elapsed_seconds"] = seconds_json(elapsed(began));
    emit(std::move(value), event);
}

inline std::string choose_route(const J& policy, int upper, int m, int c) {
    if (policy.type == J::Number) return threshold_route(upper, m, c, policy.i());
    const auto name = policy.s();
    if (name == "always_pi") return "PI";
    if (name == "always_pe") return "PE";
    throw std::invalid_argument("Unknown routing threshold");
}

inline J limit_status(const std::string& reason) {
    return J::object({{"status", reason == "TIME_LIMIT" || reason == "MEMORY_LIMIT" ? reason : "ERROR"},
                      {"termination_reason", reason}});
}

inline J preprocess_stage(const J& request, const Instance& original, const Budget& budget,
                          Clock::time_point began) {
    mark("preprocess_begin", began);
    const auto origin = Clock::now();
    J result;
    try {
        result = preprocess(request, original, origin, budget.preprocess, budget.memo, true);
        if (result.at("status").s() == "ERROR" && !result.o.count("termination_reason")) {
            for (const auto& [name, stage] : result.at("stages").o)
                if (stage.at("status").s() == "ERROR") result["termination_reason"] = stage.at("termination_reason");
        }
        if (result.at("status").s() == "PREPROCESS_COMPLETE" && result.at("UB").type == J::Null) {
            result["status"] = "ERROR";
            result["termination_reason"] = "NO_VERIFIED_PREPROCESS_INCUMBENT";
        }
        if (result.at("status").s() == "ERROR" && result.o.count("termination_reason") &&
            result.at("termination_reason").s() == "MEMORY_LIMIT") result["status"] = "MEMORY_LIMIT";
    } catch (const Limit& error) {
        result = limit_status(error.what());
    } catch (const std::bad_alloc&) {
        result = limit_status("MEMORY_LIMIT");
    }
    result["stage_seconds"] = seconds_json(elapsed(origin));
    mark("preprocess_end", began, result);
    return result;
}

// The request already names the algorithm, the snapshot and, for learned PI only, the model.
inline J final_stage(J request, const Instance& original, const Budget& budget, Clock::time_point began) {
    const bool learned = request.o.count("model_path") || request.o.count("branching_policy");
    if (learned && request.at("algorithm").s() != "PI")
        throw std::invalid_argument("Only final PI may use a learned model");
    request["strict_learned"] = true;
    mark("final_begin", began, J::object({{"algorithm", request.at("algorithm")}, {"learned", learned}}));
    const auto origin = Clock::now();
    J result;
    try {
        result = solve(request, original, origin, budget.final, budget.memo);
        if (result.at("status").s() == "ERROR" && result.at("termination_reason").s() == "MEMORY_LIMIT")
            result["status"] = "MEMORY_LIMIT";
    } catch (const Limit& error) {
        result = limit_status(error.what());
    } catch (const std::bad_alloc&) {
        result = limit_status("MEMORY_LIMIT");
    }
    result["stage_seconds"] = seconds_json(elapsed(origin));
    mark("final_end", began, result);
    return result;
}

inline std::string direct(J request, const Instance& original, const Budget& budget, Clock::time_point began) {
    const auto prep = preprocess_stage(request, original, budget, began);
    if (prep.at("status").s() != "PREPROCESS_COMPLETE") return prep.at("status").s();
    const auto routing = Clock::now();
    const auto route = choose_route(request.at("threshold"), prep.at("UB").i(), original.m, original.c);
    request["algorithm"] = route;
    request["snapshot"] = J::object({{"status", "ROUTE_ELIGIBLE"}, {"LB", prep.at("LB")}, {"UB", prep.at("UB")},
                                     {"witness", prep.at("witness")}, {"sha256", "native-direct"}});
    if (route == "PE") {
        request.o.erase("model_path");
        request.o.erase("branching_policy");
    }
    mark("route", began, J::object({{"route", route}, {"routing_seconds", seconds_json(elapsed(routing))}}));
    return final_stage(std::move(request), original, budget, began).at("status").s();
}
} // namespace ssp_r2_r5_r8
