#include "pipeline.hpp"

// One process, one request: a direct run, a preprocessing run or one matched final arm.
int main() {
    using namespace ssp_r2_r5_r8;
    const auto began = Clock::now();
    J last = J::object();
    int code = 0;
    try {
#ifdef __linux__
        const auto parent = getppid();
        if (parent == 1 || prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent)
            throw std::runtime_error("Cannot bind worker lifetime to its controller");
#endif
        std::string line;
        std::getline(std::cin, line);
        const auto request = diagnostic_json::parse(line);
        const auto memory = request.at("memory_bytes").u();
        const auto memo = request.at("memo_limit").u();
        if (!memory || !memo || memo > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("Invalid worker resource limits");
#ifndef _WIN32
        const auto bytes = static_cast<rlim_t>(memory);
        const rlimit limits{bytes, bytes};
        if (static_cast<U64>(bytes) != memory || setrlimit(RLIMIT_AS, &limits) != 0)
            throw std::runtime_error("Cannot set the worker memory limit");
#endif
        const auto original = instance(request.at("instance"));
        mark("accepted", began, J::object({{"memory_bytes", memory}, {"memo_limit", memo}}));
        Budget budget;
        budget.memo = memo;
        const auto mode = request.at("mode").s();
        if (mode != "solve") budget.preprocess = cap(request, "native_preprocess_seconds");
        if (mode != "preprocess") budget.final = cap(request, "native_final_seconds");
        std::string status;
        if (mode == "direct") status = direct(request, original, budget, began);
        else if (mode == "preprocess") status = preprocess_stage(request, original, budget, began).at("status").s();
        else if (mode == "solve") status = final_stage(request, original, budget, began).at("status").s();
        else throw std::invalid_argument("Unknown worker mode");
        last["status"] = status;
    } catch (const std::bad_alloc&) {
        last = limit_status("MEMORY_LIMIT");
    } catch (const std::exception& error) {
        last = J::object({{"status", "ERROR"}, {"termination_reason", error.what()}});
        code = 2;
    }
    mark("result", began, last);
    return code;
}
