// Unified illama engine entrypoint.
// Dispatches:
//   illama stage ...  : unified distributed / local layer-stage runner (illama_stage.hpp)
//   illama serve ...  : OpenAI-compatible HTTP server (all GGUF architectures)
//   illama slice ...  : slice a GGUF model to a layer range for distributed stages
//   illama native|illama ... : native expert/PLE generation driver
#include "illama_stage.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#ifdef ILLAMA_WITH_LLAMA
int llama_server(int argc, char ** argv);
int illama_vision_main(int argc, char ** argv);
namespace illama::stage {
int slice_main(int argc, char ** argv);
void serve_stage_options(std::vector<char *> & args);
void register_serve_moe_hooks();
}
#endif
#ifdef ILLAMA_WITH_NATIVE
int illama_native_main(int argc, char ** argv);
#endif

int main(int argc, char ** argv) {
    std::set_terminate([] {
        if (auto e = std::current_exception()) {
            try { std::rethrow_exception(e); }
            catch (const std::exception & ex) { std::fprintf(stderr, "illama: terminate: %s\n", ex.what()); }
            catch (...) { std::fprintf(stderr, "illama: terminate: unknown exception\n"); }
        } else {
            std::fprintf(stderr, "illama: terminate without an active exception\n");
        }
        std::fflush(stderr);
        std::abort();
    });

    if (argc > 1 && std::string(argv[1]) == "stage") {
        return illama::stage::stage_main(argc - 1, argv + 1);
    }
#ifdef ILLAMA_WITH_NATIVE
    if (argc > 1 && (std::string(argv[1]) == "native" || std::string(argv[1]) == "illama")) {
        return illama_native_main(argc - 1, argv + 1);
    }
#endif
#ifdef ILLAMA_WITH_LLAMA
    if (argc > 1 && std::string(argv[1]) == "vision") {
        return illama_vision_main(argc - 1, argv + 1);
    }
    if (argc > 1 && std::string(argv[1]) == "slice") {
        return illama::stage::slice_main(argc - 1, argv + 1);
    }
    if (argc > 1 && std::string(argv[1]) == "serve") {
        // This build's ggml has no OpenMP, so ggml's CPU threadpool defaults to spinning
        // at --poll 50. Default to sleeping waits (--poll 0) unless explicitly overridden.
        std::vector<char *> args(argv + 1, argv + argc);
        args[0] = argv[0];
        try { illama::stage::serve_stage_options(args); }
        catch (const std::exception & e) { std::fprintf(stderr, "serve: %s\n", e.what()); return 2; }
        static char poll[] = "--poll", poll_batch[] = "--poll-batch", zero[] = "0";
        auto given = [&](const char * flag) {
            return std::any_of(args.begin(), args.end(), [&](char * a) { return std::strcmp(a, flag) == 0; });
        };
        if (!given(poll)) { args.push_back(poll); args.push_back(zero); }
        if (!given(poll_batch)) { args.push_back(poll_batch); args.push_back(zero); }
        args.push_back(nullptr);
        illama::stage::register_serve_moe_hooks();
        return llama_server((int) args.size() - 1, args.data());
    }
#endif
    std::fprintf(stderr, "usage: illama <stage|serve|slice|native|vision> [options]\n");
    return 2;
}
