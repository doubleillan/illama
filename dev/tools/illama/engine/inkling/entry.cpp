#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

int llama_server(int argc, char ** argv);
int illama_vision_main(int argc, char ** argv);

// Managers started before Inkling support label the selected sidecar "draft-mtp".
// Consult the sidecar itself before translating that legacy request.
static void translate_legacy_dspark(std::vector<std::string> & args) {
    auto types = std::find(args.begin(), args.end(), "--spec-type");
    auto draft = std::find(args.begin(), args.end(), "--model-draft");
    if (types == args.end() || ++types == args.end() || types->find("draft-mtp") == std::string::npos ||
        draft == args.end() || ++draft == args.end()) return;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(draft->c_str(), {true, nullptr}), gguf_free);
    if (!header || gguf_find_key(header.get(), "dflash.dspark.markov_rank") < 0) return;

    std::istringstream input(*types);
    std::string name, result;
    bool translated = false;
    while (std::getline(input, name, ',')) {
        if (name == "draft-mtp") {
            name = "draft-dspark";
            translated = true;
        }
        if (!result.empty()) result += ',';
        result += name;
    }
    if (translated) {
        *types = result;
        if (std::find(args.begin(), args.end(), "--spec-draft-p-min") == args.end()) {
            args.insert(args.end(), {"--spec-draft-p-min", "0"});
        }
    }
}

// Only these C entry points cross the module boundary. Both GGML versions
// keep ownership of their own models, contexts, CUDA graphs, and allocations.
extern "C" __declspec(dllexport) int illama_inkling_serve_v1(int argc, char ** argv) {
    try {
        std::vector<std::string> args(argv, argv + argc);
        translate_legacy_dspark(args);
        std::vector<char *> pointers;
        for (auto & arg : args) pointers.push_back(arg.data());
        pointers.push_back(nullptr);
        return llama_server(static_cast<int>(args.size()), pointers.data());
    } catch (const std::exception & error) {
        std::fprintf(stderr, "illama Inkling server: %s\n", error.what());
        return 1;
    }
}

extern "C" __declspec(dllexport) int illama_inkling_vision_v1(int argc, char ** argv) {
    try {
        return illama_vision_main(argc, argv);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "illama Inkling vision: %s\n", error.what());
        return 1;
    }
}
