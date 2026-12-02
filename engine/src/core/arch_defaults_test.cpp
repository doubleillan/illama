// src/core/arch_defaults_test.cpp - the per-architecture default table (no GPU needed).
#include "illama/core/arch_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    using namespace illama::core;
    unset("ILLAMA_GFX1151_DEFAULTS");
    // other architectures (and CUDA, which passes an empty name): nothing
    CHECK(arch_default_env("gfx1100").empty());
    CHECK(arch_default_env("gfx1150").empty());
    CHECK(arch_default_env("gfx1152").empty());
    CHECK(arch_default_env("gfx11510").empty());   // not a prefix match
    CHECK(arch_default_env("").empty());
    CHECK(arch_default_env(nullptr).empty());
    // gfx1151, plain and with its feature suffix: the table, and no bit-changing switch in it
    for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() >= 10);
        for (const auto& kv : t) {
            CHECK(kv.first.rfind("ILLAMA_", 0) == 0);
            for (const char* bits : {"ILLAMA_PF_GEMM", "ILLAMA_PF_FUSED", "ILLAMA_HC_UPMIX", "ILLAMA_PA_FAST", "ILLAMA_HIP_WMMA",
                                     "ILLAMA_SELECT_WMMA", "ILLAMA_HC_Q8", "ILLAMA_PF_HCDOWN", "ILLAMA_WMMA_GEMM"})
                CHECK(kv.first != bits);
        }
    }
    // gfx12: the five prompt switches only, no decode switch, no bit-changing one
    unset("ILLAMA_GFX12_DEFAULTS");
    for (const char* a : {"gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() == 5);
        for (const auto& kv : t) CHECK(kv.first != "ILLAMA_HCD_EXACT");
        for (const auto& kv : t) {
            CHECK(kv.first != "ILLAMA_Q8_PACKED" && kv.first != "ILLAMA_SH_STREAM" && kv.first != "ILLAMA_PF_GEMM" &&
                  kv.first != "ILLAMA_PF_FUSED");
        }
    }
    CHECK(arch_default_env("gfx12010").empty());
    put("ILLAMA_GFX12_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1201").empty());
    unset("ILLAMA_GFX12_DEFAULTS");
    // a user's setting wins, whatever it is; the rest are set
    put("ILLAMA_TSUM", "0");
    unset("ILLAMA_QFUSE");
    const auto set = apply_arch_defaults("gfx1151");
    CHECK(std::getenv("ILLAMA_TSUM") != nullptr && std::string(std::getenv("ILLAMA_TSUM")) == "0");
    CHECK(std::getenv("ILLAMA_QFUSE") != nullptr && std::string(std::getenv("ILLAMA_QFUSE")) == "1");
    for (const auto& n : set) CHECK(n != "ILLAMA_TSUM");
    // the opt-out
    put("ILLAMA_GFX1151_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1151").empty());
    CHECK(apply_arch_defaults("gfx1151").empty());
    std::printf(fails ? "arch_defaults_test: %d FAILED\n" : "arch_defaults_test: OK\n", fails);
    return fails ? 1 : 0;
}
