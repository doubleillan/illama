#pragma once
#include <string_view>
namespace illama::moe {
inline int expert_policy_value(std::string_view value) {
    if (value == "auto") return 0;
    if (value == "frequency") return 1;
    if (value == "lru") return 2;
    if (value == "fixed") return 3;
    return -1;
}
}
