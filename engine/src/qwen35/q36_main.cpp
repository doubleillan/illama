// src/qwen35/q36_main.cpp - illama-q36: the Qwen3.6 engine path on its own (the same entry point `illama` switches
// to for a qwen35moe model).
#include "illama/qwen35/engine.hpp"

int main(int argc, char** argv) { return illama::qwen35::run(argc, argv); }
