// The stand-alone stage runner (the protocol tests build it without CUDA or weights); illama.exe runs the same code
// as `illama stage ...`.
#include "illama_stage.hpp"

int main(int argc, char ** argv) { return illama::stage::stage_main(argc, argv); }
