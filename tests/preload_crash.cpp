// forced crash: ggml_abort prints the backtrace through gdb (the way llama.cpp does for a real crash), then aborts
#include "ggml.h"
#include "ggml-backend.h"
int main() { ggml_backend_dev_count(); ggml_abort("forced.c", 1, "forced crash for the PLUGIN-1455 test"); return 0; }
