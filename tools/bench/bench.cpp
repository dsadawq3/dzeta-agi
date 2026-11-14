// Reference benchmark: load a model, then time forward() per token.
// Build (MinGW):
//   g++ -std=c++20 -O3 -march=native -DDZETA_NATIVE_SIMD=1 -pthread -static \
//       -I<repo>/src -I<repo>/src/dzeta bench.cpp -o bench.exe
#include "token_field.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: bench <model> <prompt> <tokens>\n");
        return 1;
    }
    const std::string model = argv[1];
    const std::string prompt = argv[2];
    const std::size_t tokens = static_cast<std::size_t>(std::stoull(argv[3]));

    const auto load_start = std::chrono::steady_clock::now();
    dzeta::OscillatorField field(128, 16, 1);
    field.load_model(model);
    field.set_parallel_min_dimensions(1);
    if (argc > 5) field.set_thread_count(static_cast<std::size_t>(std::stoull(argv[5])));
    field.set_generation_temperature(argc > 4 ? std::stold(argv[4]) : 0.30L);
    const auto load_end = std::chrono::steady_clock::now();

    const auto run_start = std::chrono::steady_clock::now();
    const std::string output = field.forward(prompt, tokens);
    const auto run_end = std::chrono::steady_clock::now();

    const auto load_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(load_end - load_start).count();
    const auto run_us =
        std::chrono::duration_cast<std::chrono::microseconds>(run_end - run_start).count();
    std::printf("load_ms=%lld\n", static_cast<long long>(load_ms));
    std::printf("tokens=%zu\n", tokens);
    std::printf("total_ms=%.3f\n", static_cast<double>(run_us) / 1000.0);
    if (tokens > 0) {
        std::printf("ms_per_token=%.3f\n", static_cast<double>(run_us) / 1000.0 / static_cast<double>(tokens));
    }
    std::printf("threads=%zu dim=%zu oscs=%zu\n",
                field.thread_count(), field.dimensions(), field.size());
    std::printf("output=%s\n", output.c_str());
    return 0;
}
