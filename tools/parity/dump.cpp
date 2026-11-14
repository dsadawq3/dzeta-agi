// Reference-side dumper for the DZETA cross-language parity harness.
//
// Emits a small, fully deterministic text dump of an OscillatorField so the
// Rust port can be diffed against the C++ original. Output format is fixed by
// run_parity.sh; do not reorder or re-word lines without updating it, and do
// not add timings, pointers, addresses or locale-dependent formatting.
//
// Build (see build.sh):
//   g++ -std=c++20 -O2 -pthread -I<repo>/src -I<repo>/src/dzeta dump.cpp -o dump.exe
//
// Numerics note: token_field.h maps dz_real to `double` by default. Build this
// dumper WITHOUT -DDZETA_REAL so the reference arithmetic matches the port's
// f64. Overriding it to `long double` deliberately changes results (x87 80-bit)
// and is only useful for studying ULP drift, not for parity.

#include "token_field.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

// Fixed corpus. Six short ASCII lines; kept identical on the Rust side.
constexpr const char* kCorpus[] = {
    "red apple grows sweet fruit beside a warm kitchen",
    "blue ocean waves carry a small boat home",
    "green forest moss hides a quiet path",
    "silver robot learns safe local tools",
    "dark storm clouds gather above the hills",
    "quiet river carries stones to the sea",
};
constexpr std::size_t kCorpusLines = sizeof(kCorpus) / sizeof(kCorpus[0]);

constexpr const char* kPrompts[] = {
    "red apple",
    "silver robot",
    "blue ocean waves",
};
constexpr std::size_t kPromptCount = sizeof(kPrompts) / sizeof(kPrompts[0]);

constexpr std::size_t kSummaryRows = 24;
constexpr std::size_t kLinkRows = 8;
constexpr std::size_t kForwardTokens = 12;

// One decimal field, C printf "%.17g" semantics, locale-independent.
std::string num(dzeta::dz_real value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::defaultfloat << value;
    std::string text = out.str();
    if (text.empty()) return "0";
    return text;
}

// Newlines, pipes and backslashes would break the line-oriented format.
// Everything else printable is emitted verbatim so token text stays readable.
std::string escape_token(const std::string& token) {
    std::string out;
    out.reserve(token.size() + 4);
    for (unsigned char c : token) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '|') {
            out += "\\p";
        } else if (c < 0x20 || c == 0x7f) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\x%02x", static_cast<unsigned>(c));
            out += buffer;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string join_tokens(const std::string& text) {
    const auto tokens = dzeta::tokenize_code(text, 0);
    std::string out;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (i != 0) out.push_back(' ');
        out += escape_token(tokens[i]);
    }
    return out;
}

// The model path must never leak into the output (it is machine-specific).
std::filesystem::path temp_model_path() {
    std::error_code ec;
    std::filesystem::path directory = std::filesystem::temp_directory_path(ec);
    if (ec || directory.empty()) {
        directory = std::filesystem::current_path(ec);
    }
    std::filesystem::path path = directory / "dzeta_parity_dump_model.bin";
    std::filesystem::remove(path, ec);
    return path;
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cout.imbue(std::locale::classic());
    std::cerr.imbue(std::locale::classic());

    try {
        dzeta::OscillatorField field(512, 192, 777);
        field.set_thread_count(1);
        field.set_parallel_min_dimensions(1);
        field.set_generation_temperature(dzeta::dz_real(0.30));

        // Three learning passes over the same fixed corpus, always this order.
        for (int pass = 1; pass <= 3; ++pass) {
            for (std::size_t line = 0; line < kCorpusLines; ++line) {
                field.learn(kCorpus[line]);
            }
            std::cout << "pass " << pass
                      << " obs " << field.observation_count()
                      << " contrastive " << field.contrastive_update_count()
                      << " loss " << num(field.mean_loss())
                      << '\n';
        }

        std::cout << "tokens " << field.size() << ' ' << field.observation_count() << '\n';

        const auto summaries = field.token_summaries(0);
        const std::size_t summary_rows =
            summaries.size() < kSummaryRows ? summaries.size() : kSummaryRows;
        for (std::size_t i = 0; i < summary_rows; ++i) {
            const auto& row = summaries[i];
            std::cout << "summary|" << escape_token(row.token)
                      << '|' << row.observations
                      << '|' << row.prototypes
                      << '|' << num(row.strength)
                      << '|' << num(row.error_ema)
                      << '\n';
        }

        const auto links = field.nearest_token_links("red", kLinkRows);
        for (const auto& link : links) {
            std::cout << "links|red|" << escape_token(link.token)
                      << '|' << num(link.association_score)
                      << '|' << num(link.next_similarity)
                      << '|' << num(link.context_similarity)
                      << '|' << num(link.transition_similarity)
                      << '|' << num(link.padic_similarity)
                      << '\n';
        }

        // forward() is stateful (it rolls its own working memory back), so the
        // prompts must be issued in exactly this order on both sides.
        for (std::size_t i = 0; i < kPromptCount; ++i) {
            std::string produced;
            try {
                produced = field.forward(kPrompts[i], kForwardTokens);
            } catch (const std::exception& error) {
                std::cerr << "forward failed for prompt " << kPrompts[i] << ": " << error.what() << '\n';
                return 2;
            }
            std::cout << "forward|" << kPrompts[i] << '|' << join_tokens(produced) << '\n';
        }

        const std::filesystem::path model_path = temp_model_path();
        field.save_model(model_path.string(), false);
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(model_path, ec);
        if (ec) {
            std::cerr << "model written but size is unreadable: " << ec.message() << '\n';
            return 3;
        }
        std::cout << "saved_bytes " << bytes << '\n';
        std::filesystem::remove(model_path, ec);

        std::cout.flush();
        if (!std::cout) {
            std::cerr << "stdout write failed\n";
            return 4;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "parity dump failed: " << error.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "parity dump failed: unknown exception\n";
        return 1;
    }
}
