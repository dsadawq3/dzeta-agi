# DZETA cross-language parity harness

Reference-side dumper for the C++ original (`dzeta-agi`, header-only, namespace
`dzeta`, class `OscillatorField`) plus a comparison runner against the Rust port
(`dzeta-agi-rs`).

Nothing here is part of either build. The C++ tree and the Rust sources are
read-only for this harness: it compiles one translation unit against the C++
headers and invokes the Rust CLI as a black box.

```
tools/parity/
  dump.cpp         deterministic reference dump (self-contained, no JSON)
  build.sh         g++ -> dump.exe
  run_parity.sh    run both sides, compare, print PASS/FAIL/SKIP
  .tmp/            scratch output (cpp.txt, rust.txt, parity.diff)
```

## Build the reference

```sh
./tools/parity/build.sh
# equivalently, from tools/parity:
g++ -std=c++20 -O2 -pthread -static \
    -I"C:/Users/PC MOD/Desktop/dzeta_work/dzeta-agi/src" \
    -I"C:/Users/PC MOD/Desktop/dzeta_work/dzeta-agi/src/dzeta" \
    dump.cpp -o dump.exe
```

`DZETA_CPP_ROOT` overrides the checkout location, `CXX` the compiler.

Do **not** add `-DDZETA_REAL="long double"` and do **not** add `-ffast-math`.
The header's default is `dz_real == double`, which is the parity baseline
against the port's `f64`; `long double` switches the accumulators to x87 80-bit,
and `-ffast-math` lets the compiler reassociate them. Either one moves the
reference numbers away from the port on purpose.

`-static` is required on this machine, not a style choice: Git for Windows puts
`/mingw64/bin` ahead of `C:\tools\mingw64\bin`, so `libgcc_s_seh-1.dll` and
`libwinpthread-1.dll` come from a different toolchain and a dynamically linked
`dump.exe` dies in the loader with `STATUS_ENTRYPOINT_NOT_FOUND` (`0xC0000139`,
bash reports exit 127, PowerShell `-1073741511`) before `main()`. Static linking
leaves only `KERNEL32` and UCRT imports.

## Run both sides

```sh
./tools/parity/run_parity.sh
```

It builds `dump.exe` if missing, runs it, runs

```sh
cargo run --release -p dzeta-cli -- parity-dump
```

from the workspace root, filters both outputs to the dump lines, compares them,
and prints `PASS`, `FAIL` or `SKIP`. `SKIP` (exit 0) is what you get while the
Rust subcommand does not exist yet; it is not a failure and must not break CI.
`FAIL` exits 1, harness/build problems exit 2. `PARITY_RUST_CMD` replaces the
port command with any other shell command (used to self-test the comparator).

The dumper's raw output is kept at `tools/parity/.tmp/cpp.txt` and the full text
diff at `tools/parity/.tmp/parity.diff`.

## Fixed configuration

Identical on both sides, in this order:

* `OscillatorField field(512, 192, 777)`
* `set_thread_count(1)`, `set_parallel_min_dimensions(1)`
* `set_generation_temperature(0.30)`
* three `learn()` passes over the same six-line corpus, line order preserved
* then `token_summaries(0)` (first 24 rows), `nearest_token_links("red", 8)`,
  then the three prompts in order, then `save_model(path, false)`

`forward()` internally mutates and rolls back working memory, so the prompt
order is part of the contract, not a convenience. `set_thread_count(1)` removes
any scheduling-dependent reduction order. Total runtime is ~0.1 s.

## Output format

One record per line, `|`-separated, no timings, no pointers, no paths, no
locale-dependent formatting (`std::locale::classic()`, `setprecision(17)`,
`defaultfloat`, i.e. C `%.17g`).

```
pass <n> obs <observation_count> contrastive <contrastive_update_count> loss <mean_loss>
tokens <size> <observation_count>
summary|<token>|<observations>|<prototypes>|<strength>|<error_ema>
links|<anchor>|<token>|<association>|<next>|<context>|<transition>|<padic>
forward|<prompt>|<generated tokens joined by single spaces, or empty>
saved_bytes <n>
```

`summary` rows come in `token_summaries()` order (rank = `strength *
log1p(observations)`, ties by token name), `links` rows in
`nearest_token_links()` order (association descending, ties by token name).
`forward` prints the tokenizer's output verbatim, subword continuations (`##…`)
included, so the Rust side must emit the same pieces, not words.

Token text is escaped so a line can never break: `\\` for backslash, `\p` for a
literal `|`, `\xNN` for control bytes. Plain ASCII is emitted unchanged.

`saved_bytes` is the size of the v2 (`compact=false`) model file written to the
system temp directory. The path is derived locally and never printed, so two
machines produce the same line without sharing a filesystem.

## What to compare

* exact: token sequences (`forward` field 3), row counts, row order, token text
  in `summary`/`links`, integer counters (`obs`, `contrastive`, `tokens`,
  `prototypes`, `saved_bytes` is expected exact as well: the v2 layout is
  fixed-width and both writers must agree byte for byte)
* numeric tolerance `1e-9` relative on every score and loss (`PARITY_TOL`
  overrides), with an absolute floor of `1e-9` so near-zero similarities
  compare sensibly
* ties: `summary`/`links` ordering is decided by score, then by token name. Two
  rows within `1e-12` of each other can still land in either order when the two
  sides round differently, so `run_parity.sh` accepts **one** swap of two
  adjacent ranked rows and only when both rows match numerically. Accepted
  swaps are counted in the `tolerated_swaps=` field; a growing count means the
  tie-break itself diverged, not the arithmetic.

Expected residuals: `dz_real` is `double` on the reference side and `f64` on the
port, so libm differences (`std::exp`, `std::log`, `cos`, `sin`, `pow`) show up
in the last ULP, typically around `1e-16` relative. `1e-9` is deliberately two
orders looser than that: tight enough to catch a changed formula, coefficient or
iteration count, loose enough not to fail on `exp` last-bit drift. A real
regression moves scores by `1e-6` or more. If the reference is built with
`-DDZETA_REAL="long double"` the drift widens to `1e-15`..`1e-14` relative, still
inside the tolerance, but do not read ULP-level differences as bugs in that
configuration either.

Loss values are EMAs over the whole corpus, so they are the most sensitive
signal in the dump: a single extra or missing update in one pass changes the
printed digits far above `1e-9`, and `obs`/`contrastive` catch it even earlier.
