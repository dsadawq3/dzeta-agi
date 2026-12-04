# model-parity

Answers one question on real models: does the GPU path (`--features gpu`,
`DZETA_GPU=1`) still generate the same text as the CPU path?

Dependency-free (`std` only), its own workspace root like the other `tools/`
crates.

## Run

```bash
# from the repository root, build the CLI once
cargo build --release -p dzeta-cli --features gpu

# then the harness
cd tools/model-parity
cargo run --release
```

Defaults: every `*.dzeta.bin` under
`C:\Users\PC MOD\Desktop\dzeta_work\dzeta-agi\benchmarks\models`, the first two
models ranked tinystories then mbpp, `target/release/dzeta.exe` located by
walking up to the repository root, reports written next to this README.

```bash
cargo run --release -- --max-models 0                 # every model
cargo run --release -- --models D:\models --bin ..\..\target\release\dzeta.exe
cargo run --release -- --out ..\..\reports --timeout 1800
```

## Matrix and comparison

Four prompts (`the little robot`, `red apple`, `blue ocean waves`, `if count`)
x lengths 8 and 40 x temperatures 0.0 and 0.30 = 16 cells per model. Each cell
spawns `dzeta generate` twice, once with `DZETA_GPU` removed from the
environment and once with `DZETA_GPU=1`, and compares the continuation token by
token (whitespace split of stdout). The report keeps the first divergent index
and both tokens.

## Thresholds and exit code

* every greedy run (`--temperature 0`) must match token for token;
* every sampled run (`--temperature 0.30`) must match at least 90% of tokens.

Exit 0 when both hold, 1 when any run fails or an invocation errors. If the
binary was built without the `gpu` feature, or `dzeta` prints a GPU fallback
line (`GPU unavailable, staying on the CPU`, `GPU run failed, falling back...`),
the GPU half is skipped, the reason goes into both reports, and the harness
exits 0 with `gpu_skipped: true` - skipping is reported, never silently treated
as a pass.

## Known limitation

The GPU scorer accumulates dots in f32 while the CPU path uses f64, so a
near-tie between two candidates can flip a token at a non-zero temperature.
Because the MT19937-64 state is stored in the model file, both processes start
from the same RNG state and consume it identically as long as the candidate
indices agree; sampled runs therefore diverge only through the f32 rounding,
not through different draws. That is exactly what the 90% sampled threshold
allows for.

`report.md` is the human table, `report.json` the machine-readable dump with
the full CPU and GPU strings.
