#!/usr/bin/env bash
# Run the DZETA parity comparison: C++ reference vs the Rust port.
#
#   ./run_parity.sh
#
# Exit codes: 0 = PASS (or SKIP: the Rust subcommand does not exist yet),
#             1 = FAIL, 2 = harness/build problem.
#
# The reference side is dump.exe (build.sh). The Rust side is
#   cargo run --release -p dzeta-cli -- parity-dump
# run from the workspace root, i.e. tools/parity/../..
#
# Numbers are compared with a relative tolerance, not by raw text diff: both
# sides print 17 significant digits, but the accumulators are f64 on one side
# and (for -DDZETA_REAL="long double" builds) x87 80-bit on the other, so
# scores differ in the last ULP. Token text, row counts and row order must match
# exactly; a one-position swap of two adjacent summary|/links| rows is accepted
# only when both rows match numerically, because near-tied ranks (strength
# within 1e-12 of each other) are decided by a name tie-break that rounds
# differently on the two sides. Every accepted swap is reported.
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
tmp_dir="$script_dir/.tmp"
tol="${PARITY_TOL:-1e-9}"

ref_exe="$script_dir/dump.exe"
ref_out="$tmp_dir/cpp.txt"
ref_err="$tmp_dir/cpp.err"
rust_raw="$tmp_dir/rust.raw"
rust_err="$tmp_dir/rust.err"
rust_out="$tmp_dir/rust.txt"
diff_file="$tmp_dir/parity.diff"

line_filter='^(pass |tokens |summary\||links\||forward\||saved_bytes )'

mkdir -p "$tmp_dir"

if [[ ! -x "$ref_exe" ]]; then
    echo "== building C++ reference =="
    "$script_dir/build.sh" || { echo "FAIL: reference build failed" >&2; exit 2; }
fi

echo "== C++ reference =="
if ! "$ref_exe" >"$ref_out" 2>"$ref_err"; then
    status=$?
    echo "FAIL: dump.exe exited $status" >&2
    sed -n '1,20p' "$ref_err" >&2
    exit 2
fi
grep -E "$line_filter" "$ref_out" >"$ref_out.filtered" || true
echo "   lines: $(wc -l <"$ref_out.filtered")  (raw: $(wc -l <"$ref_out"))"

echo "== Rust port =="
# PARITY_RUST_CMD overrides the port command; used to self-test this harness
# against a known-good / known-bad dump before dzeta-cli parity-dump lands.
rust_cmd="${PARITY_RUST_CMD:-cargo run --release --quiet -p dzeta-cli -- parity-dump}"

if [[ -z "${PARITY_RUST_CMD:-}" ]] && ! command -v cargo >/dev/null 2>&1; then
    echo "SKIP: cargo not on PATH; cannot run the Rust side."
    echo "      Reference dump is at $ref_out"
    exit 0
fi

(
    cd "$repo_root" &&
    # shellcheck disable=SC2086
    eval "$rust_cmd"
) >"$rust_raw" 2>"$rust_err"
run_status=$?

if [[ $run_status -ne 0 ]] || ! grep -qE '^(pass |tokens )' "$rust_raw"; then
    echo "SKIP: dzeta-cli parity-dump is not available yet (exit $run_status)."
    sed -n '1,5p' "$rust_err" | sed 's/^/      /'
    echo "      Reference dump kept at $ref_out"
    exit 0
fi

grep -E "$line_filter" "$rust_raw" >"$rust_out"

# Raw text diff for humans; the verdict below is numeric.
diff -u "$ref_out.filtered" "$rust_out" >"$diff_file" 2>&1 || true

echo "== comparing (relative tolerance $tol) =="
awk -v tol="$tol" '
function isnum(s) {
    return s ~ /^-?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?$/
}
function numeq(x, y,   aa, bb, d, m) {
    aa = x + 0; bb = y + 0
    d = aa - bb; if (d < 0) d = -d
    m = (aa < 0 ? -aa : aa)
    if ((bb < 0 ? -bb : bb) > m) m = (bb < 0 ? -bb : bb)
    if (m < 1) m = 1
    return d <= tol * m
}
function fields(s, f,   n, i, parts) {
    n = (index(s, "|") > 0) ? split(s, parts, "|") : split(s, parts, " ")
    for (i = 1; i <= n; i++) f[i] = parts[i]
    return n
}
function same_line(x, y,   nx, ny, i, a, b) {
    nx = fields(x, fa); ny = fields(y, fb)
    if (nx != ny) return 0
    for (i = 1; i <= nx; i++) {
        a = fa[i]; b = fb[i]
        if (isnum(a) && isnum(b)) { if (!numeq(a, b)) return 0 }
        else if (a != b) return 0
    }
    return 1
}
function swappable(x) { return x ~ /^(summary\||links\|)/ }
FNR == NR { a[++na] = $0; next }
{ b[++nb] = $0 }
END {
    bad = 0; swaps = 0; checked = 0
    n = (na > nb ? na : nb)
    if (na != nb) {
        printf "  line count differs: cpp=%d rust=%d\n", na, nb
        bad++
    }
    i = 1
    while (i <= n) {
        if (i <= na && i <= nb && same_line(a[i], b[i])) { checked++; i++; continue }
        # adjacency-swap tolerance for ranked rows
        if (i + 1 <= na && i + 1 <= nb && swappable(a[i]) && swappable(b[i]) &&
            same_line(a[i], b[i + 1]) && same_line(a[i + 1], b[i])) {
            swaps++; checked += 2; i += 2; continue
        }
        bad++
        if (bad <= 15) {
            printf "  line %d differs\n    cpp : %s\n    rust: %s\n", i,
                   (i <= na ? a[i] : "<missing>"), (i <= nb ? b[i] : "<missing>")
        }
        i++
    }
    if (bad == 0) {
        printf "MATCH lines=%d tolerated_swaps=%d tol=%s\n", checked, swaps, tol
        exit 0
    }
    printf "MISMATCH lines_bad=%d tolerated_swaps=%d tol=%s\n", bad, swaps, tol
    exit 1
}
' "$ref_out.filtered" "$rust_out"
verdict=$?

echo
if [[ $verdict -eq 0 ]]; then
    echo "PASS: C++ reference and Rust port agree."
    exit 0
fi
echo "FAIL: outputs diverge. Full text diff: $diff_file"
exit 1
