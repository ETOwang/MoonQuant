#!/usr/bin/env bash
# Validate the shipped pipeline against the pinned SmolLM2 Q8_0 fixture.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [ "$#" -ne 1 ]; then
  echo 'Usage: bash integration/verify.sh /path/to/SmolLM2-135M-Instruct-Q8_0.gguf' >&2
  exit 2
fi
model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
test -r "$model"
cd "$root"

moon fmt --check
for target in native wasm; do
  moon check --deny-warn --target "$target"
  moon build --release --target "$target"
  moon test --target "$target"
  test "$(moon run examples/matvec --target "$target")" = 5
  moon run tools/projection --release --target "$target" -- "$model" token_embd.weight
done

bash web/build.sh
node integration/wasm/smoke.mjs web/decoder.wasm "$model"
node web/smoke.cjs "$model"

cd .integration
moon test moonlm/src/model --target native
for target in native wasm; do
  moon build ../integration/parity --release --target "$target"
  artifact="_build/$target/release/build/etowang/moonquant_integration/parity/parity"
  if [ "$target" = native ]; then
    output=$("$artifact.exe" "$model")
  else
    output=$(moonrun "$artifact.wasm" "$model")
  fi
  printf '%s\n' "$output"
  grep -Fxq 'Q8_0 projections: 211' <<< "$output"
done
