#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
bash "$root/integration/prepare.sh"
cd "$root/.integration"
moon build ../integration/wasm --release --target wasm
cp _build/wasm/release/build/etowang/moonquant_integration/wasm/wasm.wasm "$root/web/decoder.wasm"
bash "$root/bench/build-js.sh"
