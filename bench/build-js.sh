#!/usr/bin/env bash
# Compile the exact, unpatched upstream revision, for the browser baseline only.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
bash "$root/integration/prepare.sh"
work="$root/.integration"
mkdir -p "$work/upstream-js"
git -C "$work/moonlm" archive HEAD | tar -x -C "$work/upstream-js"
# Use this checkout's own workspace, not the patched integration worktree.
cd "$work/upstream-js"
printf 'members = ["."]\n' > moon.work
moon build src/web --release --target js
bundle=$(find _build/js/release/build -path '*/web/web.js' -print -quit)
test -n "$bundle"
cp "$bundle" "$root/web/upstream.js"
