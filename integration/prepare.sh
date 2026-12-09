#!/usr/bin/env bash
# Materialize the integration in a private workspace; upstream checkouts stay untouched.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/.integration"
pin=a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6
mkdir -p "$work"
if [ ! -d "$work/moonlm/.git" ]; then
  git init -q "$work/moonlm"
  git -C "$work/moonlm" remote add origin https://github.com/soehi/moonlm.git
fi
# A network failure can leave an initialized checkout with no HEAD.
if ! git -C "$work/moonlm" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$work/moonlm" -c http.version=HTTP/1.1 fetch --depth=1 origin "$pin"
  git -C "$work/moonlm" checkout --detach FETCH_HEAD
fi
cd "$work/moonlm"
test "$(git rev-parse HEAD)" = "$pin" || { echo "MoonLM must be at $pin" >&2; exit 1; }
head_patch="$root/integration/output-projection.patch"
matrix_patch="$root/integration/matrix-projection.patch"
if ! git apply --reverse --check "$matrix_patch" 2>/dev/null; then
  if ! git apply --reverse --check "$head_patch" 2>/dev/null; then
    git apply "$head_patch"
  fi
  git apply "$matrix_patch"
fi
cd "$work"
printf 'members = ["..", "./moonlm", "../integration"]\n' > moon.work
echo "Ready: cd '$work' to run the integration."
