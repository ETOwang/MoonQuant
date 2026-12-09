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
  git -C "$work/moonlm" fetch --depth=1 origin "$pin"
  git -C "$work/moonlm" checkout --detach FETCH_HEAD
fi
cd "$work/moonlm"
test "$(git rev-parse HEAD)" = "$pin" || { echo "MoonLM must be at $pin" >&2; exit 1; }
if ! git apply --reverse --check "$root/integration/output-projection.patch" 2>/dev/null; then
  git apply "$root/integration/output-projection.patch"
fi
cd "$work"
printf 'members = ["..", "./moonlm", "../integration"]\n' > moon.work
echo "Ready: cd '$work' to run the integration."
