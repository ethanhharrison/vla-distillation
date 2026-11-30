#!/usr/bin/env bash
# Build from committed source and smoke-test imports outside the repository.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
rev=$(git -C "$root" rev-parse --verify "${2:-HEAD}^{commit}")
dest=$(realpath -m "${1:?output directory required}")
python=$(command -v "${PYTHON:-python3}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$dest" "$tmp/check"
out=qwen-source-${rev:0:12}.tar.gz
git -C "$root" archive --format=tar.gz -o "$tmp/$out" "$rev" \
  pipeline/__init__.py pipeline/qwen_transition pipeline/transition_labels \
  pipeline/dense_description/{__init__,imaging,prompts}.py \
  scripts/qwen_transition_worker.sh
tar -xf "$tmp/$out" -C "$tmp/check"
(
  cd "$tmp/check"
  PYTHONPATH="$tmp/check" "$python" -s -m pipeline.qwen_transition.train --help >/dev/null
)
install -m 600 "$tmp/$out" "$dest/$out"
printf '%s\n' "$dest/$out"
