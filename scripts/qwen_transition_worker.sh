#!/usr/bin/env bash
# Execute on each worker of a verified, BOUND TPU Master grant. No provisioning.
set -euo pipefail
umask 077
: "${Q36_RELEASE_ENV:?local deployment manifest supplied by operator}"
# The environment file is a local operator file, not a blob from the dataset.
source "$Q36_RELEASE_ENV"
: "${Q36_PHASE:?gold, qualify or train}" "${Q36_RUN:?}" "${Q36_DEVICES:?}" "${Q36_SLICES:?}"
case "$Q36_PHASE" in gold|qualify|train) ;; *) exit 2;; esac
base=gs://pranav-us-east5/droid_transition_terra_v1
root=/tmp/pranav-q36
zone=$(curl -fsS --noproxy '*' --max-time 5 -H 'Metadata-Flavor: Google' \
  http://169.254.169.254/computeMetadata/v1/instance/zone)
[[ ${zone##*/} == us-east5-? ]] || { printf 'Refusing non-East5 worker: %s\n' "$zone" >&2; exit 1; }
[[ $(gcloud storage buckets describe gs://pranav-us-east5 --format='value(location)') == US-EAST5 ]]
mkdir -p "$root"/{assets,logs,gates,data}
exec 9>"$root/worker.lock"
flock -n 9 || { printf 'Another Qwen worker already owns this host.\n' >&2; exit 1; }
get() {
  local rel=$1 sha=$2 target=$3
  [[ $rel != /* && $rel != *..* && $rel != *://* && $sha =~ ^[a-f0-9]{64}$ ]]
  mkdir -p "$(dirname "$target")"
  if [[ -f $target ]] && [[ $(sha256sum "$target" | cut -d' ' -f1) == "$sha" ]]; then return; fi
  gcloud storage cp "$base/$rel" "$target.part"
  printf '%s  %s\n' "$sha" "$target.part" | sha256sum -c - >/dev/null
  mv "$target.part" "$target"
}
unpack() {
  local archive=$1 dir=$2
  if [[ ! -f $dir/.ready ]]; then
    mkdir -p "$dir"
    tar -xf "$archive" -C "$dir"
    touch "$dir/.ready"
  fi
}
get "$Q36_RUNTIME_PATH" "$Q36_RUNTIME_SHA" "$root/assets/runtime.tar.zst"
get "$Q36_CODE_PATH" "$Q36_CODE_SHA" "$root/assets/code.tar.gz"
get "$Q36_MANIFEST_PATH" "$Q36_MANIFEST_SHA" "$root/assets/manifest.json"
get "$Q36_TOKENIZER_MAP_PATH" "$Q36_TOKENIZER_MAP_SHA" "$root/assets/tokenizer-map.json"
get "$Q36_GOLD_PATH" "$Q36_GOLD_SHA" "$root/assets/golden.npz"
unpack "$root/assets/runtime.tar.zst" "$root/runtime-$Q36_RUNTIME_SHA"
unpack "$root/assets/code.tar.gz" "$root/code-$Q36_CODE_SHA"
py="$root/runtime-$Q36_RUNTIME_SHA/bin/python3.12"
export PYTHONPATH="$root/code-$Q36_CODE_SHA" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export JAX_COMPILATION_CACHE_DIR="$root/xla-cache"
"$py" -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m["kind"]=="tokenizer" and len(m["entries"])==5
for name,r in m["entries"].items():
 assert "/" not in name and r["uri"].startswith(sys.argv[2]+"/");print(r["uri"][len(sys.argv[2])+1:],r["sha256"],name)' "$root/assets/tokenizer-map.json" "$base" >"$root/assets/tokenizer-list.tmp"
while read -r rel sha name; do
  get "$rel" "$sha" "$root/assets/tokenizer/$name"
done <"$root/assets/tokenizer-list.tmp"
gate="$root/gates/gold.json"
backward="$root/gates/qualify.json"
if [[ $Q36_PHASE != gold ]]; then get "$Q36_GATE_PATH" "$Q36_GATE_SHA" "$gate"; fi
if [[ $Q36_PHASE == train ]]; then get "$Q36_BACKWARD_PATH" "$Q36_BACKWARD_SHA" "$backward"; fi
extra=()
if [[ $Q36_PHASE == qualify ]]; then
  export JAX_LOG_COMPILES=1
  if [[ ${Q36_TRACE:-0} == 1 ]]; then
    extra+=(--trace)
    mkdir -p "$root/hlo"
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_dump_to=$root/hlo --xla_dump_hlo_as_text --xla_dump_hlo_module_re=.*train_step.*"
  fi
fi
exec "$py" -u -m pipeline.qwen_transition.train "$Q36_PHASE" --manifest "$root/assets/manifest.json" \
  --manifest-sha256 "$Q36_MANIFEST_SHA" --tokenizer "$root/assets/tokenizer" \
  --initial "$base/qwen/345d467b117d1fd5eda9b879a5988de9ae5f47a7/scanned/0/items" \
  --output "$base/training" --name "$Q36_RUN" --devices "$Q36_DEVICES" --slices "$Q36_SLICES" \
  --expert "${Q36_EXPERT:-8}" --tiles "${Q36_TILES:-2}" --steps "${Q36_QUALIFY_STEPS:-10}" \
  --remat "${Q36_REMAT:-full}" --gdn-kernel "${Q36_GDN_KERNEL:-jax}" \
  --numerics "${Q36_NUMERICS:?}" \
  --cache "$root/data" --gold "$root/assets/golden.npz" --gate "$gate" --training-check "$backward" "${extra[@]}"
