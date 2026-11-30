#!/bin/bash
# Runs at every boot of a spot GPU machine (a systemd service that spot.py's cloud-init installs).
# First boot: fetch code and data from R2 and check them. Every boot: work through this machine's share of the
# phase's jobs. A finished run is skipped; a run cut off by a preemption carries on from its checkpoint.
# Needs /home/zl/spot.env, pushed by spot.py: the bucket-scoped R2 key, R2_S3_ENDPOINT, PHASE, WORKER, WORKERS.
set -uo pipefail
PREEMPTING=0
trap 'PREEMPTING=1' TERM
poweroff_now() { sudo shutdown -h now 2>/dev/null || shutdown -h now; }
FAILS=/home/zl/.worker_fails

waited=0
until [ -f /home/zl/spot.env ]; do
  [ "$PREEMPTING" -eq 1 ] && exit 143
  waited=$((waited + 1))
  if [ "$waited" -ge 120 ]; then  # 20 minutes: never bill an orphan GPU forever
    echo "spot.env not delivered after 20 min; shutting down" >&2
    poweroff_now
    exit 1
  fi
  sleep 10
done
set -a; . /home/zl/spot.env; set +a
export AWS_DEFAULT_REGION=auto HOME=/root PATH=/root/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True UV_PYTHON_PREFERENCE=only-managed  # uv's own Python has the C headers torch.compile builds against
r2() { uvx --from awscli aws --endpoint-url "$R2_S3_ENDPOINT" s3 "$@" --only-show-errors; }
S3=s3://zhagaram-data/tokenizer
cd /root
mkdir -p logs

retry_fail() {
  local rc=${2:-1}
  if [ "$PREEMPTING" -eq 1 ] || [ "$rc" -eq 143 ]; then
    exit 143
  fi
  local n=0
  [ -f "$FAILS" ] && n=$(cat "$FAILS" 2>/dev/null || echo 0)
  n=$((n + 1))
  echo "$n" > "$FAILS"
  echo "$(date -u +%FT%TZ) fail $n/3: $1" | tee -a logs/worker.log >&2
  if [ "$n" -ge 3 ]; then  # bound Restart=on-failure boot loops
    if [ -n "${R2_S3_ENDPOINT:-}" ] && [ -n "${PHASE:-}" ] && [ -n "${WORKER:-}" ]; then
      r2 cp logs/worker.log "$S3/logs/$PHASE/failed-$WORKER" || true
    fi
    poweroff_now
  fi
  exit 1
}

command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh) || retry_fail "uv install failed" $?
if [ ! -f ready ]; then
  mkdir -p uraikal logs
  (r2 cp $S3/code.tgz . && tar xzf code.tgz -C uraikal) || retry_fail "code.tgz fetch/extract failed" $?
  for d in bpb bpb-c tamil_tokenizer hf_tokenizers; do
    r2 sync $S3/$d uraikal/data/$d || retry_fail "r2 sync $d failed" $?
  done
  (r2 cp $S3/SHA256SUMS uraikal/data/ && (cd uraikal/data && sha256sum -c --quiet SHA256SUMS)) || retry_fail "SHA256SUMS check failed" $?
  (cd uraikal/data && for s in bpb*/tokens/SHA256SUMS; do [ ! -f "$s" ] || sha256sum -c --quiet "$s" || exit 1; done) || retry_fail "token cache SHA256SUMS check failed" $?  # prebuilt caches (phase D)
  touch ready
  rm -f "$FAILS"
fi
# torch falls back to the CPU without a word if the driver is too old for its CUDA: never pay for an idle GPU
rc=0
(cd uraikal && uv run --extra tokenizers --extra prep --with torch python -c \
  "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; f = torch.compile(lambda x: x * 2); assert f(torch.ones(2, device='cuda')).sum() == 4; print(torch.__version__, torch.cuda.get_device_name(), 'compile ok')") \
  > logs/gpu-check.log 2>&1 || rc=$?
if [ "$rc" -ne 0 ]; then
  if [ "$PREEMPTING" -eq 1 ] || [ "$rc" -eq 143 ]; then
    exit 143
  fi
  r2 cp logs/gpu-check.log "$S3/logs/$PHASE/failed-$WORKER" || true
  poweroff_now
  exit 1
fi
i=0
while read -r tok seed extra || [ -n "${tok:-}" ]; do  # extra: per-job flags, e.g. --micro 4 for 250k+ vocabularies
  [[ -z "${tok:-}" || "$tok" == \#* ]] && continue
  [ $((i++ % WORKERS)) -eq "$WORKER" ] || continue
  base=$(basename "${tok%.json}")
  [[ " ${extra:-} " =~ \ --name\ ([^ ]+) ]] && base=${BASH_REMATCH[1]}  # as tokenizer_bpb.py names it
  data=bpb; [[ " ${extra:-} " =~ \ --data\ ([^ ]+) ]] && data=${BASH_REMATCH[1]}
  name=$base; [ "$seed" = 0 ] || name=$base-s$seed
  result=uraikal/results/experiments/$data/$name.json weights=uraikal/data/$data/models/$name.pt
  kernels=()
  [[ " ${extra:-} " =~ \ --base\  ]] && kernels=(--with flash-linear-attention --with causal-conv1d)  # Qwen3.5's linear attention, else slow reference code
  extra_args=()
  [ -n "${extra:-}" ] && read -ra extra_args <<< "$extra"
  if [ ! -f "$result" ]; then
    rc=0
    (cd uraikal && uv run --extra tokenizers --extra prep --with torch ${kernels[@]+"${kernels[@]}"} python experiments/tokenizer_bpb.py train "$tok" --seed "$seed" ${extra_args[@]+"${extra_args[@]}"}) >> logs/$name.log 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
      if [ "$PREEMPTING" -eq 1 ] || [ "$rc" -eq 143 ]; then
        exit 143
      fi
      echo "$name" >> logs/failed
      r2 cp logs/$name.log "$S3/logs/$PHASE/" || true
      r2 cp logs/failed "$S3/logs/$PHASE/failed-$WORKER" || true
      poweroff_now
      exit 1
    fi
  fi
  if [ -f "$result" ]; then
    (r2 cp "$weights" "$S3/models/$PHASE/" && r2 cp "$result" "$S3/results/$PHASE/") || retry_fail "upload $name failed" $?  # never report done with a result missing from R2; systemd retries in 60 s
    rm -f "$FAILS"
  fi
  r2 cp logs/$name.log "$S3/logs/$PHASE/" || retry_fail "upload log $name failed" $?
done < "uraikal/experiments/spot/jobs_$PHASE.txt"
echo done | r2 cp - "$S3/done/$PHASE/worker-$WORKER" || retry_fail "upload done marker failed" $?
rm -f "$FAILS"
poweroff_now  # a finished or failed machine powers off, so an idle GPU never bills while the Mac sleeps
