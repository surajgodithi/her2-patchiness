#!/bin/bash
# Startup script for one EC2 training instance; scripts/ec2_launch.py fills in the settings above this line
# (BUCKET, COMMIT, MAX_MINUTES, HF_SECRET, RUNS, PREDICTS) and passes it as the instance's user data.
#
# It runs as root at first boot. It sets a hard shutdown timer, fetches the code and data from the project's
# S3 bucket, installs the uv.lock packages, then runs each line of RUNS as the arguments of scripts.train,
# one after another. Each run's folder is copied to s3://BUCKET/runs/<run name>-<UTC time>/ every 2 minutes
# while it trains, as SageMaker jobs do, so fetching works the same way. Then each line of PREDICTS (a run
# folder <job>/<name> under s3://BUCKET/runs/, then scripts.predict arguments) fetches that run's best.pt,
# predicts, and copies predictions_<split>.npz and predict.log back into the same folder. This log goes to
# s3://BUCKET/ec2/<instance id>.log. When the queue ends or anything fails, the machine shuts down, and the
# launcher sets shutdown to terminate it, so it stops billing. The Hugging Face token (UNI2-h runs only) is
# read from the AWS secret into the training environment and never printed.

set -uo pipefail
shutdown -h "+${MAX_MINUTES}" "her2patch: time limit"
export HOME=/root
WORK=/work
LOG=/var/log/her2patch.log
exec > >(tee -a "$LOG") 2>&1
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 600")
INSTANCE=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
log_up() { aws s3 cp --only-show-errors "$LOG" "s3://${BUCKET}/ec2/${INSTANCE}.log" || true; }
finish() { echo "[ec2] $(date -u +%T) done, shutting down"; log_up; shutdown -h now; }
trap finish EXIT
step() { echo "[ec2] $(date -u +%T) $*"; log_up; }

step "instance ${INSTANCE}, commit ${COMMIT}, limit ${MAX_MINUTES} min"
nvidia-smi || { step "no GPU"; exit 1; }
command -v aws >/dev/null || { step "no aws cli"; exit 1; }

mkdir -p "$WORK/code" "$WORK/data" "$WORK/tiles" "$WORK/runs"
aws s3 cp --only-show-errors "s3://${BUCKET}/code/${COMMIT}.tar.gz" - | tar -xz -C "$WORK/code" || { step "code fetch failed"; exit 1; }
aws s3 cp --only-show-errors "s3://${BUCKET}/data/HER2match_scores.csv" "$WORK/data/" &&
  aws s3 sync --only-show-errors "s3://${BUCKET}/data/labels/" "$WORK/data/labels/" &&
  aws s3 cp --only-show-errors "s3://${BUCKET}/data/he_tiles.tar" - | tar -x -C "$WORK/tiles" || { step "data fetch failed"; exit 1; }
step "code and data in place: $(ls "$WORK/tiles/HE" | tr '\n' ' ')"

curl -LsSf https://astral.sh/uv/install.sh | sh || { step "uv install failed"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
cd "$WORK/code" && uv sync --frozen || { step "uv sync failed"; exit 1; }
NVLIBS=$(find "$WORK/code/.venv" -path '*site-packages/nvidia/*' -name 'lib*.so*' -printf '%h\n' | sort -u | paste -sd:)
step "packages installed"

export HER2PATCH_COMMIT="$COMMIT" HF_HOME="$WORK/hf"
if [ -n "$HF_SECRET" ]; then
  HF_TOKEN=$(aws secretsmanager get-secret-value --secret-id "$HF_SECRET" --query SecretString --output text) ||
    { step "token read failed"; exit 1; }
  export HF_TOKEN
fi

i=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  i=$((i + 1))
  out="$WORK/runs/$i"
  mkdir -p "$out"
  stamp=$(date -u +%Y%m%d-%H%M%S)
  # shellcheck disable=SC2086  # each line is a list of arguments
  LD_LIBRARY_PATH="$NVLIBS" uv run --frozen python -m scripts.train --workers 4 $line \
    --tiles "$WORK/tiles" --labels "$WORK/data/labels" --scores "$WORK/data/HER2match_scores.csv" \
    --out "$out" > "$out/train.log" 2>&1 &
  pid=$!
  job=""
  while kill -0 "$pid" 2>/dev/null; do
    sleep 120
    name=$(ls "$out" | grep -v '^train.log$' | head -1)
    [ -n "$name" ] && job="${name}-${stamp}" && cp "$out/train.log" "$out/$name/" &&
      aws s3 sync --only-show-errors "$out/$name/" "s3://${BUCKET}/runs/${job}/${name}/"
  done
  wait "$pid"; code=$?
  name=$(ls "$out" | grep -v '^train.log$' | head -1)
  if [ -n "$name" ]; then
    job="${name}-${stamp}"
    cp "$out/train.log" "$out/$name/"
    aws s3 sync --only-show-errors "$out/$name/" "s3://${BUCKET}/runs/${job}/${name}/"
  fi
  tail -5 "$out/train.log"
  step "run $i (${job:-no run folder}) exit ${code}: $line"
done <<< "$RUNS"

j=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  j=$((j + 1))
  read -r src rest <<< "$line"
  dir="$WORK/predict/$j/$(basename "$src")"
  mkdir -p "$dir"
  if ! aws s3 cp --only-show-errors "s3://${BUCKET}/runs/${src}/best.pt" "$dir/"; then
    step "prediction $j: no best.pt in runs/${src}"
    continue
  fi
  # shellcheck disable=SC2086  # rest is a list of arguments
  LD_LIBRARY_PATH="$NVLIBS" uv run --frozen python -m scripts.predict "$dir" --workers 4 $rest \
    --tiles "$WORK/tiles" --labels "$WORK/data/labels" --scores "$WORK/data/HER2match_scores.csv" \
    > "$dir/predict.log" 2>&1
  code=$?
  tail -3 "$dir/predict.log"
  aws s3 sync --only-show-errors --exclude best.pt "$dir/" "s3://${BUCKET}/runs/${src}/"
  step "prediction $j (${src}) exit ${code}: ${rest}"
done <<< "$PREDICTS"
