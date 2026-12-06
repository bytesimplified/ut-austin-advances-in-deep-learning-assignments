#!/usr/bin/env bash
# Public-repository Colab launcher. No tokens, uploads, or Google Drive needed.
set -Eeuo pipefail
stage="${1:-all}"
utid="${2:-${UTID:-}}"
usage() {
  cat <<'HELP'
Usage: bash run_hw4_colab.sh STAGE UTID
Stages: all, setup, prepare, smoke, vlm, clip, bundle, backup
Example: bash run_hw4_colab.sh all YOUR_UT_ID
Environment overrides:
  HW4_WORK=/content/hw4_work    HW4_OUTPUT=/content/hw4_outputs
  HW4_REF=main                 FRAMES=1800
  QA_LIMIT=18000               CAPTION_LIMIT=30000
  VLM_EPOCHS=2                 CLIP_EPOCHS=2
  VLM_BATCH=2                  CLIP_BATCH=8
  WORKERS=2                    SMOKE_STEPS=8
The bundle stage exports a ZIP only after the unchanged grader verifies 105/100.
All work is local to the runtime; download backups before the runtime resets.
HELP
}
case "$stage" in
  -h|--help|help) usage; exit 0;;
  all|setup|prepare|smoke|vlm|clip|bundle|backup) ;;
  *) usage >&2; exit 2;;
esac
if [[ ! "$utid" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Supply a valid UT ID as the second argument." >&2; exit 2
fi
WORK="${HW4_WORK:-/content/hw4_work}"
OUT="${HW4_OUTPUT:-/content/hw4_outputs}"
REF="${HW4_REF:-main}"
REPO="https://github.com/bytesimplified/ut-austin-advances-in-deep-learning-assignments.git"
CHECKOUT="$WORK/repo"
PROJECT="$CHECKOUT/assignments/hw-04/starter"
PY="$WORK/venv/bin/python"
FRAMES="${FRAMES:-1800}"
QA_LIMIT="${QA_LIMIT:-18000}"
CAPTION_LIMIT="${CAPTION_LIMIT:-30000}"
VLM_EPOCHS="${VLM_EPOCHS:-2}"
CLIP_EPOCHS="${CLIP_EPOCHS:-2}"
VLM_BATCH="${VLM_BATCH:-2}"
CLIP_BATCH="${CLIP_BATCH:-8}"
WORKERS="${WORKERS:-2}"
SMOKE_STEPS="${SMOKE_STEPS:-8}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
mkdir -p "$WORK" "$OUT"
# Prevent concurrent processes from writing the same model directories.
exec 9>"$WORK/.run.lock"
flock -n 9 || { echo "Another HW4 process is running." >&2; exit 1; }
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log="$OUT/${stamp}_$stage.log"
exec > >(tee -a "$log") 2>&1
trap 'rc=$?; echo "FAILED (exit $rc) at line $LINENO. Log: $log" >&2' ERR
echo "Stage: $stage | UT ID: $utid | Log: $log"

setup() {
  command -v nvidia-smi >/dev/null || { echo "Select a Colab GPU runtime first."; return 1; }
  nvidia-smi
  if [[ ! -d "$CHECKOUT/.git" ]]; then
    # Fetch only HW4 files from the public repo. No credentials.
    git clone --depth 1 --filter=blob:none --sparse --branch "$REF" "$REPO" "$CHECKOUT"
    git -C "$CHECKOUT" sparse-checkout set assignments/hw-04/starter
  fi
  [[ -f "$PROJECT/run_hw4.py" && -f "$PROJECT/gpu_smoke.py" ]]
  git -C "$CHECKOUT" rev-parse HEAD | tee "$OUT/source_revision.txt"
  # Colab may ship Python 3.13 or a broken ensurepip. Use a managed 3.11
  # interpreter and seed pip via uv instead of the system's venv bootstrap.
  if ! [[ -x "$PY" ]] || ! "$PY" -c 'import sys, pip; assert sys.version_info[:2] == (3, 11)' >/dev/null 2>&1; then
    echo "Creating isolated Python 3.11 environment with uv"
    UV="$WORK/bin/uv"
    if [[ ! -x "$UV" ]]; then
      mkdir -p "$WORK/bin"
      curl --fail --location --retry 3 https://astral.sh/uv/install.sh -o "$WORK/uv-install.sh"
      UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh "$WORK/uv-install.sh"
    fi
    "$UV" --version
    export UV_PYTHON_INSTALL_DIR="$WORK/managed-python"
    "$UV" python install 3.11
    # Remove only the failed environment, not datasets, source, or checkpoints.
    "$UV" venv --clear --python 3.11 --managed-python --seed "$WORK/venv"
  fi
  "$PY" -c 'import sys, pip; assert sys.version_info[:2] == (3, 11); print("Python:", sys.version, "| pip:", pip.__version__)'
  # Isolate the course's versions from Colab's changing packages (including torchao).
  "$PY" -m pip install --no-cache-dir --upgrade pip
  "$PY" -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
  "$PY" -m pip install --no-cache-dir \
    transformers==4.52.4 peft==0.16.0 accelerate==1.7.0 \
    'numpy>=1.24,<2.3' pillow tqdm fire matplotlib tensorboard \
    opencv-python-headless==4.12.0.88 termcolor ruff
  "$PY" -m pip check
  "$PY" - <<'PY'
import torch, torchvision, transformers, peft
print("Versions:", torch.__version__, torchvision.__version__, transformers.__version__, peft.__version__)
assert torch.cuda.is_available(), "CUDA unavailable: enable a GPU runtime"
print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory/2**30, 2))
x = torch.ones(16, device="cuda", requires_grad=True)
x.square().mean().backward()
assert torch.isfinite(x.grad).all()
PY
  cd "$PROJECT"
  "$PY" -m compileall -q homework tests run_hw4.py gpu_smoke.py
  "$WORK/venv/bin/ruff" check --select F821 homework tests run_hw4.py gpu_smoke.py
  "$PY" -m unittest discover -s tests -v
  echo "Setup and CPU regression checks passed."
}

ready() {
  [[ -x "$PY" && -f "$PROJECT/run_hw4.py" ]] || { echo "Run the setup stage first."; return 1; }
  cd "$PROJECT"
}

fetch_data() {
  ready
  if [[ ! -f "$WORK/.dataset_ready" ]]; then
    archive="$WORK/supertux_data.zip"
    if [[ ! -s "$archive" ]]; then
      curl --fail --location --retry 4 --retry-delay 3 \
        'https://utexas.box.com/shared/static/qubjm5isldqvyimfj9rsmbnvnbezwcv4.zip' \
        -o "$archive.part"
      unzip -tq "$archive.part"
      mv "$archive.part" "$archive"
    fi
    unzip -n -q "$archive"
  fi
  "$PY" - <<'PY'
from pathlib import Path
import json
root=Path("data")
train=root/"train"
assert next(train.glob("*_info.json"), None), "Missing training metadata"
assert next(train.glob("*_im.jpg"), None), "Missing training images"
for name in ("balanced_qa_pairs.json","all_mc_qas.json"):
    p=root/"valid_grader"/name
    rows=json.loads(p.read_text())
    assert rows, f"Empty {p}"
    missing=[r["image_file"] for r in rows if not (root/r["image_file"]).is_file()]
    assert not missing, f"Missing validation images: {missing[:5]}"
    print(name, len(rows), "examples: image paths verified")
PY
  touch "$WORK/.dataset_ready"
}

backup() {
  ready
  # Keep training labels, final adapters and source, without optimizer state or data images.
  OUT_DIR="$OUT" UTID_VALUE="$utid" "$PY" - <<'PY'
import os, subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root=Path.cwd()
out=Path(os.environ["OUT_DIR"])/"HW4_checkpoint.zip"
tmp=out.with_suffix(".tmp")
paths=list((root/"homework").glob("*.py"))
for p in [
    "data/train/generated_qa_pairs.json","data/train/generated_captions.json",
    "homework/vlm_model/adapter_config.json","homework/vlm_model/adapter_model.safetensors",
    "homework/clip_model/adapter_config.json","homework/clip_model/adapter_model.safetensors",
    "homework/clip_model/additional_weights.pt",
]:
    if (root/p).is_file():
        paths.append(root/p)
with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p,p.relative_to(root).as_posix())
    z.writestr("source_revision.txt",subprocess.check_output(["git","rev-parse","HEAD"],text=True))
tmp.replace(out)
print("Recovery checkpoint:",out, f"({out.stat().st_size/2**20:.2f} MiB)")
PY
}

prepare() {
  fetch_data
  rm -f "$WORK/.smoke_ok"
  "$PY" -u run_hw4.py --utid "$utid" --stage prepare \
    --frames "$FRAMES" --qa-limit "$QA_LIMIT" --caption-limit "$CAPTION_LIMIT"
  backup
}

smoke() {
  ready
  rm -f "$WORK/.smoke_ok"
  "$PY" -u run_hw4.py --utid "$utid" --stage smoke \
    --smoke-steps "$SMOKE_STEPS" --vlm-batch "$VLM_BATCH" --clip-batch "$CLIP_BATCH"
  touch "$WORK/.smoke_ok"
}

need_smoke() {
  ready
  [[ -f "$WORK/.smoke_ok" ]] || { echo "Run the smoke stage successfully first."; return 1; }
}

vlm() {
  need_smoke
  "$PY" -u run_hw4.py --utid "$utid" --stage vlm \
    --vlm-epochs "$VLM_EPOCHS" --vlm-batch "$VLM_BATCH" --workers "$WORKERS" \
    || { backup; return 1; }
  backup
}

clip() {
  need_smoke
  "$PY" -u run_hw4.py --utid "$utid" --stage clip \
    --clip-epochs "$CLIP_EPOCHS" --clip-batch "$CLIP_BATCH" --workers "$WORKERS" \
    || { backup; return 1; }
  backup
}

bundle() {
  ready
  # Invalidate any older verified export before a new grading attempt.
  rm -f "$OUT/$utid.zip" "$OUT/verified_score.txt" "$PROJECT/hw4_grader.log"
  if ! "$PY" -u run_hw4.py --utid "$utid" --stage bundle --min-score 105; then
    if [[ -f hw4_grader.log ]]; then cp hw4_grader.log "$OUT/hw4_grader.log"; fi
    echo "105/100 not verified. Keep the checkpoint and inspect the log."
    return 1
  fi
  cp hw4_grader.log "$OUT/hw4_grader.log"
  # Require the underlying accuracy thresholds as well as the integer score.
  "$PY" - <<'PY'
import re
from pathlib import Path
s=Path("hw4_grader.log").read_text()
a=re.findall(r"Testing accuracy is:\s*([0-9.]+)",s)
assert len(a)==2 and float(a[0])>=.70 and float(a[1])>=.85, f"Accuracy targets not met: {a}"
print("Verified VLM and CLIP accuracy thresholds:",a)
PY
  cp "$utid.zip" "$OUT/$utid.zip.tmp"
  mv "$OUT/$utid.zip.tmp" "$OUT/$utid.zip"
  printf 'Verified by the original public grader: 105/100\n' > "$OUT/verified_score.txt"
  ls -lh "$OUT/$utid.zip"
  echo "SUBMISSION READY: $OUT/$utid.zip"
}

case "$stage" in
  all) setup; prepare; smoke; vlm; clip; bundle;;
  setup) setup;;
  prepare) prepare;;
  smoke) smoke;;
  vlm) vlm;;
  clip) clip;;
  bundle) bundle;;
  backup) backup;;
esac
