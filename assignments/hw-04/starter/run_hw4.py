"""Train HW4 models in stages and verify a compact, original-grader-compatible submission."""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *map(str,args)], cwd=ROOT, check=True)


def verify_grade(log, returncode, min_score):
    if returncode or re.search(r"\[ERROR\s", log) or "Traceback (most recent call last)" in log:
        raise RuntimeError("Grader execution failed; inspect hw4_grader.log")
    scores = re.findall(r"Total\s+(\d+(?:\.\d+)?)\s*/\s*100", log)
    accuracies = re.findall(r"Testing accuracy is:\s*([0-9.]+)", log)
    if len(scores) != 1 or len(accuracies) != 2:
        raise RuntimeError("Incomplete grader result; both model accuracies and a total are required")
    score = float(scores[0])
    if score < min_score:
        raise RuntimeError(f"Score target {min_score}/100 not verified (got {score}); ZIP and log retained")
    return score


def create_submission(utid):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", utid):
        raise ValueError("Invalid UT ID")
    hw = ROOT / "homework"
    keep = {"vlm_model": {"adapter_config.json","adapter_model.safetensors"},
            "clip_model": {"adapter_config.json","adapter_model.safetensors","additional_weights.pt"}}
    for name, filenames in keep.items():
        for filename in filenames:
            if not (hw/name/filename).is_file():
                raise FileNotFoundError(hw/name/filename)
    # Stage only source and the final required adapter files. Never include data,
    # optimizer state, TensorBoard logs or previous runs. Preserve originals.
    stage = ROOT / ".submission_stage" / "homework"
    if stage.parent.exists():
        shutil.rmtree(stage.parent)
    stage.mkdir(parents=True)
    for f in hw.glob("*.py"):
        shutil.copy2(f, stage/f.name)
    for name, filenames in keep.items():
        (stage/name).mkdir()
        for filename in filenames:
            shutil.copy2(hw/name/filename, stage/name/filename)
    run("bundle.py", stage, utid)
    out = ROOT / (utid + ".zip")
    if out.stat().st_size >= 50_000_000:
        raise RuntimeError(f"Submission exceeds 50 MB: {out.stat().st_size} bytes")
    with ZipFile(out) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Corrupt ZIP entry {bad}")
    with ZipFile(out) as z:
        files = [n for n in z.namelist() if not n.endswith("/")]
        if not files or any(not n.startswith("homework/") for n in files):
            raise RuntimeError("Unexpected ZIP layout")
        if any("checkpoint-" in n or "tensorboard" in n for n in files):
            raise RuntimeError("Unexpected training artifact in ZIP")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--utid", required=True)
    p.add_argument("--stage", choices=("all","prepare","smoke","vlm","clip","bundle"), default="all")
    p.add_argument("--frames", type=int, default=1800)
    p.add_argument("--qa-limit", type=int, default=18000)
    p.add_argument("--caption-limit", type=int, default=30000)
    p.add_argument("--vlm-epochs", type=float, default=2)
    p.add_argument("--clip-epochs", type=float, default=2)
    p.add_argument("--vlm-batch", type=int, default=2)
    p.add_argument("--clip-batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--min-score", type=float, default=105)
    p.add_argument("--smoke-steps", type=int, default=8)
    p.add_argument("--skip-smoke", action="store_true", help="Only after smoke checks already passed")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.utid):
        raise ValueError("Invalid UT ID")
    if args.smoke_steps < 1:
        p.error("--smoke-steps must be positive")
    os.chdir(ROOT)
    if args.stage in ("all","prepare"):
        run("-m","homework.build_training_data","--frames",args.frames,
            "--qa-limit",args.qa_limit,"--caption-limit",args.caption_limit)
    if args.stage == "smoke" or (args.stage == "all" and not args.skip_smoke):
        run("-m","unittest","discover","-s","tests","-v")
        run("-m","homework.finetune","train","--output_dir","_smoke_vlm",
            "--max_steps",args.smoke_steps,"--per_device_train_batch_size",args.vlm_batch,
            "--gradient_accumulation_steps",1,"--num_workers",0)
        run("-m","homework.clip","train","--output_dir","_smoke_clip",
            "--max_steps",args.smoke_steps,"--per_device_train_batch_size",args.clip_batch,
            "--gradient_accumulation_steps",1,"--num_workers",0)
        run("gpu_smoke.py")
    if args.stage in ("all","vlm"):
        run("-m","homework.finetune","train","--output_dir","vlm_model",
            "--num_train_epochs",args.vlm_epochs,"--per_device_train_batch_size",args.vlm_batch,
            "--gradient_accumulation_steps",4,"--learning_rate",0.0001,"--num_workers",args.workers)
        run("-m","homework.finetune","test","vlm_model")
    if args.stage in ("all","clip"):
        run("-m","homework.clip","train","--output_dir","clip_model",
            "--num_train_epochs",args.clip_epochs,"--per_device_train_batch_size",args.clip_batch,
            "--gradient_accumulation_steps",1,"--learning_rate",0.0002,"--num_workers",args.workers)
        run("-m","homework.clip","test","clip_model")
    if args.stage in ("all","bundle"):
        out = create_submission(args.utid)
        result = subprocess.run([sys.executable,"-u","-m","grader",out.name,"-v","--disable_color"],
                                cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                text=True)
        print(result.stdout)
        (ROOT/"hw4_grader.log").write_text(result.stdout,encoding="utf-8")
        verify_grade(result.stdout, result.returncode, args.min_score)
        print(f"Verified submission: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
