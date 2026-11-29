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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--utid", required=True)
    p.add_argument("--stage", choices=("all","prepare","vlm","clip","bundle"), default="all")
    p.add_argument("--frames", type=int, default=1800)
    p.add_argument("--qa-limit", type=int, default=18000)
    p.add_argument("--caption-limit", type=int, default=30000)
    p.add_argument("--vlm-epochs", type=float, default=2)
    p.add_argument("--clip-epochs", type=float, default=2)
    p.add_argument("--vlm-batch", type=int, default=2)
    p.add_argument("--clip-batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--min-score", type=float, default=105)
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.utid):
        raise ValueError("Invalid UT ID")
    os.chdir(ROOT)
    if args.stage in ("all","prepare"):
        run("-m","homework.build_training_data","--frames",args.frames,
            "--qa-limit",args.qa_limit,"--caption-limit",args.caption_limit)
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
        run("bundle.py", stage, args.utid)
        out = ROOT / (args.utid + ".zip")
        if out.stat().st_size >= 50_000_000:
            raise RuntimeError(f"Submission exceeds 50 MB: {out.stat().st_size} bytes")
        with ZipFile(out) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f"Corrupt ZIP entry {bad}")
        result = subprocess.run([sys.executable,"-u","-m","grader",out.name,"-v","--disable_color"],
                                cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                text=True,check=True)
        print(result.stdout)
        (ROOT/"hw4_grader.log").write_text(result.stdout,encoding="utf-8")
        match = re.search(r"Total\s+(\d+(?:\.\d+)?)\s*/\s*100",result.stdout)
        if not match or float(match.group(1)) < args.min_score:
            raise RuntimeError(f"ZIP created at {out}, but score target {args.min_score}/100 not verified")
        print(f"Verified submission: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
