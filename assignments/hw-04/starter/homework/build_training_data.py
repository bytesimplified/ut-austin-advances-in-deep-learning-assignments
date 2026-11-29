"""Create balanced VQA and caption datasets from training metadata only."""
import argparse
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

from .generate_qa import generate_qa_pairs
from .generate_captions import generate_caption


def qa_kind(q):
    if q == "What kart is the ego car?":
        return "ego"
    if q == "What track is this?":
        return "track"
    if q == "How many karts are there in the scenario?":
        return "total"
    if q.startswith("How many"):
        return "direction_count"
    return "relative"


def cap_kind(c):
    if c.endswith(" is the ego car."):
        return "ego"
    if c.startswith("The track is "):
        return "track"
    if c.startswith("There are ") and c.endswith(("in the scene.", "in the scenario.")):
        return "total"
    if c.startswith("There are "):
        return "direction_count"
    return "relative"


def balanced(rows, limit, kind, label, rng):
    """Round-robin categories and answer/caption labels, without replacement."""
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[kind(row)][label(row)].append(row)
    groups = []
    for name, sub in sorted(buckets.items()):
        queues = []
        for items in sub.values():
            rng.shuffle(items)
            queues.append(deque(items))
        rng.shuffle(queues)
        groups.append((name, deque(queues)))
    groups = deque(groups)
    result = []
    while groups and len(result) < limit:
        name, queues = groups.popleft()
        q = queues.popleft()
        result.append(q.popleft())
        if q:
            queues.append(q)
        if queues:
            groups.append((name, queues))
    rng.shuffle(result)
    return result


def build(data_dir="data", frames=1800, qa_limit=18000, caption_limit=30000, seed=42):
    if qa_limit <= 0 or caption_limit <= 0:
        raise ValueError("Dataset limits must be positive")
    root = Path(data_dir)
    train = root / "train"
    rng = random.Random(seed)
    files = sorted(train.glob("*_info.json"))
    if not files:
        raise FileNotFoundError(f"No training metadata under {train}")
    rng.shuffle(files)
    if frames > 0:
        files = files[:frames]
    qa, captions = [], []
    skipped = 0
    views = 0
    for i, info in enumerate(files, 1):
        prefix = info.name.removesuffix("_info.json")
        for im in sorted(train.glob(prefix + "_*_im.jpg")):
            views += 1
            view = int(im.name.split("_")[1])
            ref = im.relative_to(root).as_posix()
            try:
                pairs = generate_qa_pairs(str(info), view)
                caps = generate_caption(str(info), view)
            except (KeyError, IndexError, ValueError, TypeError) as e:
                skipped += 1
                if skipped <= 5:
                    print("Invalid metadata", im.name, repr(e), flush=True)
                continue
            qa.extend(dict(x, image_file=ref) for x in pairs)
            captions.extend({"caption": c, "image_file": ref} for c in caps)
        if i % 100 == 0:
            print(f"{i}/{len(files)} frames: {len(qa)} QA, {len(captions)} captions", flush=True)
    if not qa or not captions:
        raise RuntimeError("No training labels generated; inspect metadata schema")
    if skipped > max(0, views//100):
        raise RuntimeError(f"Too many invalid metadata entries: {skipped}")
    qa = list({(x["image_file"], x["question"], x["answer"]): x for x in qa}.values())
    captions = list({(x["image_file"], x["caption"]): x for x in captions}.values())
    qa = balanced(qa, qa_limit, lambda x: qa_kind(x["question"]), lambda x: x["answer"], rng)
    positives = defaultdict(set)
    for row in captions:
        positives[row["image_file"]].add(row["caption"])
    captions = balanced(captions, caption_limit, lambda x: cap_kind(x["caption"]), lambda x: x["caption"], rng)
    for row in captions:
        row["positive_captions"] = sorted(positives[row["image_file"]])
    for rows, filename in ((qa, "generated_qa_pairs.json"), (captions, "generated_captions.json")):
        path = train / filename
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(rows), encoding="utf-8")
        temp.replace(path)
    print("QA:", len(qa), Counter(qa_kind(x["question"]) for x in qa))
    print("Captions:", len(captions), Counter(cap_kind(x["caption"]) for x in captions))
    return len(qa), len(captions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--frames", type=int, default=1800)
    parser.add_argument("--qa-limit", type=int, default=18000)
    parser.add_argument("--caption-limit", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    build(**vars(parser.parse_args()))
