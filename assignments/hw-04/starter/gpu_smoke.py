"""Reload smoke adapters and exercise real inference using training images only."""
import gc
from pathlib import Path

import torch
from safetensors.torch import load_file

from homework.data import VQADataset, CaptionDataset
from homework.finetune import load as load_vlm
from homework.clip import load as load_clip, CaptionDatasetForTraining, clip_data_collator
from homework.base_vlm import BaseVLM

ROOT = Path(__file__).resolve().parent


def check_adapter(name):
    path = ROOT / "homework" / name / "adapter_model.safetensors"
    weights = load_file(str(path), device="cpu")
    if not weights or not all(torch.isfinite(x).all().item() for x in weights.values()):
        raise RuntimeError(f"{name}: missing or non-finite LoRA weights")
    b = [x for k,x in weights.items() if "lora_B" in k]
    if not b or not any(torch.count_nonzero(x).item() for x in b):
        raise RuntimeError(f"{name}: no nonzero LoRA updates; check precision and optimizer")
    print(f"{name}: saved finite, nonzero LoRA updates")


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU smoke check requires CUDA")
    for name in ("_smoke_vlm", "_smoke_clip"):
        check_adapter(name)
    data = VQADataset("train", max_samples=2)
    assert len(data) == 2
    vlm = load_vlm("_smoke_vlm")
    rows = [data[i] for i in range(len(data))]
    predictions = vlm.answer([x["image_path"] for x in rows], [x["question"] for x in rows])
    assert len(predictions) == len(rows) and all(isinstance(x,str) for x in predictions)
    print("VLM reload + batched inference:", predictions)
    del vlm
    gc.collect()
    torch.cuda.empty_cache()
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct")
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = load_clip("_smoke_clip")
    data = CaptionDatasetForTraining(CaptionDataset("train", max_samples=2), processor)
    assert len(data) == 2
    batch = clip_data_collator([data[i] for i in range(2)])
    args = {k:v.to("cuda") for k,v in batch.items()}
    image, text, scale = model(**args)
    assert image.shape == text.shape and image.shape[0] == 2
    assert all(torch.isfinite(x).all().item() for x in (image,text,scale))
    assert torch.allclose(image.float().norm(dim=-1), torch.ones(2,device="cuda"),atol=1e-4)
    print("CLIP reload + paired inference: finite normalized embeddings")
    # The grader sends one image and several candidate captions.
    args.pop("labels")
    args["pixel_values"] = args["pixel_values"][:1]
    image, text, scale = model(**args)
    assert (image @ text.T).shape == (1,2)
    print("GPU SMOKE PASSED: both models trained, saved, reloaded and ran inference")


if __name__ == "__main__":
    main()
