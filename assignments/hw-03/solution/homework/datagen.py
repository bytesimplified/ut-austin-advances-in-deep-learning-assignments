def generate_dataset(
    output_json: str,
    oversample: int = 16,
    temperature: float = 0.7,
    batch_size: int = 8,
    samples_per_round: int = 4,
):
    """Batched, GPU-friendly rejection sampling with resumable local checkpoints."""
    import json
    import math
    import os
    from pathlib import Path

    import torch
    from tqdm.auto import tqdm

    from .cot import CoTModel
    from .data import Dataset, is_answer_valid

    output_path = Path(output_json)
    if not output_path.is_absolute() and output_path.parent == Path("."):
        output_path = Path(__file__).parent.parent / "data" / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_path.with_name(output_path.name + ".progress.json")

    dataset = Dataset("train")
    model = CoTModel("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    model.model.eval()
    if torch.cuda.is_available():
        print("RFT GPU:", torch.cuda.get_device_name(0), flush=True)

    if progress_path.exists():
        with progress_path.open() as f:
            state = json.load(f)
        results = state["results"]
        start = state["next_index"]
        print(f"Resuming at {start}/{len(dataset)} ({len(results)} accepted)", flush=True)
    else:
        results = []
        start = 0

    def save(next_index):
        # Atomic checkpoint: a crash cannot truncate the previous checkpoint.
        state = {"next_index": next_index, "results": results}
        temporary = progress_path.with_suffix(progress_path.suffix + ".tmp")
        with temporary.open("w") as f:
            json.dump(state, f)
        os.replace(temporary, progress_path)
        with output_path.open("w") as f:
            json.dump(results, f)

    def decode(prompts, n, temp):
        # Avoid accidental CUDA graphs during sampling, plus OOM retry on smaller batch.
        if not prompts:
            return []
        try:
            with torch.inference_mode():
                result = model.batched_generate(prompts, num_return_sequences=n, temperature=temp)
            return result
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(prompts) > 1:
                middle = len(prompts) // 2
                return decode(prompts[:middle], n, temp) + decode(prompts[middle:], n, temp)
            if n > 1:
                a = n // 2
                b = n - a
                return [decode(prompts, a, temp)[0] + decode(prompts, b, temp)[0]]
            raise

    step = max(1, batch_size)
    bar = tqdm(range(start, len(dataset), step), desc="RFT GPU batches")
    for offset in bar:
        end = min(offset + step, len(dataset))
        items = [dataset[i] for i in range(offset, end)]
        questions = [item[0] for item in items]
        answers = [float(item[1]) for item in items]
        prompts = [model.format_prompt(question) for question in questions]
        selected = [None] * len(items)

        greedy = decode(prompts, 1, 0)
        for j, (texts, correct) in enumerate(zip(greedy, answers)):
            value = model.parse_answer(texts[0])
            if math.isfinite(value) and is_answer_valid(value, correct):
                selected[j] = texts[0]

        # Batch remaining questions in rounds. Each question gets at most `oversample` samples.
        for sample_offset in range(0, oversample, max(1, samples_per_round)):
            pending = [j for j, chosen in enumerate(selected) if chosen is None]
            if not pending:
                break
            n = min(max(1, samples_per_round), oversample - sample_offset)
            sampled = decode([prompts[j] for j in pending], n, temperature)
            for j, candidates in zip(pending, sampled):
                for candidate in candidates:
                    value = model.parse_answer(candidate)
                    if math.isfinite(value) and is_answer_valid(value, answers[j]):
                        selected[j] = candidate
                        break

        for (question, correct), generated in zip(items, selected):
            if generated is not None:
                results.append([question, correct, generated])
        save(end)
        bar.set_postfix(accepted=len(results))

    print(f"Saved {len(results)} accepted examples to {output_path}", flush=True)


if __name__ == "__main__":
    from fire import Fire

    Fire(generate_dataset)
