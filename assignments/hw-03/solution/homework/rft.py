from .base_llm import BaseLLM
from .sft import test_model


def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "rft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm


def train_model(
    output_dir: str,
    **kwargs,
):
    # Reuse much of the SFT code here
    from pathlib import Path

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    from .data import Dataset
    from .sft import TokenizedDataset, format_example

    llm = BaseLLM()
    config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules="all-linear",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm.model = get_peft_model(llm.model, config)
    if torch.cuda.is_available():
        llm.model.enable_input_require_grads()

    rft_data = Dataset("rft")
    sft_data = Dataset("train")

    class MixedDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(sft_data) + len(rft_data)

        def __getitem__(self, idx):
            if idx < len(sft_data):
                question, answer = sft_data[idx]
                formatted = format_example(question, answer)
            else:
                question, _, reasoning = rft_data[idx - len(sft_data)]
                formatted = {"question": question, "answer": reasoning}
            from .sft import tokenize
            return tokenize(llm.tokenizer, **formatted)

    args = TrainingArguments(
        output_dir=output_dir,
        logging_dir=str(Path(output_dir) / "logs"),
        report_to="tensorboard",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=2e-3,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        num_train_epochs=10,
        per_device_train_batch_size=16,
        save_strategy="no",
        logging_steps=5,
        remove_unused_columns=False,
        **kwargs,
    )

    trainer = Trainer(model=llm.model, args=args, train_dataset=MixedDataset())
    trainer.train()
    llm.model.save_pretrained(output_dir)
    test_model(output_dir)


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})
