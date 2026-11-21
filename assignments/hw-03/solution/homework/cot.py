from .base_llm import BaseLLM


class CoTModel(BaseLLM):
    def format_prompt(self, question: str) -> str:
        """
        Take a question and convert it into a chat template. The LLM will likely answer much
        better if you provide a chat template. self.tokenizer.apply_chat_template can help here
        """

        messages = [
            {
                "role": "system",
                "content": (
                    "Solve unit conversions carefully. Be concise. Show the conversion factor and arithmetic, "
                    "then put only the final number inside <answer>...</answer>. "
                    "Useful facts: 1 kg=1000 g=2.20462 lb; 1 lb=16 oz; 1 metric ton=1000 kg; 1 US ton=2000 lb; "
                    "1 m=100 cm=1000 mm=3.28084 ft=39.3701 in=1.09361 yd; 1 mi=5280 ft=1.609344 km; "
                    "1 m/s=3.6 km/h=2.23694 mph=3.28084 ft/s; "
                    "1 L=1000 mL=1000 cm^3; 1 m^3=1000 L; 1 US gal=4 qt=8 pt=128 fl oz; 1 fl oz=29.5735 mL; "
                    "1 byte=8 bits and decimal kB/MB/GB use factors of 1000; "
                    "1 min=60 s, 1 h=60 min, 1 day=24 h, 1 week=7 days, 1 year=365.2422 days, 1 decade=10 years, 1 century=100 years."
                ),
            },
            {"role": "user", "content": "How many gram are there per 6 kg?"},
            {
                "role": "assistant",
                "content": "1 kg = 1000 g, so 6 * 1000 = 6000. <answer>6000</answer>",
            },
            {"role": "user", "content": "What is the measurement of 3 mi/h when converted into m/s?"},
            {
                "role": "assistant",
                "content": "1 mi/h = 0.44704 m/s, so 3 * 0.44704 = 1.34112. <answer>1.34112</answer>",
            },
            {"role": "user", "content": question},
        ]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def load() -> CoTModel:
    return CoTModel()


def test_model():
    from .data import Dataset, benchmark

    testset = Dataset("valid")
    model = CoTModel()
    benchmark_result = benchmark(model, testset, 100)
    print(f"{benchmark_result.accuracy=}  {benchmark_result.answer_rate=}")


if __name__ == "__main__":
    from fire import Fire

    Fire({"test": test_model, "load": load})
