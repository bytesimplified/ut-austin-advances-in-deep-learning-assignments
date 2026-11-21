from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image

from .autoregressive import Autoregressive
from .bsq import Tokenizer


class Compressor:
    def __init__(self, tokenizer: Tokenizer, autoregressive: Autoregressive):
        super().__init__()
        self.tokenizer = tokenizer
        self.autoregressive = autoregressive

    def compress(self, x: torch.Tensor) -> bytes:
        """
        Compress the image into a torch.uint8 bytes stream (1D tensor).

        Use arithmetic coding.
        """
        self.tokenizer.eval()
        self.autoregressive.eval()
        device = next(self.autoregressive.parameters()).device

        with torch.inference_mode():
            tokens = self.tokenizer.encode_index(x.to(device))
            if tokens.dim() == 2:
                tokens_batched = tokens[None]
            else:
                tokens_batched = tokens
            symbols_tensor = tokens_batched.reshape(-1).long()
            symbols = symbols_tensor.cpu().numpy()
            fast_path = all(
                hasattr(self.autoregressive, name)
                for name in (
                    "position_embedding",
                    "token_embedding",
                    "context_norm",
                    "context_project",
                    "gru",
                    "norm",
                    "output",
                )
            )
            if not fast_path:
                logits, _ = self.autoregressive(tokens_batched.long())
                logits = logits.reshape(-1, logits.shape[-1])

        total = 1 << 16
        max_code = (1 << 32) - 1
        half = 1 << 31
        quarter = 1 << 30
        three_quarters = 3 << 30
        low, high = 0, max_code
        pending = 0
        bits = []

        def cumulative_frequencies(logit):
            probs = torch.softmax(logit.float(), dim=-1).double().cpu().numpy()
            frequencies = np.floor(probs * (total - probs.size)).astype(np.int64) + 1
            frequencies[int(np.argmax(probs))] += total - int(frequencies.sum())
            cumulative = np.empty(frequencies.size + 1, dtype=np.int64)
            cumulative[0] = 0
            np.cumsum(frequencies, out=cumulative[1:])
            return cumulative

        def output_bit(bit):
            nonlocal pending
            bits.append(bit)
            bits.extend([1 - bit] * pending)
            pending = 0

        hidden = None
        previous = torch.zeros(1, 1, getattr(self.autoregressive, "d_latent", 128), device=device)
        context = torch.zeros_like(previous)
        for i, symbol in enumerate(symbols):
            if fast_path:
                with torch.inference_mode():
                    position = self.autoregressive.position_embedding(torch.tensor([i], device=device))[None]
                    context = context + previous
                    context_input = self.autoregressive.context_project(self.autoregressive.context_norm(context))
                    output, hidden = self.autoregressive.gru(previous + position + context_input, hidden)
                    logit = self.autoregressive.output(self.autoregressive.norm(output[:, 0]))[0]
            else:
                logit = logits[i]
            cumulative = cumulative_frequencies(logit)
            code_range = high - low + 1
            high = low + (code_range * int(cumulative[symbol + 1]) // total) - 1
            low = low + (code_range * int(cumulative[symbol]) // total)

            while True:
                if high < half:
                    output_bit(0)
                elif low >= half:
                    output_bit(1)
                    low -= half
                    high -= half
                elif low >= quarter and high < three_quarters:
                    pending += 1
                    low -= quarter
                    high -= quarter
                else:
                    break
                low = (low << 1) & max_code
                high = ((high << 1) | 1) & max_code

            if fast_path:
                with torch.inference_mode():
                    previous = self.autoregressive.token_embedding(symbols_tensor[i : i + 1])[:, None]

        pending += 1
        output_bit(0 if low < quarter else 1)
        while len(bits) % 8:
            bits.append(0)
        return bytes(sum(bits[i + j] << (7 - j) for j in range(8)) for i in range(0, len(bits), 8))

    def decompress(self, x: bytes) -> torch.Tensor:
        """
        Decompress a tensor into a PIL image.
        You may assume the output image is 150 x 100 pixels.
        """
        self.tokenizer.eval()
        self.autoregressive.eval()
        device = next(self.autoregressive.parameters()).device

        with torch.inference_mode():
            dummy = torch.zeros(1, 100, 150, 3, device=device)
            token_shape = self.tokenizer.encode_index(dummy).shape[1:]
        n_symbols = token_shape[0] * token_shape[1]
        n_tokens = getattr(self.autoregressive, "n_tokens", 2**10)

        total = 1 << 16
        max_code = (1 << 32) - 1
        half = 1 << 31
        quarter = 1 << 30
        three_quarters = 3 << 30
        bit_position = 0

        def read_bit():
            nonlocal bit_position
            if bit_position >= len(x) * 8:
                bit_position += 1
                return 0
            value = (x[bit_position // 8] >> (7 - bit_position % 8)) & 1
            bit_position += 1
            return value

        def cumulative_frequencies(logit):
            probs = torch.softmax(logit.float(), dim=-1).double().cpu().numpy()
            frequencies = np.floor(probs * (total - probs.size)).astype(np.int64) + 1
            frequencies[int(np.argmax(probs))] += total - int(frequencies.sum())
            cumulative = np.empty(frequencies.size + 1, dtype=np.int64)
            cumulative[0] = 0
            np.cumsum(frequencies, out=cumulative[1:])
            return cumulative

        low, high, code = 0, max_code, 0
        for _ in range(32):
            code = ((code << 1) | read_bit()) & max_code

        decoded = torch.zeros(n_symbols, dtype=torch.long, device=device)
        hidden = None
        previous = torch.zeros(1, 1, getattr(self.autoregressive, "d_latent", 128), device=device)
        context = torch.zeros_like(previous)
        fast_path = all(
            hasattr(self.autoregressive, name)
            for name in (
                "position_embedding",
                "token_embedding",
                "context_norm",
                "context_project",
                "gru",
                "norm",
                "output",
            )
        )

        with torch.inference_mode():
            for i in range(n_symbols):
                if fast_path:
                    position = self.autoregressive.position_embedding(torch.tensor([i], device=device))[None]
                    context = context + previous
                    context_input = self.autoregressive.context_project(self.autoregressive.context_norm(context))
                    output, hidden = self.autoregressive.gru(previous + position + context_input, hidden)
                    logit = self.autoregressive.output(self.autoregressive.norm(output[:, 0]))[0]
                else:
                    partial = decoded.view(1, *token_shape)
                    logits, _ = self.autoregressive(partial)
                    logit = logits.reshape(-1, n_tokens)[i]

                cumulative = cumulative_frequencies(logit)
                code_range = high - low + 1
                value = ((code - low + 1) * total - 1) // code_range
                symbol = int(np.searchsorted(cumulative, value, side="right") - 1)
                symbol = max(0, min(symbol, n_tokens - 1))
                decoded[i] = symbol

                high = low + (code_range * int(cumulative[symbol + 1]) // total) - 1
                low = low + (code_range * int(cumulative[symbol]) // total)

                while True:
                    if high < half:
                        pass
                    elif low >= half:
                        low -= half
                        high -= half
                        code -= half
                    elif low >= quarter and high < three_quarters:
                        low -= quarter
                        high -= quarter
                        code -= quarter
                    else:
                        break
                    low = (low << 1) & max_code
                    high = ((high << 1) | 1) & max_code
                    code = ((code << 1) | read_bit()) & max_code

                if fast_path:
                    previous = self.autoregressive.token_embedding(decoded[i : i + 1])[:, None]

            tokens = decoded.view(*token_shape)
            return self.tokenizer.decode_index(tokens)


def compress(tokenizer: Path, autoregressive: Path, image: Path, compressed_image: Path):
    """
    Compress images using a pre-trained model.

    tokenizer: Path to the tokenizer model.
    autoregressive: Path to the autoregressive model.
    images: Path to the image to compress.
    compressed_image: Path to save the compressed image tensor.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk_model = cast(Tokenizer, torch.load(tokenizer, weights_only=False).to(device))
    ar_model = cast(Autoregressive, torch.load(autoregressive, weights_only=False).to(device))
    cmp = Compressor(tk_model, ar_model)

    x = torch.tensor(np.array(Image.open(image)), dtype=torch.uint8, device=device)
    cmp_img = cmp.compress(x.float() / 255.0 - 0.5)
    with open(compressed_image, "wb") as f:
        f.write(cmp_img)


def decompress(tokenizer: Path, autoregressive: Path, compressed_image: Path, image: Path):
    """
    Decompress images using a pre-trained model.

    tokenizer: Path to the tokenizer model.
    autoregressive: Path to the autoregressive model.
    compressed_image: Path to the compressed image tensor.
    images: Path to save the image to compress.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk_model = cast(Tokenizer, torch.load(tokenizer, weights_only=False).to(device))
    ar_model = cast(Autoregressive, torch.load(autoregressive, weights_only=False).to(device))
    cmp = Compressor(tk_model, ar_model)

    with open(compressed_image, "rb") as f:
        cmp_img = f.read()

    x = cmp.decompress(cmp_img)
    img = Image.fromarray(((x + 0.5) * 255.0).clamp(min=0, max=255).byte().cpu().numpy())
    img.save(image)


if __name__ == "__main__":
    from fire import Fire

    Fire({"compress": compress, "decompress": decompress})
