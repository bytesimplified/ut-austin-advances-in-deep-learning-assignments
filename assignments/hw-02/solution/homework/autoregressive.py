import abc

import torch


def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "AutoregressiveModel"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


class Autoregressive(abc.ABC):
    """
    Base class for all autoregressive models.
    Implement a specific model below.
    """

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Take a tensor x (B, h, w) if integers as input.
        Produce a probability over the next token as an output (B, h, w, n_token).
        Make sure the model is auto-regressive:
          - The first output result[:, 0, 0] does not depend on any input
          - The second output result[:, 0, 1] depends only on x[:, 0, 0]
          - etc.

        Hint 1: Flatten the tensor into a sequence.
        Hint 2: A positional embedding can help, but is not required.
        Hint 3: You need to shift the input sequence by 1 position. Do this after embedding the
                values, and before passing them through your model. (torch.concat or
                torch.nn.ConstantPad1d both work)
        """

    def generate(self, B: int = 1, h: int = 20, w: int = 30, device=None) -> torch.Tensor:  # noqa
        """
        Use your generative model to produce B new token images of size (B, h, w) and type (int/long).
        """


class AutoregressiveModel(torch.nn.Module, Autoregressive):
    """
    Implement an auto-regressive model.
    The input is a set of patch tokens (integers), the output is an image of probability.
    You need to implicitly shift your inputs by one position in the forward pass.
    Make sure n_tokens matches your BSQ dimension (2**codebook_bits_).

    Hint: You will need the torch.nn.Embedding function
    Hint: You can use torch.nn.TransformerEncoderLayer if you'd like
    Hint: You can complete this homework without using positional embeddings
    """

    def __init__(self, d_latent: int = 128, n_tokens: int = 2**10):
        super().__init__()
        self.d_latent = d_latent
        self.n_tokens = n_tokens
        self.token_embedding = torch.nn.Embedding(n_tokens, d_latent)
        self.position_embedding = torch.nn.Embedding(2048, d_latent)
        self.context_norm = torch.nn.LayerNorm(d_latent)
        self.context_project = torch.nn.Linear(d_latent, d_latent)
        self.gru = torch.nn.GRU(
            d_latent,
            2 * d_latent,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.norm = torch.nn.LayerNorm(2 * d_latent)
        self.output = torch.nn.Linear(2 * d_latent, n_tokens)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = x.shape[0]
        shape = x.shape[1:]
        x = x.reshape(batch_size, -1).long()
        embeddings = self.token_embedding(x)
        start = embeddings.new_zeros(batch_size, 1, self.d_latent)
        embeddings = torch.cat((start, embeddings[:, :-1]), dim=1)
        positions = torch.arange(embeddings.shape[1], device=x.device)
        context = self.context_norm(torch.cumsum(embeddings, dim=1))
        embeddings = embeddings + self.position_embedding(positions)[None] + self.context_project(context)
        if self.training:
            hidden, _ = self.gru(embeddings)
        else:
            layer_input = embeddings
            for layer in range(self.gru.num_layers):
                weight_ih = getattr(self.gru, f"weight_ih_l{layer}")
                weight_hh = getattr(self.gru, f"weight_hh_l{layer}")
                bias_ih = getattr(self.gru, f"bias_ih_l{layer}")
                bias_hh = getattr(self.gru, f"bias_hh_l{layer}")
                h = layer_input.new_zeros(batch_size, self.gru.hidden_size)
                outputs = []
                for t in range(layer_input.shape[1]):
                    gates_i = torch.nn.functional.linear(layer_input[:, t], weight_ih, bias_ih)
                    gates_h = torch.nn.functional.linear(h, weight_hh, bias_hh)
                    i_r, i_z, i_n = gates_i.chunk(3, dim=-1)
                    h_r, h_z, h_n = gates_h.chunk(3, dim=-1)
                    reset = torch.sigmoid(i_r + h_r)
                    update = torch.sigmoid(i_z + h_z)
                    candidate = torch.tanh(i_n + reset * h_n)
                    h = (1 - update) * candidate + update * h
                    outputs.append(h)
                layer_input = torch.stack(outputs, dim=1)
            hidden = layer_input
        logits = self.output(self.norm(hidden))
        return logits.view(batch_size, *shape, self.n_tokens), {}

    def generate(self, B: int = 1, h: int = 30, w: int = 20, device=None) -> torch.Tensor:  # noqa
        if device is None:
            device = next(self.parameters()).device
        n = h * w
        tokens = torch.zeros(B, n, dtype=torch.long, device=device)
        hidden = None
        previous = torch.zeros(B, 1, self.d_latent, device=device)
        context = torch.zeros_like(previous)
        for i in range(n):
            position = self.position_embedding(torch.tensor([i], device=device))[None]
            context = context + previous
            context_input = self.context_project(self.context_norm(context))
            output, hidden = self.gru(previous + position + context_input, hidden)
            logits = self.output(self.norm(output[:, 0]))
            probs = torch.softmax(logits / 0.9, dim=-1)
            token = torch.multinomial(probs, 1).squeeze(-1)
            tokens[:, i] = token
            previous = self.token_embedding(token)[:, None]
        return tokens.view(B, h, w)
