from pathlib import Path


def load(path: Path | None):
    # TODO (extra credit): Implement a BigNet that uses in
    # average less than 4 bits per parameter (<9MB)
    # Make sure the network retains some decent accuracy
    import torch

    from .bignet import BIGNET_DIM, LayerNorm

    group_size = 64

    def quantize_3bit(x: torch.Tensor):
        assert x.dim() == 1
        assert x.numel() % group_size == 0
        x = x.view(-1, group_size)
        x_min = x.min(dim=-1, keepdim=True).values
        x_max = x.max(dim=-1, keepdim=True).values
        scale = (x_max - x_min) / 7
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = ((x - x_min) / scale).round().clamp_(0, 7).to(torch.int32)
        q = q.view(-1, 8)
        packed = torch.empty(q.size(0), 3, dtype=torch.uint8, device=q.device)
        packed[:, 0] = (q[:, 0] | (q[:, 1] << 3) | ((q[:, 2] & 0x3) << 6)).to(torch.uint8)
        packed[:, 1] = (((q[:, 2] >> 2) & 0x1) | (q[:, 3] << 1) | (q[:, 4] << 4) | ((q[:, 5] & 0x1) << 7)).to(torch.uint8)
        packed[:, 2] = (((q[:, 5] >> 1) & 0x3) | (q[:, 6] << 2) | (q[:, 7] << 5)).to(torch.uint8)
        return packed.view(-1, group_size * 3 // 8), x_min.to(torch.float16), scale.to(torch.float16)

    def dequantize_3bit(packed: torch.Tensor, x_min: torch.Tensor, scale: torch.Tensor):
        p = packed.view(-1, 3).to(torch.int32)
        q = torch.empty(p.size(0), 8, dtype=torch.int32, device=p.device)
        q[:, 0] = p[:, 0] & 0x7
        q[:, 1] = (p[:, 0] >> 3) & 0x7
        q[:, 2] = ((p[:, 0] >> 6) & 0x3) | ((p[:, 1] & 0x1) << 2)
        q[:, 3] = (p[:, 1] >> 1) & 0x7
        q[:, 4] = (p[:, 1] >> 4) & 0x7
        q[:, 5] = ((p[:, 1] >> 7) & 0x1) | ((p[:, 2] & 0x3) << 1)
        q[:, 6] = (p[:, 2] >> 2) & 0x7
        q[:, 7] = (p[:, 2] >> 5) & 0x7
        q = q.view(-1, group_size).to(torch.float32)
        return (q * scale.to(torch.float32) + x_min.to(torch.float32)).view(-1)

    class Linear3Bit(torch.nn.Module):
        def __init__(self, in_features: int, out_features: int, bias: bool = True):
            super().__init__()
            self._shape = (out_features, in_features)
            n = out_features * in_features
            self.register_buffer(
                "weight_q3",
                torch.zeros(n // group_size, group_size * 3 // 8, dtype=torch.uint8),
                persistent=False,
            )
            self.register_buffer(
                "weight_min",
                torch.zeros(n // group_size, 1, dtype=torch.float16),
                persistent=False,
            )
            self.register_buffer(
                "weight_scale",
                torch.zeros(n // group_size, 1, dtype=torch.float16),
                persistent=False,
            )
            self._register_load_state_dict_pre_hook(Linear3Bit._load_state_dict_pre_hook, with_module=True)
            self.bias = None
            if bias:
                self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.float32), requires_grad=False)

        def _load_state_dict_pre_hook(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            if f"{prefix}weight" in state_dict:
                weight = state_dict[f"{prefix}weight"]
                del state_dict[f"{prefix}weight"]
                weight_q3, weight_min, weight_scale = quantize_3bit(weight.flatten())
                self.weight_q3.copy_(weight_q3)
                self.weight_min.copy_(weight_min)
                self.weight_scale.copy_(weight_scale)

        def forward(self, x: torch.Tensor):
            with torch.no_grad():
                weight = dequantize_3bit(self.weight_q3, self.weight_min, self.weight_scale).view(self._shape)
                return torch.nn.functional.linear(x, weight, self.bias)

    class LowerPrecisionBigNet(torch.nn.Module):
        class Block(torch.nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.model = torch.nn.Sequential(
                    Linear3Bit(channels, channels),
                    torch.nn.ReLU(),
                    Linear3Bit(channels, channels),
                    torch.nn.ReLU(),
                    Linear3Bit(channels, channels),
                )

            def forward(self, x):
                return self.model(x) + x

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Sequential(
                self.Block(BIGNET_DIM),
                LayerNorm(BIGNET_DIM),
                self.Block(BIGNET_DIM),
                LayerNorm(BIGNET_DIM),
                self.Block(BIGNET_DIM),
                LayerNorm(BIGNET_DIM),
                self.Block(BIGNET_DIM),
                LayerNorm(BIGNET_DIM),
                self.Block(BIGNET_DIM),
                LayerNorm(BIGNET_DIM),
                self.Block(BIGNET_DIM),
            )

        def forward(self, x):
            return self.model(x)

    net = LowerPrecisionBigNet()
    if path is not None:
        net.load_state_dict(torch.load(path, weights_only=True))
    return net
