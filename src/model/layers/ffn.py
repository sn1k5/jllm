import torch
from torch import nn
from torch.nn import functional as F


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # HF 权重里 gate_proj / up_proj 是分开的，这里合并成一次矩阵乘
        self.gate_up_proj = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        if config.hidden_act != "silu":
            raise ValueError("only support silu activation")

    def forward(self, x: torch.Tensor):
        gate, up = self.gate_up_proj(x).chunk(2, -1)
        return self.down_proj(F.silu(gate) * up)
