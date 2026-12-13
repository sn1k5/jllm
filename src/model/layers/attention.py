import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        org_type = x.dtype
        x32 = x.float()
        if residual is not None:
            x32 = x32 + residual.float()
            residual = x32
        rms = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        x_normed = x32 * rms
        out32 = x_normed * self.weight.float()
        out = out32.to(org_type)
        return (out, residual) if residual is not None else out


class Attention(nn.Module):
    def __init__(self, num_heads: int, head_dims: int, num_kv_heads: int):
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divided by num_kv_heads")
        self.num_heads = num_heads
        self.head_dims = head_dims
        self.num_kv_heads = num_kv_heads
        self.scaling = head_dims ** (-0.5)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=self.scaling,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        return out.transpose(1, 2).contiguous()


class RotaryEmbedding(nn.Module):
    def __init__(self, head_size, rotary_dim, max_position_embeddings, base):
        super().__init__()
        if not 0 < rotary_dim <= head_size or rotary_dim % 2:
            raise ValueError(
                "rotary_dim must be positive, even and no larger than head_size"
            )
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        frequencies = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        angles = torch.outer(
            torch.arange(max_position_embeddings, dtype=torch.float32), frequencies
        )
        self.register_buffer(
            "cos_sin_cache",
            torch.cat((angles.cos(), angles.sin()), -1),
            persistent=False,
        )  # persitent=True means saveto checkpoint

    def _apply(self, fn, recurse=True): # 保留精度fp32，防止默认行为转成bf16
        cache = self.cos_sin_cache
        super()._apply(fn, recurse)
        self.cos_sin_cache = cache.to(device=self.cos_sin_cache.device)
        return self

    @classmethod
    def from_config(cls, config):
        parameters = (
            getattr(config, "rope_parameters", None)
            or getattr(config, "rope_scaling", None)
            or {}
        )
        if parameters.get("rope_type", parameters.get("type", "default")) != "default":
            raise ValueError("only support default RoPE")
        head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        theta = parameters.get("rope_theta", getattr(config, "rope_theta", 1_000_000))
        return cls(head_dim, head_dim, config.max_position_embeddings, theta)

    def forward(self, positions, query, key):
        cache = self.cos_sin_cache.index_select(
            0, positions.reshape(-1)
        ).to(query.dtype)
        cos, sin = (t.unsqueeze(-2) for t in cache.chunk(2, -1))

        def rotate(x):
            shape = x.shape
            x = x.reshape(positions.numel(), -1, self.head_size)
            first, second = x[..., : self.rotary_dim].chunk(2, -1)
            rotated = torch.cat(
                (first * cos - second * sin, first * sin + second * cos), -1
            )
            return torch.cat((rotated, x[..., self.rotary_dim :]), -1).reshape(shape)

        return rotate(query), rotate(key)


class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_id=0):
        super().__init__()
        self.head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self.num_heads, self.num_kv_heads = (
            config.num_attention_heads,
            config.num_key_value_heads,
        )
        self.qkv_proj = nn.Linear(
            config.hidden_size,
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.q_size, self.kv_size = (
            self.num_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
        )
        self.attn = Attention(self.num_heads, self.head_dim, self.num_kv_heads)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, rotary_emb):
        q, k, v = self.qkv_proj(hidden_states).split(
            [self.q_size, self.kv_size, self.kv_size], -1
        )
        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = rotary_emb(positions, q, k)
        return self.o_proj(self.attn(q, k, v).flatten(-2))
