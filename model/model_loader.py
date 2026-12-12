import torch
from torch import nn
from contextlib import contextmanager

from safetensors import safe_open
from pathlib import Path
import json
from .qwen3model import Qwen3ForCausalLM
import copy

model_dir = r"C:\Users\admin\Desktop\Learn\LearnAi\LearnAiInfra\weights\qwen3_0.6b"


def safetensors_weights_iterator(model_dir):
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    files = (
        [
            model_dir / name
            for name in sorted(
                set(json.loads(index.read_text())["weight_map"].values())
            )
        ]  # why sorted: filename like model-00001-of-00004.safetensors
        if (model_dir / "model.safetensors.index.json").exists()
        else sorted(model_dir.glob("*.safetensors"))
    )
    if not files:
        raise FileNotFoundError(f"No safetensors weights in {model_dir}")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as shard: # shard equals a .safetensors file
            for name in shard.keys():
                yield name, shard.get_tensor(name)


@torch.no_grad()
def load_weights(model, weights):
    parameters = dict(
        model.named_parameters()
    )  # nn.Module.named_parameters() -> (name, Parameter)
    loaded, shards = set(), {} # shards: dict to record fused params
    layer = model.model.layers[0]
    attention, intermediate_size = layer.self_attn, layer.mlp.down_proj.in_features
    slices = {
        "q_proj": ("qkv_proj", 0, attention.q_size),
        "k_proj": ("qkv_proj", attention.q_size, attention.kv_size),
        "v_proj": (
            "qkv_proj",
            attention.q_size + attention.kv_size,
            attention.kv_size,
        ),
        "gate_proj": ("gate_up_proj", 0, intermediate_size),
        "up_proj": ("gate_up_proj", intermediate_size, intermediate_size),
    }
    groups = {}
    for projection, (fused, _, _) in slices.items():
        groups.setdefault(fused, set()).add(projection) # groups: {"qkv_proj"(fused): "q_proj","k_proj","v_proj"(projection),"gate_up_proj": "gate_proj","up_proj"}
    for name, tensor in weights:
        stem, _, field = name.rpartition(".")  # like: model.layers.0.self_attn.q_proj(stem).weight(field)
        parent, _, projection = stem.rpartition(".")  # like: model.layers.0.self_attn(parent).q_proj(projection)
        target = name
        if projection in slices:
            fused, offset, size = slices[projection]
            target = f"{parent}.{fused}.{field}"
            parameter = parameters[target][offset : offset + size]
            shards.setdefault(target, set()).add(projection)
        elif name in parameters:
            parameter = parameters[name]
        else:
            continue
        if parameter.shape != tensor.shape:
            raise ValueError(f"Wrong checkpoint shape for {name}")
        parameter.copy_(tensor)
        if projection not in slices:
            loaded.add(target)
    loaded.update(
        target
        for target, seen in shards.items()
        if len(seen) == len(groups[target.split(".")[-2]])
    )
    missing = parameters.keys() - loaded
    if missing:
        raise ValueError(f"Missing checkpoint weight: {sorted(missing)}")


@contextmanager
def init_context(dtype, device):
    prev_dtype = (
        torch.get_default_dtype()
    )  #  PyTorch default float dtype -> torch.float32
    Linear, embedding = nn.Linear.reset_parameters, nn.Embedding.reset_parameters
    torch.set_default_dtype(dtype)
    # 跳过随机初始化：模块构造时 reset_parameters 会做 kaiming 初始化并占内存，而这些权重马上会被预训练权重覆盖
    nn.Linear.reset_parameters = lambda self: None
    nn.Embedding.reset_parameters = lambda self: None
    try:
        with torch.device(device):
            yield
    finally:
        torch.set_default_dtype(prev_dtype)
        nn.Linear.reset_parameters, nn.Embedding.reset_parameters = Linear, embedding


def load_model(config, dtype, device):
    hf = copy.copy(config.hf_config)
    hf.max_position_embeddings = min(config.context_len, hf.max_position_embeddings)
    with init_context(dtype, device):
        model = Qwen3ForCausalLM(hf)
    load_weights(model, safetensors_weights_iterator(config.model))
    return (
        model.eval()
    )  # equals return model and model.eval() explanation: model.eval() equals nn.Module.train(False)
