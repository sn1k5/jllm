from __future__ import annotations
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field
import os
from transformers import AutoConfig, PretrainedConfig

import yaml


def load_config(path: Path, defaults: dict) -> dict:
    cfg = {}
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    out = dict(defaults)
    for k, v in cfg.items():
        if k in out:
            out[k] = v
    return out


def merge_cli(cfg: dict, args: Any, keys: tuple[str, ...]):
    for key in keys:
        if (v := getattr(args, key, None)) is not None:
            cfg[key] = v


@dataclass
class EngineConfig:
    model: str
    context_len: int = 2048
    enforce_eager: bool = True
    dtype: str = "auto"
    hf_config: PretrainedConfig = field(init=False)

    def __post_init__(self) -> None:
        self.model = os.path.expanduser(self.model)
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
        if not 0 < self.context_len <= self.hf_config.max_position_embeddings:
            raise ValueError(
                "context_len must be positive and within the model position limit"
            )
