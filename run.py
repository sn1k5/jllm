from __future__ import annotations
import argparse
import time
from pathlib import Path

from config import EngineConfig, load_config, merge_cli
from engine import Engine

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "enforce_eager": True,
    "dtype": "auto",
}

MODEL_PATH = r"C:\Users\admin\Desktop\Learn\LearnAi\LearnAiInfra\weights\qwen3_0.6b"

def run(cfg: dict) -> None:
    model_path = MODEL_PATH
    engine = Engine(
        EngineConfig(
            model=str(model_path),
            enforce_eager=cfg["enforce_eager"],
            dtype=cfg["dtype"],
        ),
    )
    prompt = cfg["prompt"]
    print(f"prompt: {prompt}\n{prompt}", end="" ,flush=True)
    start = time.perf_counter()
    n = 0
    for text, count in engine.generate(
        prompt,
        max_new_tokens=cfg["max_new_tokens"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        top_k=cfg["top_k"],
    ):
        print(text, end="", flush=True)
        n+=count

    elapsed = time.perf_counter() - start
    print(f"\n\n{n} tokens in {elapsed:.2f}s ({n / elapsed:.1f} tok/s)")


def main() -> None:
    p = argparse.ArgumentParser(description="vllm-v0 基础推理")
    p.add_argument("--config", default=None, help="YAML 配置文件路径")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--download", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    config_path = Path(args.config) if args.config else Path(__file__).parent / "config.yaml"
    cfg = load_config(config_path, DEFAULTS)
    merge_cli(
        cfg,
        args,
        ("model", "prompt", "max_new_tokens", "temperature", "top_p", "top_k")
    )
    run(cfg)

if __name__ == "__main__":
    main()