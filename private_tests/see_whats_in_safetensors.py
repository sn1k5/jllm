from safetensors import safe_open

model_dir = r"C:\Users\admin\Desktop\Learn\LearnAi\LearnAiInfra\weights\qwen3_0.6b\model.safetensors"

with safe_open(model_dir, framework="pt", device="cpu") as f:
    for k in list(f.keys())[:20]:
        t = f.get_tensor(k)
        print(k, t.shape, t.dtype, t.device)
