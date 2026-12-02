import json
from pathlib import Path
import torch
import vla_model as rt
from safetensors.torch import save_file
from alpamayo_r1 import helper
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from transformers import AutoProcessor
import transformers
import paths
ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
torch.set_grad_enabled(False)
model = AlpamayoR1.from_pretrained(str(ROOT/"models/Alpamayo-R1-10B"), config=rt.config(), dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
t = rt.tensors_of(model)
meta = rt.tensors_of(rt.build())
print("tensors", len(t), "only in meta", sorted(set(meta) - set(t))[:5], "only in checkpoint", sorted(set(t) - set(meta))[:5])
print({str(d): sum(v.numel() * v.element_size() for v in t.values() if v.dtype == d) / 2**30 for d in {v.dtype for v in t.values()}})
seen, out, alias = {}, {}, {}
for n, v in t.items():
    key = (v.data_ptr(), v.shape, v.dtype) if v.numel() else (n,)
    if key in seen: alias[n] = seen[key]
    else: seen[key] = n; out[n] = v.contiguous()
print("aliases", alias)
save_file(out, str(ROOT/"models/alpamayo_bf16.safetensors"))
json.dump(alias, open(ROOT/"models/alpamayo_alias.json", "w"))
import sys
frames = []
import numpy as np
from PIL import Image
files = [l.strip() for l in open(ROOT/'workloads/media/vla_frames.txt') if l.strip()]
for f in files:
    frames.append(torch.from_numpy(np.array(Image.open(f).convert("RGB").resize((1920, 1080)))).permute(2, 0, 1))
messages = helper.create_message(torch.stack(frames))
processor = AutoProcessor.from_pretrained(str(ROOT/"models/Qwen3-VL-2B-Instruct"), min_pixels=helper.MIN_PIXELS, max_pixels=helper.MAX_PIXELS)
processor.tokenizer = model.tokenizer
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, continue_final_message=True, return_dict=True, return_tensors="pt")
xyz = torch.zeros(1, 1, 16, 3); xyz[0, 0, :, 0] = torch.arange(-15, 1) * 0.8
rot = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 1, 16, 1, 1)
ids = model.fuse_traj_tokens(inputs["input_ids"], {"ego_history_xyz": xyz, "ego_history_rot": rot})
print("prompt tokens", ids.shape, "pixel", inputs["pixel_values"].shape, inputs["image_grid_thw"][:2].tolist())
torch.save({"input_ids": ids, "attention_mask": inputs["attention_mask"], "pixel_values": inputs["pixel_values"].to(torch.bfloat16), "image_grid_thw": inputs["image_grid_thw"],
            "xyz": xyz, "rot": rot}, ROOT/"models/vla_input.pt")
