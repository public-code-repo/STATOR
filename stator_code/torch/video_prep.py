import sys
from pathlib import Path
import torch
import paths
ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
import video_model
from safetensors.torch import save_file
ck = torch.load(ROOT/"models/self_forcing_dmd.pt", map_location="cpu", weights_only=True)
sd = ck["generator_ema"] if "generator_ema" in ck else ck["generator"]
sd = {k.removeprefix("model."): v for k, v in sd.items()}
names = {n for n, _ in video_model.build().named_parameters()}
missing, extra = names - sd.keys(), sd.keys() - names
print("keys", len(sd), "missing", sorted(missing)[:4], "extra", sorted(extra)[:4])
assert not missing
save_file({k: sd[k].to(torch.bfloat16).contiguous() for k in names}, str(ROOT/"models/self_forcing_bf16.safetensors"))
del ck, sd
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer
W = ROOT/"models/Wan2.1-T2V-1.3B"
te = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device=torch.device("cpu")).eval().requires_grad_(False)
te.load_state_dict(torch.load(W/"models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True))
tok = HuggingfaceTokenizer(name=str(W/"google/umt5-xxl"), seq_len=512, clean="whitespace")
scene = "A robot arm stands at a wooden table with a red cup, a green bottle, and a blue box in a bright kitchen. "
prompts = [scene + s for s in ("The robot arm moves slowly toward the table.", "The robot arm picks up the red cup.", "The robot arm picks up the green bottle.",
           "The robot arm pushes the blue box to the left.", "The robot arm turns to the right and stops.", "The robot arm moves up and waves.",
           "The robot arm knocks over the green bottle.", "The robot arm opens its gripper above the cup.", "The camera moves around the robot arm.")]
out = []
te = te.to("cuda")
for p in prompts:
    ids, mask = tok([p], return_mask=True, add_special_tokens=True)
    with torch.no_grad():
        c = te(ids.to("cuda"), mask.to("cuda"))
    n = int(mask.gt(0).sum()); c[0, n:] = 0.0
    out.append(c.to(torch.bfloat16).cpu())
torch.save({"prompts": prompts, "embeds": torch.cat(out)}, ROOT/"models/wan_prompts.pt")
print("prompts", torch.cat(out).shape)
