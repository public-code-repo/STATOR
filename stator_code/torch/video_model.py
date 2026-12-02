import sys
import types
from pathlib import Path

import torch

import paths
REPO = Path(paths.ROOT) / "ext/Self-Forcing"
sys.path.insert(0, str(REPO))
for name in ("wan", "wan.modules"):
    module = types.ModuleType(name)
    module.__path__ = [str(REPO / name.replace(".", "/"))]
    sys.modules[name] = module

import torch.nn.functional as F
import wan.modules.model as wan_model
from utils.scheduler import FlowMatchScheduler
from wan.modules.causal_model import CausalWanModel, rope_params


def cross_attention(q, k, v, k_lens=None, **_):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).contiguous()


wan_model.flash_attention = cross_attention

LAYERS, HEADS, DIM, FRAME, FRAMES, BLOCK = 30, 12, 128, 1560, 21, 3
CONFIG = dict(model_type="t2v", text_len=512, in_dim=16, dim=1536, ffn_dim=8960, freq_dim=256, out_dim=16, num_heads=12, num_layers=30, eps=1e-6)
STEPS = [1000, 750, 500, 250]


def build():
    with torch.device("meta"):
        model = CausalWanModel(**CONFIG)
    d = DIM
    model.freqs = torch.cat([rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))], dim=1)
    model.num_frame_per_block = BLOCK
    return model.eval().requires_grad_(False)


class Generator:
    def __init__(self, model, rows, dtype=torch.bfloat16):
        self.model, self.rows, self.dtype = model, rows, dtype
        self.scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        steps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
        self.steps = steps[1000 - torch.tensor(STEPS, dtype=torch.long)]
        self.cache = [{"k": rows.tensors[2 * i], "v": rows.tensors[2 * i + 1],
                       "global_end_index": torch.tensor([0], dtype=torch.long, device="cuda"),
                       "local_end_index": torch.tensor([0], dtype=torch.long, device="cuda")} for i in range(LAYERS)]
        self.set_prompt(None)

    def set_prompt(self, embeds):
        self.embeds = embeds
        self.cross = [{"k": None, "v": None, "is_init": False} for _ in range(LAYERS)]

    def set_filled(self, rows):
        for c in self.cache:
            c["global_end_index"].fill_(rows)
            c["local_end_index"].fill_(rows)

    def forward(self, x, t, frame):
        flow = self.model(x.permute(0, 2, 1, 3, 4), t=t, context=self.embeds, seq_len=32760, kv_cache=self.cache,
                          crossattn_cache=self.cross, current_start=frame * FRAME, cache_start=None).permute(0, 2, 1, 3, 4)
        flow, xt, sigmas, steps = (v.double().to("cuda") for v in (flow.flatten(0, 1), x.flatten(0, 1), self.scheduler.sigmas, self.scheduler.timesteps))
        index = torch.argmin((steps.unsqueeze(0) - t.flatten(0, 1).unsqueeze(1)).abs(), dim=1)
        return (xt - sigmas[index].reshape(-1, 1, 1, 1) * flow).to(self.dtype).unflatten(0, x.shape[:2])

    @torch.no_grad()
    def context(self, latents, frame):
        self.rows.ahead((frame + latents.shape[1]) * FRAME)
        self.forward(latents, torch.zeros((1, latents.shape[1]), device="cuda", dtype=torch.int64), frame)

    @torch.no_grad()
    def chunk(self, frame, generator, on_first=None):
        self.rows.ahead((frame + BLOCK) * FRAME)
        draw = lambda: torch.randn((1, BLOCK, 16, 60, 104), device="cuda", dtype=self.dtype, generator=generator)
        x = draw()
        for i, step in enumerate(self.steps):
            t = torch.ones((1, BLOCK), device="cuda", dtype=torch.int64) * step.to("cuda")
            clean = self.forward(x, t, frame)
            if i < len(self.steps) - 1:
                x = self.scheduler.add_noise(clean.flatten(0, 1), draw().flatten(0, 1),
                                             self.steps[i + 1] * torch.ones([BLOCK], device="cuda", dtype=torch.long)).unflatten(0, (1, BLOCK))
        if on_first is not None:
            torch.cuda.synchronize()
            on_first()
        self.context(clean, frame)
        return clean
