import sys
from pathlib import Path

import torch

import paths
SRC = Path(paths.ROOT) / "ext"
MODELS = Path(paths.MODELS)
sys.path.insert(0, str(SRC / "alpamayo/src"))
import hydra.utils as hyu
import transformers
from transformers.cache_utils import Cache, CacheLayerMixin
def _on_cpu(instantiate):
    def build_(*args, **kwargs):
        with torch.device("cpu"):
            return instantiate(*args, **kwargs)
    return build_


hyu.instantiate = _on_cpu(hyu.instantiate)


def _local(loader):
    def load(name, *args, **kwargs):
        local = MODELS / str(name).removeprefix("Qwen/")
        return loader(str(local) if str(name).startswith("Qwen/") else name, *args, **kwargs)
    return load


transformers.AutoProcessor.from_pretrained = _local(transformers.AutoProcessor.from_pretrained)
transformers.Qwen3VLConfig.from_pretrained = _local(transformers.Qwen3VLConfig.from_pretrained)
from alpamayo_r1.config import AlpamayoR1Config
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1.models.token_utils import to_special_token

AlpamayoR1._supports_sdpa = True

LAYERS, HEADS, DIM, ROWS = 36, 8, 128, 4096


class RowsLayer(CacheLayerMixin):

    def __init__(self, keys, values):
        super().__init__()
        self.k, self.v, self.length, self.is_initialized = keys, values, 0, True

    def lazy_initialization(self, key_states):
        pass

    def update(self, key_states, value_states, cache_kwargs=None):
        n = key_states.shape[2]
        self.k[:, self.length:self.length + n] = key_states.transpose(1, 2)
        self.v[:, self.length:self.length + n] = value_states.transpose(1, 2)
        self.length += n
        return self.k[:, :self.length].transpose(1, 2), self.v[:, :self.length].transpose(1, 2)

    def get_mask_sizes(self, cache_position):
        return cache_position.shape[0] + self.length, 0

    def get_seq_length(self):
        return self.length

    def get_max_cache_shape(self):
        return -1

    def crop(self, length):
        self.length = length


def make_cache(rows, filled):
    layers = [RowsLayer(rows.tensors[2 * i], rows.tensors[2 * i + 1]) for i in range(LAYERS)]
    for layer in layers:
        layer.length = filled
    return Cache(layers=layers)


def config():
    c = AlpamayoR1Config.from_pretrained(str(MODELS / "Alpamayo-R1-10B"), vlm_name_or_path=str(MODELS / "Qwen3-VL-8B-Instruct"), attn_implementation="sdpa")
    c._attn_implementation = "sdpa"
    return c


def tensors_of(model):
    result = {n: p for n, p in model.named_parameters()}
    result.update({n: b for n, b in model.named_buffers() if b is not None and n not in result})
    return result


def build():
    c = config()
    with torch.device("meta"):
        model = AlpamayoR1(c)
    model.diffusion = hyu.instantiate(c.diffusion_cfg, x_dims=model.action_space.get_action_space_dims())
    return model.eval().requires_grad_(False)


def after_assign(model):
    for m in model.modules():
        if hasattr(m, "original_inv_freq") and hasattr(m, "inv_freq"):
            m.original_inv_freq = m.inv_freq
    return model


class Vla:
    def __init__(self, model, rows, filled=0):
        self.model, self.rows = model, rows
        self.cache = make_cache(rows, filled)
        self.eos = model.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))

    @torch.no_grad()
    def prefill(self, inputs):
        n = inputs["input_ids"].shape[1] - 1
        self.rows.ahead(n)
        out = self.model.vlm.model(input_ids=inputs["input_ids"][:, :n], attention_mask=inputs["attention_mask"][:, :n], pixel_values=inputs["pixel_values"],
                                   image_grid_thw=inputs["image_grid_thw"], past_key_values=self.cache, use_cache=True)
        torch.cuda.synchronize()
        return n, self.model.vlm.model.rope_deltas, out

    @torch.no_grad()
    def reason(self, first, deltas, seed, limit=24, on_first=None, temperature=0.6):
        noise = torch.Generator(device="cuda").manual_seed(seed)
        lm, head = self.model.vlm.model.language_model, self.model.vlm.lm_head
        start, count = self.model.config.traj_token_start_idx, self.model.config.traj_vocab_size
        token, out = first, []
        for i in range(limit):
            length = self.cache.get_seq_length()
            self.rows.ahead(min(length + 64, self.rows.rows))
            position = (torch.full((3, 1, 1), length, device="cuda") + deltas.view(1, 1, 1))
            hidden = lm(input_ids=token.view(1, 1), position_ids=position, past_key_values=self.cache, use_cache=True,
                        cache_position=torch.tensor([length], device="cuda")).last_hidden_state
            logits = head(hidden)[0, -1].float()
            logits[start:start + count] = float("-inf")
            if i == limit - 1:
                token = torch.tensor(self.eos, device="cuda")
            else:
                token = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=noise)[0]
            if not out and on_first is not None:
                int(token)
                on_first()
            out.append(int(token))
            if out[-1] == self.eos:
                break
        length = self.cache.get_seq_length()
        position = (torch.full((3, 1, 1), length, device="cuda") + deltas.view(1, 1, 1))
        lm(input_ids=token.view(1, 1), position_ids=position, past_key_values=self.cache, use_cache=True, cache_position=torch.tensor([length], device="cuda"))
        return out

    @torch.no_grad()
    def trajectory(self, deltas, seed, hist_xyz, hist_rot, steps=10):
        model = self.model
        n = model.action_space.get_action_space_dims()[0]
        filled = self.cache.get_seq_length()
        self.rows.ahead(min(filled + n, self.rows.rows))
        position = (torch.arange(n, device="cuda").view(1, 1, n) + filled + deltas.view(1, 1, 1)).expand(3, 1, n)
        mask = torch.zeros((1, 1, n, filled + n), dtype=torch.float32, device="cuda")

        def step(x, t):
            embeds = model.action_in_proj(x, t)
            if embeds.dim() == 2:
                embeds = embeds.view(1, n, -1)
            hidden = model.expert(inputs_embeds=embeds.to(model.expert.dtype), position_ids=position, past_key_values=self.cache, attention_mask=mask,
                                  use_cache=True, is_causal=False).last_hidden_state
            self.cache.crop(filled)
            return model.action_out_proj(hidden[:, -n:]).view(-1, *model.action_space.get_action_space_dims())

        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            action = model.diffusion.sample(batch_size=1, step_fn=step, device=torch.device("cuda"), inference_step=steps)
        xyz, rot = model.action_space.action_to_traj(action, hist_xyz[:, -1], hist_rot[:, -1])
        torch.cuda.synchronize()
        return xyz
