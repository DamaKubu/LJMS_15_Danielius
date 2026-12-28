"""net.py: one attention model, opened up. Reads a chat once, then reruns only the reply words with chosen parts changed."""
import json
import os

import torch
import transformers
from transformers import DynamicCache

DEVICE = os.environ.get("MECH_DEVICE", "cuda:0")
SYSTEM = ("You are a helpful assistant that solves the user's task step by step using the available tools. "
          "Call a tool when you need information or a computation, then give the user a short final answer.")
SYS0 = "You are a helpful assistant that solves the user's task and gives the user a short final answer."
CALC = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression and return the numeric result.",
         "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. 37*48 or 5*1.609344"}}, "required": ["expression"]}}}]
LOOKUP = [{"type": "function", "function": {"name": "lookup", "description": "Look up a record and return the stored value.",
           "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


class Frozen(DynamicCache):
    """the chat before the reply; reading from it never changes it"""

    def __init__(self, pairs):
        super().__init__()
        self.pairs = pairs

    def update(self, key, value, layer, *args, **kwargs):
        k, v = self.pairs[layer]
        return torch.cat([k, key], 2), torch.cat([v, value], 2)

    def get_seq_length(self, layer=0):
        return self.pairs[0][0].shape[2]


class Net:
    def __init__(self, path, dtype, attention="sdpa"):
        self.tok = transformers.AutoTokenizer.from_pretrained(path)
        self.lm = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map={"": DEVICE}, attn_implementation=attention).eval()
        cfg = self.lm.config
        self.family = cfg.model_type
        self.layers = self.lm.model.layers
        self.count = len(self.layers)
        self.heads = cfg.num_attention_heads
        self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.eps = cfg.rms_norm_eps
        self.dtype = dtype
        self.device = self.lm.lm_head.weight.device
        self.clear()
        for number, layer in enumerate(self.layers):
            layer.self_attn.register_forward_pre_hook(self.on_attention(number), with_kwargs=True)
            layer.self_attn.register_forward_hook(self.on_weights(number))
            layer.self_attn.o_proj.register_forward_pre_hook(self.on_heads(number))
            layer.mlp.register_forward_hook(self.on_mlp(number))
            layer.register_forward_hook(self.on_layer(number))
        self.lm.model.norm.register_forward_pre_hook(self.on_final)
        ends = self.lm.generation_config.eos_token_id
        self.ends = set(ends if isinstance(ends, list) else [ends]) | {self.tok.eos_token_id}
        self.lm.generation_config = transformers.GenerationConfig()

    def clear(self):
        self.masks = None
        self.site = None
        self.span = 2
        self.z_set, self.m_set, self.r_set = {}, {}, {}
        self.keep = frozenset()
        self.got = {"z": {}, "m": {}, "r": {}, "w": {}}

    def on_attention(self, number):
        def f(module, args, kw):
            if self.masks is not None:
                kw["attention_mask"] = self.masks[number]
            return args, kw
        return f

    def on_weights(self, number):
        def f(module, args, out):
            if "w" in self.keep:
                self.got["w"][number] = out[1][:, :, -1].float().cpu()
        return f

    def on_heads(self, number):
        """z_set[layer] = list of (heads, value [B or 1, s, len(heads), dh]): the last s words of the given reply; later written words get the last value; in plain texts (site None) every word"""
        def f(module, args):
            z = args[0]
            if number in self.z_set:
                z = z.clone()
                view = z.view(*z.shape[:2], self.heads, self.dh)
                for heads, value in self.z_set[number]:
                    value = value.to(z)
                    if self.site is None:
                        view[:, :, heads] = value[:, -1:].expand(z.shape[0], z.shape[1], -1, -1)
                        continue
                    s = value.shape[1]
                    view[:, self.site - s:self.site, heads] = value.expand(z.shape[0], -1, -1, -1)
                    if z.shape[1] > self.site:
                        view[:, self.site:, heads] = value[:, -1:].expand(z.shape[0], z.shape[1] - self.site, -1, -1)
            if "z" in self.keep:
                self.got["z"][number] = z.view(*z.shape[:2], self.heads, self.dh)[:, -self.span:].clone()
            return (z,)
        return f

    def on_mlp(self, number):
        def f(module, args, out):
            if number in self.m_set:
                value = self.m_set[number].to(out)
                out = out.clone()
                out[:, -value.shape[1]:] = value
            if "m" in self.keep:
                self.got["m"][number] = out[:, -self.span:].clone()
            return out
        return f

    def on_layer(self, number):
        """r_set = {layer: value [B, d]} replaces the state of the last word after this layer"""
        def f(module, args, out):
            state = out[0] if isinstance(out, tuple) else out
            if number in self.r_set:
                state = state.clone()
                state[:, -1] = self.r_set[number].to(state)
            if "r" in self.keep:
                self.got["r"][number] = state[:, -1].clone()
            if number in self.r_set:
                return (state,) + tuple(out[1:]) if isinstance(out, tuple) else state
            return out
        return f

    def on_final(self, module, args):
        self.got["final"] = args[0][:, -1].float()

    def call_text(self, tool, value):
        key = "expression" if tool == "calculator" else "query"
        return "<tool_call>\n" + json.dumps({"name": tool, "arguments": {key: value}}) + "\n</tool_call>"

    def call_message(self, tool, value, before=""):
        if self.family == "llama":
            key = "expression" if tool == "calculator" else "query"
            return {"role": "assistant", "content": before, "tool_calls": [{"type": "function", "function": {"name": tool, "arguments": {key: value}}}]}
        return {"role": "assistant", "content": (before + "\n" if before else "") + self.call_text(tool, value)}

    def render(self, messages, tools=None):
        extra = {"date_string": "25 Dec 2026"} if self.family == "llama" else {}
        if tools and self.family == "llama":
            extra["tools_in_user_message"] = False
        full = self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, **extra)
        body = self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False, **extra)
        assert full.startswith(body)
        return body, full[len(body):]

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def spans(self, text):
        return self.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    @torch.no_grad()
    def read(self, rows):
        """rows: equally long token lists. The memory of all layers."""
        self.clear()
        x = torch.tensor(rows, device=self.device)
        cache = DynamicCache()
        self.lm.model(input_ids=x, past_key_values=cache, use_cache=True)
        return [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]

    @torch.no_grad()
    def reply(self, past, rows, hide=None, hide_layers=None, z=None, m=None, r=None, keep=(), written=0):
        """hide: positions that the reply may not look at, in hide_layers (default all). written: words of the reply already written by the model"""
        self.clear()
        x = torch.tensor(rows, device=self.device) if not torch.is_tensor(rows) else rows
        before, n = past[0][0].shape[2], x.shape[1]
        low = torch.finfo(self.dtype).min
        grid = torch.zeros(1, 1, n, before + n, device=self.device, dtype=self.dtype)
        grid[0, 0, :, before:] = torch.triu(torch.full((n, n), low, device=self.device, dtype=self.dtype), 1)
        self.masks = [grid] * self.count
        if hide:
            shut = grid.clone()
            shut[..., hide] = low
            closed = range(self.count) if hide_layers is None else hide_layers
            self.masks = [shut if number in closed else grid for number in range(self.count)]
        self.z_set, self.m_set, self.r_set, self.keep = z or {}, m or {}, r or {}, frozenset(keep)
        self.site = n - written
        places = torch.arange(before, before + n, device=self.device)[None]
        self.lm.model(input_ids=x, position_ids=places, attention_mask=grid, past_key_values=Frozen(past), use_cache=True)
        got = self.got
        self.clear()
        return got

    def scores(self, final):
        return self.lm.lm_head(self.lm.model.norm(final.to(self.dtype)))

    def pick(self, final, tokens):
        """exact scores of chosen words; tokens [B, n]"""
        w = self.lm.lm_head.weight[tokens].float()
        g = self.lm.model.norm.weight.float()
        scale = final.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return torch.einsum("bnd,bd->bn", w, final * scale * g)

    def parts(self, got, tokens):
        """direct share of every head and MLP in the scores: heads [B, L, H, n], mlps [B, L, n], start [B, n]"""
        final = got["final"]
        scale = final.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        w = self.lm.lm_head.weight[tokens].float() * self.lm.model.norm.weight.float() * scale[:, None]
        heads, mlps = [], []
        for number, layer in enumerate(self.layers):
            out = layer.self_attn.o_proj.weight.float().view(-1, self.heads, self.dh)
            back = torch.einsum("bnd,dhk->bnhk", w, out)
            heads.append(torch.einsum("bnhk,bhk->bhn", back, got["z"][number][:, -1].float()))
            mlps.append(torch.einsum("bnd,bd->bn", w, got["m"][number][:, -1].float()))
        return torch.stack(heads, 1), torch.stack(mlps, 1)

    def sizes(self, got):
        """mean length of what each head adds to the last word, [L, H]"""
        rows = []
        for number, layer in enumerate(self.layers):
            out = layer.self_attn.o_proj.weight.float().view(-1, self.heads, self.dh)
            rows.append(torch.einsum("dhk,bhk->bhd", out, got["z"][number][:, -1].float()).norm(dim=-1).mean(0))
        return torch.stack(rows).cpu().numpy()

    def write_out(self, number, heads, value):
        """what these heads add to the state; value [B, len(heads), dh]"""
        out = self.layers[number].self_attn.o_proj.weight.float().view(-1, self.heads, self.dh)[:, heads]
        return torch.einsum("dhk,bhk->bd", out, value.float())

    @torch.no_grad()
    def alone(self, texts, new=8, rows=32):
        out = []
        self.clear()
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        for s in range(0, len(texts), rows):
            e = self.tok(texts[s:s + rows], return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False).to(self.device)
            g = self.lm.generate(**e, max_new_tokens=new, do_sample=False, pad_token_id=self.tok.pad_token_id, eos_token_id=sorted(self.ends))
            for row in g[:, e["input_ids"].shape[1]:].tolist():
                end = next((k for k, t in enumerate(row) if t in self.ends), len(row))
                out.append(self.tok.decode(row[:end], skip_special_tokens=True).strip())
        return out
