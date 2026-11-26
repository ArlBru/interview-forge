# Inside a modern LLM: decoding knobs, causal mask, KV-cache memory (MHA vs GQA), MoE parameters
import numpy as np
rng = np.random.default_rng(32)

def sample(logits, temperature=1.0, top_k=None, top_p=None):
    z = logits / max(temperature, 1e-6)                     # T < 1 sharpens, T > 1 flattens
    if top_k:
        z = np.where(z >= np.sort(z)[-top_k], z, -np.inf)   # keep the k best tokens
    p = np.exp(z - z.max()); p /= p.sum()
    if top_p:                                               # nucleus: smallest set with mass >= top_p
        order = np.argsort(-p); keep = order[: np.searchsorted(np.cumsum(p[order]), top_p) + 1]
        q = np.zeros_like(p); q[keep] = p[keep]; p = q / q.sum()
    return p

logits = np.array([4.0, 3.5, 2.0, 1.0, 0.5, -1.0])          # "excluded", "covered", ...
for kw in [dict(temperature=0.2), dict(temperature=1.0), dict(temperature=1.5),
           dict(temperature=1.0, top_k=2), dict(temperature=1.0, top_p=0.9)]:
    print(f"{str(kw):<34} {np.round(sample(logits, **kw), 3)}")

causal = np.triu(np.full((4, 4), -np.inf), k=1)             # added to scores: no peeking ahead
print("causal mask row 1:", causal[1])

def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_=2):
    return 2 * layers * kv_heads * head_dim * seq * batch * bytes_ / 1e9   # 2 = keys + values

cfg = dict(layers=32, head_dim=128, seq=8_192, batch=16)    # a 7-8B class model, fp16
print(f"KV cache  MHA (32 KV heads): {kv_cache_gb(kv_heads=32, **cfg):.1f} GB   "
      f"GQA (8 KV heads): {kv_cache_gb(kv_heads=8, **cfg):.1f} GB")

experts, active, expert_params, shared = 8, 2, 5.6e9, 1.6e9           # a Mixtral-like layout
print(f"MoE: total {(shared + experts * expert_params) / 1e9:.0f}B params, "
      f"active per token {(shared + active * expert_params) / 1e9:.0f}B")
