# BERT's masked-LM corruption, and LoRA: fine-tuning by learning a low-rank update
import numpy as np
rng = np.random.default_rng(22)
MASK, VOCAB = 103, 30_522                       # bert-base-uncased: [MASK] id, vocab size

def mlm_mask(ids, p=0.15):
    """Pick 15% of positions to predict. Of those: 80% -> [MASK], 10% -> random, 10% unchanged."""
    ids, labels = ids.copy(), np.full_like(ids, -100)        # -100 = ignored by the loss
    chosen = rng.random(ids.shape) < p
    labels[chosen] = ids[chosen]
    r = rng.random(ids.shape)
    ids[chosen & (r < 0.8)] = MASK
    swap = chosen & (r >= 0.8) & (r < 0.9)
    ids[swap] = rng.integers(1000, VOCAB, swap.sum())
    return ids, labels

tokens = rng.integers(1000, VOCAB, size=(64, 128))           # 64 sequences of 128 tokens
x, y = mlm_mask(tokens)
print(f"positions that carry a training signal: {np.mean(y != -100):.1%}  (causal LM: 100%)")

# LoRA: W' = W + (alpha / r) * B @ A, only A and B are trained
d, r, alpha = 768, 8, 16
W = rng.normal(0, 0.02, (d, d))                              # frozen pretrained weight
A = rng.normal(0, 0.01, (r, d))                              # trainable
B = np.zeros((d, r))                                         # trainable, zero-init
h = rng.normal(size=(d,))
out = W @ h + (alpha / r) * (B @ (A @ h))
print("at init LoRA output == base output:", np.allclose(out, W @ h))
print(f"trainable params per matrix: full {d*d:,} vs LoRA {2*d*r:,} ({2*d*r/(d*d):.1%})")
