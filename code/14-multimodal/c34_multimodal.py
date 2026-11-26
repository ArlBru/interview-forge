# Multimodal: CLIP's symmetric contrastive loss, and classifier-free guidance in one line
import numpy as np
rng = np.random.default_rng(34)

def norm(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

def clip_loss(img, txt, tau=0.07):
    """Matching (image, caption) pairs sit on the diagonal: cross-entropy both ways."""
    logits = norm(img) @ norm(txt).T / tau
    def ce(l):  # rows -> correct column is the diagonal
        l = l - l.max(1, keepdims=True)
        return -np.mean(np.diag(l) - np.log(np.exp(l).sum(1)))
    return (ce(logits) + ce(logits.T)) / 2

B, d = 8, 32
photos = rng.normal(size=(B, d))                         # embeddings of 8 damage photos
captions_aligned = photos + 1.0 * rng.normal(size=(B, d))  # after training: captions near their photos
captions_random = rng.normal(size=(B, d))                # before training
print(f"CLIP loss  untrained {clip_loss(photos, captions_random):.2f}  trained {clip_loss(photos, captions_aligned):.2f}"
      f"  (chance = ln {B} = {np.log(B):.2f})")

# Zero-shot classification: embed label prompts, pick the nearest one
labels = ["a photo of flood damage", "a photo of fire damage", "a photo of a broken window"]
label_vecs = photos[[0, 1, 2]] + 0.3 * rng.normal(size=(3, d))      # stand-in text embeddings
query = photos[1] + 0.2 * rng.normal(size=d)
print("zero-shot label:", labels[int(np.argmax(norm(label_vecs) @ (query / np.linalg.norm(query))))])

def cfg(eps_uncond, eps_cond, w=7.5):
    """Classifier-free guidance: push the denoiser further in the direction the prompt suggests."""
    return eps_uncond + w * (eps_cond - eps_uncond)
print("CFG output:", cfg(np.array([0.1, -0.2]), np.array([0.3, 0.0])))
