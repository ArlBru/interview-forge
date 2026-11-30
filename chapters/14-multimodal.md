[← Chapter 13](13-pdfs.md) · [Contents](../README.md#chapters) · [Chapter 15 →](15-chunking.md)

# Chapter 14 · Seeing the damage: multimodal models

*Asked in: AIMLInterviews · multimodal & physical AI*

> From the AIMLInterviews 2026 question list: How does a VLM combine a vision encoder with an LLM? What is a VLA model? How do diffusion and autoregressive generation differ? What is classifier-free guidance?

> **📁 The case file · Chapter 14** · claims stage: **Read**
>
> **The business problem:** Claimants send photos of damage, and adjusters want them checked against the written claim.
>
> **What this chapter builds:** AI models that understand images and text together, so a photo can be compared with the description ("does this look like storm damage?") and charts in reports can be read without retyping.
>
> **Goes in → comes out:** Photos and charts → descriptions and checks against the written claim
>
> **Why it matters to Bernoulli Re:** Catches inconsistent claims earlier and saves adjusters' time.
>
> **Next:** Chapter 15: splitting documents for search.
>
> **My update for the tech lead, in plain language:** *I've added a model that reads damage photos alongside the text. It's useful for checking information is consistent, but it can misread numbers, so anything it extracts is marked as 'read from an image' and checked against the text where possible.*

Claimants upload photos: a ceiling stain, a scorched kitchen, a smashed window. Adjusters wanted the photos checked against the written claim ("does this look like storm damage?"), and the charts in loss reports read without retyping. Text-only models were half-blind. Multimodal models put images and words in the same space.

![The Shield of Achilles](../art/multimodal.svg)

> **The muse: The Shield of Achilles.** In Book 18 of the *Iliad*, Homer spends some 130 lines describing the shield Hephaestus forges for Achilles: cities at war and at peace, ploughed fields, a vineyard, a dance, the ocean circling the rim. The Greeks called this ekphrasis, painting a picture in words so vivid the listener sees it. Generations of artists have tried to turn the words back into a picture.
>
> **The bridge.** Multimodal AI is ekphrasis in both directions. Captioning and VLMs turn images into words. Diffusion turns words into images. CLIP-style training is what lets the two meet: it puts the shield and Homer's lines about it at the same point in one shared space.

### How vision meets language

- **Contrastive dual encoders (CLIP, SigLIP):** an image encoder and a text encoder trained so matching pairs land close together. That enables zero-shot classification ("a photo of fire damage") and image–text search.
- **Vision-language models (VLMs):** vision encoder → projector → LLM. Image patches become "visual tokens" the LLM reads alongside text (LLaVA-style). They're trained by image–text pre-training, then visual instruction tuning. Tasks: VQA, captioning, OCR and document understanding, charts and UIs, grounding.
- **Other fusion styles:** cross-attention into a frozen LLM (Flamingo-style), early versus late fusion, and native "omni" models trained on all modalities together.
- **Vision-language-action (VLA) models:** the same idea, but the output is robot actions, either as discrete action tokens or through a continuous diffusion or flow-matching head. This is the "physical AI" frontier: manipulation and general-purpose robot policies.

&nbsp;

    L = ½ [ CE(softmax(S/τ), I) + CE(softmax(Sᵀ/τ), I) ],   S = image · textᵀ

*CLIP's symmetric contrastive loss: in a batch of B pairs, the B matching pairs sit on the diagonal, and every other pairing is a negative.*

### Generating images: diffusion versus autoregressive

|            | Diffusion / flow matching                                                         | Autoregressive                                       |
|------------|-----------------------------------------------------------------------------------|------------------------------------------------------|
| How        | Learn to remove noise step by step (or learn a velocity field from noise to data) | Tokenise the image (VQ), predict the tokens in order |
| Strengths  | Image and video quality; parallel refinement                                      | Unifies with LLMs; exact likelihood                  |
| Weaknesses | Many steps (distillation and consistency models reduce them)                      | Slow token-by-token generation; tokeniser artefacts  |

    ε̂ = ε(x_t, ∅) + w · (ε(x_t, c) − ε(x_t, ∅))

*Classifier-free guidance: run the denoiser with and without the prompt c, and push further in the direction the prompt suggests. Larger w gives more faithful but less diverse images.*

### The code

```python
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
```

📄 [`code/14-multimodal/c34_multimodal.py`](../code/14-multimodal/c34_multimodal.py). Output when run:

    CLIP loss  untrained 3.19  trained 0.00  (chance = ln 8 = 2.08)
    zero-shot label: a photo of fire damage
    CFG output: [1.6 1.3]

### ⚖️ The trade-off card

**Why this**

Putting images and text in one shared space makes comparing and searching across them cheap, and lets us read charts and scanned forms that text-only tools miss.

**Where it breaks**

- The model can invent details and misread numbers in images, so check against the text.
- Images can be manipulated or AI-generated, so check where they came from.
- Images are expensive to process.
- Our damage photos differ from the everyday photos these models learned from.

**How you'd know it's getting worse**

- Accuracy on a set of images with known correct answers.
- Whether numbers read from images agree with the source tables.
- How many images look artificially generated.
- Processing cost per document.

#### ⚙️ The technical version, for the interview

**Why this**

One embedding space for photos and text makes zero-shot checks and cross-modal search cheap. A VLM reads charts and scanned forms that text parsers miss (Chapter 13).

**Where it breaks**

- VLMs hallucinate details in images and misread numbers in charts: validate against text.
- Photos can be manipulated or AI-generated, so add provenance and forensics checks.
- Images are token-expensive.
- Domain shift (insurance photos aren't web photos).

**How you'd know it's getting worse**

- Accuracy on a labelled photo set per peril.
- Agreement between VLM-extracted numbers and the source tables.
- The rate of suspected synthetic images.
- Token cost per claim.

### 🎤 Say it in the room

> "Multimodal models map different modalities into a shared representation. CLIP-style dual encoders are trained with a symmetric contrastive loss, so matching image–text pairs are close, which gives zero-shot classification and cross-modal search. A VLM adds a vision encoder whose patch embeddings are projected into the LLM's token space, trained on image–text pairs and then visual instructions, so it can answer questions about images, documents and charts. VLAs output actions for robots instead of text. For generation, diffusion learns to denoise and leads on image quality, while autoregressive models tokenise images and unify with LLMs. Classifier-free guidance mixes conditional and unconditional predictions to trade diversity for prompt-faithfulness."

### Follow-ups they'll ask

How many tokens is an image?  
It depends on resolution and patch size, often hundreds to a few thousand visual tokens. Tiling high-resolution pages multiplies it, so downscale or crop to the regions that matter.

How would you detect a doctored claim photo?  
Metadata and provenance checks (content credentials where present), reverse-image search against past claims, forensic classifiers, and consistency with the written description and weather data.

---
[← Chapter 13](13-pdfs.md) · [Contents](../README.md#chapters) · [Chapter 15 →](15-chunking.md)
