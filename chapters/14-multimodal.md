[← Chapter 13](13-pdfs.md) · [Contents](../README.md#chapters) · [Chapter 15 →](15-chunking.md)

# Chapter 14 · Seeing the damage: multimodal models

*Asked in:*

> From the AIMLInterviews 2026 question list: How does a [VLM](glossary.md#g-vlm "A language model that can also look at images. The image is cut into small squares (patches); each is turned into numbers and handed to the language model as if it were a word: a 'visual token'.") combine a [vision encoder](glossary.md#g-encoders "An encoder turns an input (text, an image) into a list of numbers that captures its meaning. A vision encoder does this for images. A projector is a small translator that reshapes the vision encoder's numbers into the format a language model expects.") with an [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.")? What is a VLA model? How do [diffusion](glossary.md#g-diffusion "Diffusion models create images (or other outputs) by starting from random noise and removing it step by step until a picture emerges. Flow matching is a newer, faster variant. Classifier-free guidance is a dial that controls how strictly the result follows the instruction.") and [autoregressive](glossary.md#g-autoregressive "Producing output one piece at a time, where each new piece depends on all the pieces before it. This is how language models write.") generation differ? What is classifier-free guidance?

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

New words in this chapter, explained in the glossary:[Multimodal model, OCR and vision-language model](glossary.md#g-multimodal)[Vision-language-action (VLA) model](glossary.md#g-vla)[Vision-language model (VLM) and visual tokens](glossary.md#g-vlm)[Encoder, vision encoder and projector](glossary.md#g-encoders)[Large language model (LLM)](glossary.md#g-llm)[Diffusion, flow matching and classifier-free guidance](glossary.md#g-diffusion)[Autoregressive generation](glossary.md#g-autoregressive)[Fusion: early, late and cross-attention](glossary.md#g-fusion)[CLIP and contrastive learning](glossary.md#g-clip)[Zero-shot, few-shot](glossary.md#g-zeroshot)[Classification and regression](glossary.md#g-classreg)[Token](glossary.md#g-token)[Instruction tuning](glossary.md#g-instructiontuning)[Flamingo-style model (cross-attention into a frozen LLM)](glossary.md#g-flamingo)[Omni (natively multimodal) model](glossary.md#g-omni)[Softmax, sigmoid and logits](glossary.md#g-softmax)[Batching](glossary.md#g-batching)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Likelihood, MLE and MAP](glossary.md#g-likelihood)[Quantisation and distillation](glossary.md#g-quantisation)[Prompt and prompt engineering](glossary.md#g-prompt)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[Label (outcome)](glossary.md#g-label)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Embedding](glossary.md#g-embedding)[Parsing](glossary.md#g-parse)[Hallucination](glossary.md#g-hallucination)

Claimants upload photos: a ceiling stain, a scorched kitchen, a smashed window. Adjusters wanted the photos checked against the written claim ("does this look like storm damage?"), and the charts in loss reports read without retyping. Text-only models were half-blind. Multimodal models put images and words in the same space.

![The Shield of Achilles](../art/multimodal.svg)

> **The muse: The Shield of Achilles.** In Book 18 of the *Iliad*, Homer spends some 130 lines describing the shield Hephaestus forges for Achilles: cities at war and at peace, ploughed fields, a vineyard, a dance, the ocean circling the rim. The Greeks called this ekphrasis, painting a picture in words so vivid the listener sees it. Generations of artists have tried to turn the words back into a picture.
>
> **The bridge.** Multimodal AI is ekphrasis in both directions. Captioning and VLMs turn images into words. Diffusion turns words into images. CLIP-style training is what lets the two meet: it puts the shield and Homer's lines about it at the same point in one shared space.

### How vision meets language

A language model only reads text. To make it "see" a ceiling stain photo, the picture has to be turned into something the model can work with, and the two have to be combined. That combining is called **[fusion](glossary.md#g-fusion "Fusion is how a model combines different kinds of input, such as an image and some text. Early fusion mixes them at the very start, so the model treats them as one input. Late fusion processes each separately and only combines the conclusions at the end. Cross-attention is a middle way: the text side can 'look into' the image side whenever it needs to.")**, and there are four main ways to do it. Each is explained below in plain words first, with the technical name in brackets so you can recognise it in an interview.

1.  **Put pictures and words on the same map ([contrastive](glossary.md#g-clip "Contrastive learning teaches a model by showing it pairs that match and pairs that don't, and pushing matches together and mismatches apart. CLIP (OpenAI, 2021) used it on hundreds of millions of image–caption pairs, so pictures and their descriptions end up with similar numbers.") dual encoders: CLIP, SigLIP).** Two separate models are trained together: one turns images into numbers, the other turns text into numbers. They're shown millions of image–caption pairs and taught that a picture and its own caption should end up close together, and a picture and someone else's caption far apart. Afterwards, you can describe a category in words, such as "a photo of storm damage", and find the images closest to that description, with no extra training. That's called *[zero-shot](glossary.md#g-zeroshot "Zero-shot: the model handles a task it was never specifically trained for, guided only by the instruction. Few-shot: it's shown a handful of examples in the instruction first.")* [classification](glossary.md#g-classreg "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many)."). Limitation: it can match and search, but it can't answer a question about the image.
2.  **Translate the picture into "words" the language model reads (vision-language models, VLMs, LLaVA-style).** The image is cut into small squares. A vision model turns each square into numbers (the *vision encoder*). A small translator (the *projector*) reshapes those numbers so they look like word [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens."). The language model then reads these "visual tokens" alongside your question, as if the picture were part of the text. This lets it answer questions about the image, read a scanned form, or check whether a photo of a scorched kitchen matches a claim that says "electrical fire". It's trained in two stages: first on image–caption pairs, then on examples of questions and answers about images (*[visual instruction](glossary.md#g-instructiontuning "Fine-tuning a model on examples of instructions and good responses, so it follows requests instead of just continuing text.") tuning*). Limitation: every image costs many tokens, and the model can misread small details.
3.  **Let the language model glance at the picture when it needs to ([cross-attention](glossary.md#g-flamingo "A design, named after DeepMind's 2022 Flamingo model, that adds vision to an existing language model without retraining it. The language model is 'frozen' (left unchanged). New layers are slotted in between its layers, and they let the text look at the image through cross-attention.") into a frozen LLM, Flamingo-style).** Named after DeepMind's 2022 Flamingo model. The existing language model is left completely unchanged ("frozen"). New layers are slotted in between its layers, and these let the text "look into" the image whenever it needs to (*cross-attention*), rather than reading the image as tokens. Only the new layers are trained, which is cheap. Limitation: the picture and the words never fully mix, so subtle links can be missed.
4.  **Train one model on everything from the start ([natively multimodal](glossary.md#g-omni "A model trained from the start on text, images, audio and sometimes video together, as one system, rather than a language model with vision bolted on afterwards. It can take in and often produce any of these."), "omni" models).** Instead of bolting vision onto a language model, a single model is trained from day one on text, images, audio and sometimes video together, so it doesn't translate one into the other. It can usually also produce several of them, such as speaking its answer. Limitation: enormously expensive to train, so almost every company uses one rather than builds one.

**Early versus late fusion** is the general question behind all four: *when* do the two kinds of input meet? In **early fusion**, they're mixed at the very start and processed as one, which catches subtle connections but is costly (options 2 and 4 lean this way). In **late fusion**, each is processed separately and only the conclusions are combined at the end, which is cheap and simple but misses connections between them (option 1 is the extreme case). Cross-attention (option 3) sits in between.

- **Vision-language-action (VLA) models:** the same idea as option 2, but instead of text, the output is a robot's actions: move, grip, release. They either output actions as special tokens, or use a separate generator for smooth movements (a *diffusion* or *flow-matching* head, which builds the movement up gradually from noise). This is the "physical AI" frontier: robots that understand instructions and what they see.

&nbsp;

    L = ½ [ CE(softmax(S/τ), I) + CE(softmax(Sᵀ/τ), I) ],   S = image · textᵀ

*CLIP's symmetric contrastive loss: in a [batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") of B pairs, the B matching pairs sit on the diagonal, and every other pairing is a negative.*

### Generating images: diffusion versus autoregressive

> **💡 In plain words**
>
> Two ways to make an AI produce images.
>
> **Diffusion** (and its faster cousin, flow matching) starts from pure noise and removes it in many small steps until an image appears, like a photo slowly developing. It produces the best quality but needs many steps. **Autoregressive** generation turns an image into a sequence of tokens and predicts them one at a time, exactly as a language model writes text. It fits neatly alongside language models but is slow and can leave artefacts.
>
> The formula is **classifier-free guidance**: the model makes two predictions at each step, one with the instruction and one without, then pushes further in the direction the instruction suggests. The dial w controls how strongly: higher sticks closer to the instruction but gives less variety.

|            | Diffusion / flow matching                                                                                                                                                                                                                                           | Autoregressive                                                                                                                                                                                                                                                                                   |
|------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| How        | Learn to remove noise step by step (or learn a velocity field from noise to data)                                                                                                                                                                                   | Tokenise the image (VQ), predict the tokens in order                                                                                                                                                                                                                                             |
| Strengths  | Image and video quality; [parallel](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") refinement | Unifies with LLMs; exact [likelihood](glossary.md#g-likelihood "Likelihood measures how probable the observed data is under a model. Maximum likelihood (MLE) picks the settings that make the data most probable. MAP does the same but also includes a prior belief about sensible settings.") |
| Weaknesses | Many steps ([distillation](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.") and consistency models reduce them)                 | Slow token-by-token generation; tokeniser artefacts                                                                                                                                                                                                                                              |

    ε̂ = ε(x_t, ∅) + w · (ε(x_t, c) − ε(x_t, ∅))

*Classifier-free guidance: run the denoiser with and without the [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") c, and push further in the direction the prompt suggests. Larger w gives more [faithful](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading.") but less diverse images.*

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

- [Accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") on a set of images with known correct answers.
- Whether numbers read from images agree with the source tables.
- How many images look artificially generated.
- Processing cost per document.

#### ⚙️ The technical version, for the interview

**Why this**

One [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") space for photos and text makes zero-shot checks and cross-modal search cheap. A VLM reads charts and scanned forms that text [parsers](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.") miss (Chapter 13).

**Where it breaks**

- VLMs [hallucinate](glossary.md#g-hallucination "When an AI model states something false with confidence, often a plausible-sounding detail it made up.") details in images and misread numbers in charts: validate against text.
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
