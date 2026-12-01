[← Chapter 31](31-gym.md) · [Contents](../README.md#chapters) · [Chapter 33 →](33-breadth.md)

# Chapter 32 · The system design casebook: 46 designs, one method

*Asked in: AIMLInterviews · ML system design · Agentic-AI-Systems · interview prep · Bain · Round 4*

> Every design problem listed in the AIMLInterviews system-design chapter and the Agentic-AI-Systems question bank: recommendation, search, ranking, NLP, vision, autonomous vehicles, fraud and abuse, GenAI and [agentic](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.") systems, plus the inference and cost probes.

> **📁 The case file · Chapter 32** · claims stage: **Run & improve**
>
> **The business problem:** Design interviews ask you to sketch whole systems outside insurance.
>
> **What this chapter builds:** Two step-by-step templates and 46 worked examples, each linked to the chapter that explains the details.
>
> **Goes in → comes out:** An open design question → a structured answer you can defend
>
> **Why it matters to Bernoulli Re:** Turns a vague question into a clear plan with stated trade-offs.
>
> **Next:** Chapter 33: quick-fire questions.
>
> **My update for the tech lead, in plain language:** *Interview practice only: worked system designs with their trade-offs.*

New words in this chapter, explained in the glossary:[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[Machine learning, AI and deep learning](glossary.md#g-ml)[Feature](glossary.md#g-feature)[Deployment, container and Docker](glossary.md#g-deploy)[Monitoring and alerts](glossary.md#g-monitoring)[Latency](glossary.md#g-latency)[Learning rate, epoch, optimiser (SGD, Adam)](glossary.md#g-optimiser)[Large language model (LLM)](glossary.md#g-llm)[Prompt injection](glossary.md#g-injection)[PII, ACLs, data residency and audit trail](glossary.md#g-pii)[Token](glossary.md#g-token)[Model routing](glossary.md#g-routing)[Caching](glossary.md#g-cache)[Precision and recall](glossary.md#g-precrec)[Ranking metrics: recall@k, NDCG, CTR](glossary.md#g-ndcg)[Embedding](glossary.md#g-embedding)[Cross-encoder and bi-encoder (two towers)](glossary.md#g-crossenc)[Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)](glossary.md#g-ann)[Data leakage](glossary.md#g-leakage)[Fairness and proxy features](glossary.md#g-fairness)[Vector database and index](glossary.md#g-vectordb)[Kubernetes, autoscaling and replicas](glossary.md#g-k8s)[Batching](glossary.md#g-batching)[Label (outcome)](glossary.md#g-label)[Bias and variance](glossary.md#g-biasvar)[Search by meaning and keyword search (hybrid search)](glossary.md#g-semantic)[CLIP and contrastive learning](glossary.md#g-clip)[Multimodal model, OCR and vision-language model](glossary.md#g-multimodal)[Fusion: early, late and cross-attention](glossary.md#g-fusion)[Attention heads, layers and parameters](glossary.md#g-multihead)[Calibration](glossary.md#g-calibration)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Hashing](glossary.md#g-hashing)[Sampling, top-k, top-p and beam search](glossary.md#g-sampling)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Pre-training, fine-tuning and LoRA](glossary.md#g-pretrain)[Encoder, vision encoder and projector](glossary.md#g-encoders)[Class imbalance (rare events)](glossary.md#g-imbalance)[GPU and CPU](glossary.md#g-gpu)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Guardrails](glossary.md#g-guardrails)[Hallucination](glossary.md#g-hallucination)[F1 score and confusion matrix](glossary.md#g-f1)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[Reranker and top-k](glossary.md#g-rerank)[Vision-language model (VLM) and visual tokens](glossary.md#g-vlm)[Little's law and utilisation](glossary.md#g-littleslaw)[Statistical (classical) models: regression, GLMs, PCA](glossary.md#g-classical)[Probability score and threshold (cut-off)](glossary.md#g-score)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Queue](glossary.md#g-queue)[Dataset and snapshot](glossary.md#g-dataset)[Parsing](glossary.md#g-parse)[Chunking](glossary.md#g-chunk)[API, service and rate limit](glossary.md#g-api)[Prefill and decode](glossary.md#g-prefill)[p99 (the slowest 1%)](glossary.md#g-p99)[KV cache](glossary.md#g-kvcache)[Quantisation and distillation](glossary.md#g-quantisation)[Fallback](glossary.md#g-fallback)[Drift](glossary.md#g-drift)[Checkpoint and durable state](glossary.md#g-checkpoint)[Sandbox and kill switch](glossary.md#g-sandbox)[A/B test and shadow mode](glossary.md#g-abtest)[Idempotency](glossary.md#g-idempotency)[Taint tracking, CaMeL and least privilege](glossary.md#g-taint)[Query rewriting, multi-query and HyDE](glossary.md#g-hyde)[Knowledge graph and multi-hop questions](glossary.md#g-kg)[Transformer and attention](glossary.md#g-transformer)[Speculative decoding](glossary.md#g-speculative)[Rollback, blue-green and canary releases](glossary.md#g-rollback)[Prompt and prompt engineering](glossary.md#g-prompt)[ReAct, function calling and structured output](glossary.md#g-react)[MCP and A2A](glossary.md#g-mcp)[Overfitting (memorising)](glossary.md#g-overfitting)[Observability, tracing, SLO and error budget](glossary.md#g-observability)

Interviewers rarely want the "right" architecture. They want to watch you turn ambiguity into a measurable design and defend it. Two scaffolds, one for classic ML and one for GenAI, cover every problem below.

![Vitruvius: firmness, commodity, delight](../art/casebook.svg)

> **The muse: Vitruvius: firmness, commodity, delight.** Two thousand years ago the Roman architect Vitruvius wrote that every building must have *firmitas, utilitas, venustas*: it must stand up, serve its purpose, and please the people who use it. Architects have argued about the balance ever since, but nobody has improved on the checklist.
>
> **The bridge.** A system design answer needs the same three columns. Firmness: it scales, fails gracefully and is monitored. Commodity: it optimises a metric that serves the business. Delight: users get fast, trustworthy, cited answers. Leave out a column and the temple leans.

### The two scaffolds

> **💡 In plain words**
>
> Two checklists for system design interviews. For **classic [machine learning](glossary.md#g-ml "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound.")**: define the problem, how success is measured, the simplest working version, the data, the inputs, the model and how it's tested, how it runs live, how it's launched, and how it's kept healthy. For **AI assistants and agents**: frame the users and constraints; sketch the path from the user's request to the answer; go deeper wherever the interviewer probes; discuss trade-offs and what can go wrong; and close with risks and the rollout plan. Then grade yourself: did you define success, plan how to measure it, cover safety and privacy, discuss cost and speed, and avoid over-engineering?

| Classic ML: 9 steps (AIMLInterviews)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | GenAI / agentic: 5 steps (Agentic-AI-Systems)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1 Problem formulation · 2 Metrics (offline and online) · 3 Architecture (MVP) · 4 Data · 5 [Features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") · 6 Model and offline evaluation · 7 Prediction service · 8 Online testing and [deployment](glossary.md#g-deploy "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.") · 9 Scaling, [monitoring](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range."), updates | 1 Frame: users, constraints, scale, [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer."), privacy, safety, cost, success · 2 High-level path: client → orchestration → context → tools → model → post-processing → telemetry · 3 Deep dives where probed · 4 Trade-offs and failure modes, with detection and graceful degradation · 5 Wrap: risks, rollout, next [iteration](glossary.md#g-optimiser "Training adjusts a model in small steps. The learning rate is the size of each step. An epoch is one full pass through the training data. An optimiser (SGD, Adam) is the method that decides each step.") |

**Self-grading checklist:** did you define success, include evals and monitoring, cover safety and privacy, discuss cost and latency, defend trade-offs, and avoid needless complexity? **Red flags:** treating the [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") as a source of truth, no grounding or citations, no evals, ignoring [injection](glossary.md#g-injection "An attack where hidden instructions are planted in text the AI will read, to make it do something it shouldn't.") and [PII](glossary.md#g-pii "Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when."), assuming model calls are free, over-engineering before a simple version works, and buzzwords without trade-offs.

### Capacity maths you should be able to do aloud

> **💡 In plain words**
>
> Rough sums interviewers expect you to do in your head. A million daily users sending ten messages each is ten million requests a day, which is about 116 a second on average and maybe 350 at peak. If each request uses 1,500 words in and 300 out, that's 15 billion in and 3 billion out per day, so the daily bill is roughly 15,000 times the price per million input [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") plus 3,000 times the price per million output tokens. Numbers like these are why [routing](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model."), [caching](glossary.md#g-cache "Keeping recent answers ready so a repeated request doesn't have to be worked out again.") and shorter inputs are the first answers to "how would you cut the cost?".

    1M DAU × 10 messages = 10M requests/day ≈ 116 req/s average, ≈ 350 req/s at a 3× peak

*At 1,500 input and 300 output tokens each: 15B input and 3B output tokens a day. If input costs a and output costs b per million tokens, the daily bill is 15,000a + 3,000b. That's why routing, caching and context trimming (Chapter 26) are the first answers to "cut the cost".*

### The casebook

> **💡 In plain words**
>
> Forty-six worked designs, filterable by type. Each card answers the same six questions: **Frame** (what's being decided or predicted), **Metrics** (how success is measured, in testing and live), **Data** (what it learns from), **Model** (the approach, usually a fast first stage then a careful ranking stage), **Serve** (how it runs live) and **Watch** (the classic way it goes wrong, such as optimising clicks and getting clickbait). Practise by covering the card and answering the six questions yourself.

Recommendation

#### Video / movie recommendation (Netflix, YouTube)

Frame  
Rank items to maximise satisfied watch time

Metrics  
[Recall@k](glossary.md#g-precrec "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged."), [NDCG](glossary.md#g-ndcg "Ways to measure a ranked list. Recall@k: is the right item somewhere in the top k? NDCG: are the best items near the top, with more credit for higher places? CTR (click-through rate): how often people click what's shown."); online watch time, retention

Data  
Watch history, dwell, item metadata and [embeddings](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers."), context (device, time)

Model  
[Two-tower](glossary.md#g-crossenc "Two ways to compare a question with a document. A bi-encoder (two towers) turns each into numbers separately and compares the numbers, which is fast enough for millions of documents. A cross-encoder reads the question and document together, which is far more accurate but too slow for more than a shortlist.") retrieval → GBDT/DNN ranker → diversity re-rank

Serve  
Precomputed item embeddings, [ANN](glossary.md#g-ann "Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast."), real-time user features

Watch  
Optimising clicks breeds clickbait; use satisfaction and long-term retention

[Deep dive →](#search)

Recommendation

#### Friend / follower recommendation

Frame  
Predict link formation between users

Metrics  
Precision@k of accepted invites; network growth

Data  
Graph: mutual friends, shared groups, contacts, co-location

Model  
Graph candidates (friends-of-friends, GNN) → link-prediction ranker

Serve  
Offline candidate generation, daily refresh

Watch  
Privacy [leaks](glossary.md#g-leakage "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.") ("people you may know" revealing contacts); [fairness](glossary.md#g-fairness "Fairness means a model doesn't treat groups of people unjustly. A proxy feature is an input that stands in for a protected trait, such as a postcode standing in for ethnicity.") of exposure

[Deep dive →](#fraud)

Recommendation

#### Event recommendation (Eventbrite)

Frame  
Rank upcoming events per user

Metrics  
Registrations per impression; recall@k

Data  
Location, time, category affinity, social signals, price

Model  
Content + collaborative hybrid; geo filters

Serve  
Events expire: [index](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.") must refresh hourly

Watch  
Extreme [cold start](glossary.md#g-k8s "Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up."): every event is new, so content features dominate

[Deep dive →](#search)

Recommendation

#### Game recommendation

Frame  
Rank games for install and retained play

Metrics  
Install rate, day-7 retention

Data  
Play sessions, genres, spend, device capability

Model  
Sequence model over play history → ranker

Serve  
[Batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") nightly + real-time session boost

Watch  
Short-term installs vs long-term retention; whales skew training

[Deep dive →](#search)

Recommendation

#### Replacement product recommendation (Instacart)

Frame  
Given an out-of-stock item, rank substitutes

Metrics  
Acceptance rate of substitutes

Data  
Product embeddings, attributes, past accepted replacements, store inventory

Model  
Similarity retrieval + ranker on acceptance [labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.")

Serve  
Low-latency at picking time, inventory filter

Watch  
Similar ≠ acceptable (organic vs non-organic); learn from acceptances

[Deep dive →](#search)

Recommendation

#### Rental recommendation (Airbnb)

Frame  
Rank listings per search to maximise bookings

Metrics  
NDCG on bookings; booking conversion

Data  
Query, dates, price, listing quality, host response, embeddings of click sessions

Model  
Learning-to-rank (GBDT → DNN), listing embeddings from sessions

Serve  
Search-time ranking under 100 ms

Watch  
Two-sided market: guest preference and host acceptance both matter

[Deep dive →](#search)

Recommendation

#### Place recommendation

Frame  
Recommend nearby places to visit

Metrics  
Visits after recommendation; saves

Data  
Geo, category, ratings, time of day, user history

Model  
Geo-filtered candidates + personalised ranker

Serve  
Geo index (geohash/H3) + cache

Watch  
Popularity [bias](glossary.md#g-biasvar "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two."); stale business hours

[Deep dive →](#search)

Search

#### Text query search (full-text and semantic)

Frame  
Rank documents for a query

Metrics  
NDCG, MRR, click-through, zero-result rate

Data  
Query/doc text, [BM25](glossary.md#g-semantic "Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results."), embeddings, freshness, popularity

Model  
Hybrid retrieval → cross-encoder or LTR ranker

Serve  
Inverted + ANN index, query cache

Watch  
Exact identifiers need lexical; paraphrase needs dense: use both

[Deep dive →](#chunking)

Search

#### Image / video search

Frame  
Retrieve visual content by text or example

Metrics  
Recall@k, user engagement

Data  
Visual embeddings ([CLIP](glossary.md#g-clip "Contrastive learning teaches a model by showing it pairs that match and pairs that don't, and pushing matches together and mismatches apart. CLIP (OpenAI, 2021) used it on hundreds of millions of image–caption pairs, so pictures and their descriptions end up with similar numbers.")), captions, [OCR](glossary.md#g-multimodal "A multimodal model handles more than one kind of input, such as text and images, together. OCR turns pictures of text into text. A vision-language model can describe and answer questions about images.") text, metadata

Model  
Dual-encoder retrieval + re-ranking

Serve  
ANN over frame or keyframe embeddings

Watch  
Video is costly: index keyframes and captions, not every frame

[Deep dive →](#multimodal)

Search

#### Multimodal search (multimodal query)

Frame  
Query with image + text ("this sofa, in blue")

Metrics  
Recall@k, conversion

Data  
Joint embeddings, attributes

Model  
Composed retrieval: fuse image and text embeddings

Serve  
ANN with attribute filters

Watch  
[Fusion](glossary.md#g-fusion "Fusion is how a model combines different kinds of input, such as an image and some text. Early fusion mixes them at the very start, so the model treats them as one input. Late fusion processes each separately and only combines the conclusions at the end. Cross-attention is a middle way: the text side can 'look into' the image side whenever it needs to.") [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") matter; evaluate per query type

[Deep dive →](#multimodal)

Ranking

#### Newsfeed ranking

Frame  
Order candidate posts per user session

Metrics  
Engagement-weighted metrics, long-term retention, integrity metrics

Data  
Author affinity, post features, recency, predicted actions

Model  
Multi-task model predicting P(like, comment, share, hide) → weighted value

Serve  
Two-stage: candidate fetch + heavy ranker

Watch  
Engagement optimisation amplifies outrage; add integrity terms

[Deep dive →](#search)

Ranking

#### Ads serving (retrieval + ranking)

Frame  
Choose ads maximising expected value under auction

Metrics  
Revenue, CTR, advertiser ROI, user experience

Data  
User, context, ad creative, bids, budgets

Model  
Retrieval → pCTR/pCVR models → auction (bid × pCTR)

Serve  
Strict latency (~tens of ms), budget pacing

Watch  
[Calibration](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") is critical: auction prices depend on probabilities

[Deep dive →](#imbalance)

Ranking

#### Ads click prediction

Frame  
Estimate P(click \| user, ad, context)

Metrics  
Log loss, calibration, [AUC](glossary.md#g-auc "Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare."); online revenue

Data  
Sparse high-cardinality IDs, cross features

Model  
Wide-and-deep / factorisation machines / DCN, then GBDT features

Serve  
Online learning, feature [hashing](glossary.md#g-hashing "A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets.")

Watch  
Delayed and positional feedback; recalibrate after [sampling](glossary.md#g-sampling "Ways a model chooses each next token from its list of probabilities. Greedy: always the most likely. Top-k / top-p: pick randomly among only the most likely few. Beam search: keep several candidate sentences going and pick the best at the end.") negatives

[Deep dive →](#loss)

NLP

#### Named entity linking

Frame  
Link mentions to knowledge-base entries

Metrics  
Precision/recall of links, [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.")@1

Data  
Mention context, entity descriptions, popularity priors

Model  
Bi-encoder candidate retrieval → cross-encoder disambiguation

Serve  
Batch over documents, cache entity embeddings

Watch  
Ambiguous names ("Jordan"); NIL entities not in the KB

[Deep dive →](#bert)

NLP

#### Autocomplete / typeahead

Frame  
Predict query completions per keystroke

Metrics  
Keystrokes saved, acceptance rate, latency

Data  
Prefix, query logs, user history, trends

Model  
Trie of popular completions + small LM re-ranker

Serve  
Under 50 ms per keystroke, edge caching

Watch  
Offensive or defamatory suggestions; freshness for trending terms

[Deep dive →](#dsa)

NLP

#### Sentiment analysis

Frame  
Classify text polarity or aspects

Metrics  
Macro-F1 on labelled data

Data  
Text, emojis, domain lexicon

Model  
[Fine-tuned](glossary.md#g-pretrain "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.") BERT-style [encoder](glossary.md#g-encoders "An encoder turns an input (text, an image) into a list of numbers that captures its meaning. A vision encoder does this for images. A projector is a small translator that reshapes the vision encoder's numbers into the format a language model expects.") (or prompted LLM for low volume)

Serve  
Batch or real-time classifier service

Watch  
Sarcasm and domain shift; class [imbalance](glossary.md#g-imbalance "When one outcome is far rarer than the other, which is true of fraud, failures and market shocks.")

[Deep dive →](#bert)

NLP

#### Language identification

Frame  
Detect language of short text

Metrics  
Accuracy by language, especially short inputs

Data  
Character n-grams

Model  
fastText-style linear model on char n-grams

Serve  
Microsecond [CPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models.") inference

Watch  
Code-switching and very short strings

[Deep dive →](#classical)

NLP

#### Chatbot system

Frame  
Multi-turn assistant for a domain

Metrics  
Task success, CSAT, containment, safety rate

Data  
Conversation logs, knowledge base

Model  
LLM + [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") + tools, with memory

Serve  
Streaming, session state, [guardrails](glossary.md#g-guardrails "Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take.")

Watch  
[Hallucination](glossary.md#g-hallucination "When an AI model states something false with confidence, often a plausible-sounding detail it made up.") and scope creep; escalation to humans

[Deep dive →](#docintel)

NLP

#### Question answering system

Frame  
Answer questions from a corpus

Metrics  
Exact match/[F1](glossary.md#g-f1 "A confusion matrix counts the four outcomes: correctly flagged, wrongly flagged (false positives), wrongly missed (false negatives), correctly left alone. F1 combines precision and recall into one number."), [faithfulness](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading."), citation accuracy

Data  
Documents, Q&A pairs

Model  
Retriever + reader/LLM (RAG)

Serve  
Hybrid index + [reranker](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.")

Watch  
Unanswerable questions need abstention

[Deep dive →](#rag)

CV

#### Image blurring (faces, plates)

Frame  
Detect and blur sensitive regions

Metrics  
Recall of faces and plates (misses are privacy breaches)

Data  
Images with boxes

Model  
Object detector (YOLO/DETR family)

Serve  
Batch GPU pipeline

Watch  
Recall over precision: a missed face is worse than an extra blur

[Deep dive →](#imbalance)

CV

#### OCR / text recognition

Frame  
Extract text from images and documents

Metrics  
Character/word error rate, field accuracy

Data  
Scanned pages, photos

Model  
Detection + recognition models, or a [VLM](glossary.md#g-vlm "A language model that can also look at images. The image is cut into small squares (patches); each is turned into numbers and handed to the language model as if it were a word: a 'visual token'.") for layout

Serve  
Batch with confidence scores

Watch  
Low-confidence fields to human review

[Deep dive →](#pdfs)

AV

#### Self-driving: perception, prediction, planning

Frame  
Perceive scene, forecast agents, plan a safe trajectory

Metrics  
Detection mAP, trajectory error (ADE/FDE), disengagements, safety

Data  
Camera, lidar, radar, HD maps

Model  
Multi-sensor fusion → trajectory forecasting → planner

Serve  
On-vehicle real-time, redundancy

Watch  
Long tail of rare events; simulation and safety cases

[Deep dive →](#multimodal)

AV

#### Pedestrian jaywalking detection

Frame  
Flag pedestrians likely to cross unexpectedly

Metrics  
Recall at low false-alarm rate, lead time

Data  
Video tracks, pose, location context

Model  
Detector + tracker + intent classifier over sequences

Serve  
Edge inference

Watch  
Lead time vs false alarms; varied lighting

[Deep dive →](#imbalance)

AV

#### Ride matching

Frame  
Match riders and drivers to minimise wait and cost

Metrics  
Wait time, [utilisation](glossary.md#g-littleslaw "Little's law: the number of people waiting equals the arrival rate multiplied by how long each waits. Utilisation is how busy a server is. As utilisation approaches 100%, queues grow explosively."), cancellations

Data  
Supply/demand, ETAs, locations

Model  
ETA models + optimisation (bipartite matching), RL for dispatch

Serve  
Batched matching windows every few seconds

Watch  
Greedy nearest-driver is suboptimal; batching trades latency for global efficiency

[Deep dive →](#rl)

Other

#### Proximity service (Yelp)

Frame  
Find nearby businesses fast

Metrics  
Latency, recall within radius

Data  
Locations, categories, ratings

Model  
Geo index (geohash, quadtree) + ranking

Serve  
Read-heavy, replicated geo index

Watch  
Hot spots in dense cities; boundary cases across cells

[Deep dive →](#dsa)

Other

#### Food delivery time estimation

Frame  
Predict delivery ETA

Metrics  
MAE, P90 error, on-time rate

Data  
Restaurant prep times, courier location, traffic, weather

Model  
GBDT or [quantile regression](glossary.md#g-classical "Long-established statistical methods: fitting lines and curves to data (regression and GLMs), and summarising many variables into a few main directions (PCA)."); promise P80 not mean

Serve  
Real-time features, re-estimates en route

Watch  
Asymmetric cost: late hurts more than early, so predict quantiles

[Deep dive →](#classical)

Other

#### Harmful content / spam detection

Frame  
Classify content for policy violations

Metrics  
Precision at action [threshold](glossary.md#g-score "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it."), prevalence of harm, appeal rate

Data  
Text, images, account signals, graph

Model  
Ensemble of classifiers + rules + human review

Serve  
Real-time filter + [async](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") deep review

Watch  
Adversarial adaptation; precision for auto-removal, recall for review

[Deep dive →](#fraud)

Other

#### Multimodal harmful content detection

Frame  
Detect violations across image + text together

Metrics  
Recall at fixed precision per policy

Data  
Image, caption, OCR, audio transcripts

Model  
Multimodal encoder with fused heads

Serve  
Cascade: cheap filters then multimodal model

Watch  
Meaning emerges from the combination (benign image + text)

[Deep dive →](#multimodal)

Other

#### Fraud detection system

Frame  
Score events for fraud and decide

Metrics  
PR-AUC, precision at block rate, losses prevented

Data  
Velocity, device, graph, sequences

Model  
GBDT + sequence/graph models + rules

Serve  
Real-time scoring, review [queue](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.")

Watch  
Delayed, noisy, selective, adversarial labels

[Deep dive →](#fraud)

Other

#### Healthcare diagnosis system

Frame  
Assist clinicians with diagnosis or triage

Metrics  
Sensitivity/specificity at clinical thresholds, calibration, subgroup parity

Data  
Imaging, EHR, labs

Model  
Domain models with uncertainty, clinician-in-the-loop

Serve  
Integrated in clinical workflow, audited

Watch  
Regulation, liability, [dataset](glossary.md#g-dataset "A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards.") shift between hospitals

[Deep dive →](#guardrails)

GenAI

#### RAG document Q&A ("chat with your docs")

Frame  
Answer from private documents with citations

Metrics  
Recall@k, faithfulness, citation accuracy

Data  
[Parsed](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.") [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") + metadata + ACLs

Model  
Hybrid retrieval → reranker → LLM

Serve  
Async [API](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429)."), caches, LLM gateway

Watch  
Parsing and versioning dominate quality

[Deep dive →](#docintel)

GenAI

#### LLM customer-support chatbot

Frame  
Resolve support conversations

Metrics  
Resolution and deflection rate, CSAT, escalation quality

Data  
KB articles, ticket history, account data via tools

Model  
RAG + tools + escalation policy

Serve  
Streaming, session memory, guardrails

Watch  
Wrong refunds and promises: human approval for actions

[Deep dive →](#agents)

GenAI

#### Enterprise / semantic search with LLM answers

Frame  
Search across company content with a summary answer

Metrics  
NDCG + answer faithfulness, adoption

Data  
Connectors with permissions

Model  
Hybrid search + optional generated answer

Serve  
Permission-filtered index

Watch  
Leaking documents a user can't open: ACLs at retrieval

[Deep dive →](#docintel)

GenAI

#### Content generation / summarisation at scale

Frame  
Generate or summarise millions of items

Metrics  
Human-rated quality, factual consistency, cost per item

Data  
Source items, style guides

Model  
Small fine-tuned or prompted model, batch

Serve  
Batch API, queue, caching

Watch  
Cost and consistency: evaluate on samples continuously

[Deep dive →](#production)

GenAI

#### LLM-based recommendation / personalisation

Frame  
Use LLMs to explain or re-rank recommendations

Metrics  
Offline NDCG, online engagement, latency

Data  
Item text, user history summaries

Model  
Classic retrieval + LLM re-ranker or explanation

Serve  
LLM only on the final few items

Watch  
Latency and cost: keep the LLM off the candidate stage

[Deep dive →](#search)

GenAI

#### LLM chatbot at scale (1M DAU)

Frame  
Serve a general chat feature cheaply and fast

Metrics  
[TTFT](glossary.md#g-prefill "The two phases of a language model's work. Prefill reads the whole input at once (fast per token, done in parallel). Decode writes the answer one token at a time (slower). Time-to-first-token mostly measures prefill."), TPOT, [p99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides."), cost per conversation, CSAT

Data  
Sessions, history

Model  
Router: small and frontier models; caching

Serve  
Gateway → context builder → safety → LLM → stream

Watch  
Capacity math first (see below)

[Deep dive →](#production)

GenAI

#### LLM inference and serving platform

Frame  
Host many models for many teams

Metrics  
TTFT, tokens/s, GPU utilisation, cost per request

Data  
Model registry, traffic

Model  
vLLM/Triton with continuous batching, paged [KV](glossary.md#g-kvcache "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation.")

Serve  
Scheduler → workers → streaming → billing

Watch  
Multi-tenant fairness, GPU scarcity, prefill/decode split

[Deep dive →](#llm)

GenAI

#### On-device / small-model assistant

Frame  
Run an assistant locally on a phone or laptop

Metrics  
Latency, battery, quality vs server model

Data  
[Distilled](glossary.md#g-quantisation "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.") data from a larger teacher

Model  
Small quantised model (INT4), LoRA adapters per feature

Serve  
On-device runtime, server [fallback](glossary.md#g-fallback "A backup option the system switches to when the main one fails: another model, another provider or a saved answer.")

Watch  
Memory and thermals; privacy is the win

[Deep dive →](#posttraining)

GenAI

#### Cross-conversation memory

Frame  
Remember user facts across sessions

Metrics  
Recall correctness, user satisfaction, deletion compliance

Data  
Extracted facts

Model  
Bitemporal store + retrieval

Serve  
Async write path, bounded read

Watch  
Stale and conflicting memories; privacy

[Deep dive →](#memory)

GenAI

#### Real-time LLM search engine

Frame  
Answer from the live web with citations

Metrics  
Freshness, faithfulness, latency

Data  
Web index + live fetch

Model  
Search → fetch → extract → synthesise with citations

Serve  
Parallel fetches, caching, timeouts

Watch  
Source quality and injection from web pages

[Deep dive →](#guardrails)

GenAI

#### Content / policy moderation with LLMs

Frame  
Classify content against a written policy

Metrics  
Precision/recall per policy, appeal overturn rate

Data  
Policy text, labelled examples

Model  
Small classifiers for volume, LLM for ambiguous cases

Serve  
Cascade by confidence

Watch  
LLM cost at volume; policy [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.")

[Deep dive →](#production)

Agentic

#### Agentic assistant (planning, tools, memory)

Frame  
Complete multi-step tasks for a user

Metrics  
Task success, steps per task, escalation rate

Data  
Tool APIs, user context

Model  
Planner-executor graph with HITL

Serve  
Durable [checkpoints](glossary.md#g-checkpoint "Saving the exact state of a task partway through, so it can pause and resume later, even after a restart."), step budgets

Watch  
Autonomy level must match risk

[Deep dive →](#agents)

Agentic

#### Coding assistant / coding agent

Frame  
Read a repo, propose or make changes

Metrics  
Tests passing, acceptance rate, regressions

Data  
Repo index (code RAG), tests, docs

Model  
Agent with code search, edit, run-tests tools

Serve  
[Sandboxed](glossary.md#g-sandbox "A sandbox is an isolated environment where code or an agent can run without touching real systems. A kill switch stops a running system immediately.") execution

Watch  
Verification by tests, not by the model's say-so

[Deep dive →](#agents)

Agentic

#### Support-ticket triage and resolution agent

Frame  
Classify, resolve or escalate tickets

Metrics  
Resolution rate, action error rate, CSAT

Data  
Tickets, KB, order systems

Model  
Classifier → orchestrator → tools → guardrails

Serve  
[Shadow](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") → draft-only → limited auto-action

Watch  
[Idempotent](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.") refunds; termination logic

[Deep dive →](#agents)

Agentic

#### Multi-agent research system (cited report)

Frame  
Research a question and produce a cited report

Metrics  
Citation precision, factuality, cost per report

Data  
Web and internal sources

Model  
Orchestrator + search/extraction/synthesis agents + verifier

Serve  
Parallel sub-agents, budget caps

Watch  
Prefer a single agent unless decomposition pays

[Deep dive →](#agents)

Agentic

#### Unified agent over email, calendar, docs and chat

Frame  
Act across a user's workspace

Metrics  
Task success, wrong-action rate

Data  
Connectors with user permissions

Model  
Router to tool-specific sub-agents

Serve  
User-scoped tokens, approvals

Watch  
Injection via incoming email: [taint tracking](glossary.md#g-taint "Defences against prompt injection. Taint tracking labels every piece of data with where it came from; data from untrusted documents is 'tainted' and can't drive sensitive actions. CaMeL (a design from Google DeepMind) keeps a planner that never reads untrusted text. Least privilege gives the AI only the permissions it needs; an allowlist names the only destinations allowed.")

[Deep dive →](#guardrails)

### Agentic design templates: what to cover, and what earns extra credit

> **💡 In plain words**
>
> For each common AI-assistant design question, two columns: what you **must** mention to pass, and the advanced points that impress. For example, for a company document assistant, you must cover reading and indexing documents, search, references and access rights; extra credit goes to rewriting questions, multi-step questions, handling deletions and compliance, and saying "not found" when appropriate.

| Template                       | Must cover                                                                                                    | Bar-raiser moves                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
|--------------------------------|---------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LLM chatbot at scale           | Session state, streaming and TTFT, token budgeting, safety, caching, evals, cost                              | Routing by difficulty, KV-cache reuse and continuous batching, multi-region failover, capacity maths                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Enterprise RAG assistant       | Ingestion and re-indexing, chunking, embedder and store, hybrid + rerank, citations, ACLs, faithfulness evals | [Query rewriting](glossary.md#g-hyde "Techniques that improve a question before searching: rewriting a follow-up into a full question, searching with several phrasings, or (HyDE) having the AI draft a hypothetical answer and searching for passages similar to that."), [multi-hop](glossary.md#g-kg "A knowledge graph stores facts as links between things ('swap X is governed by agreement Y'). Multi-hop questions need several of these links chained together to answer."), deletion and compliance, abstention, semantic caching, agentic RAG |
| Inference and serving platform | GPU hosting, batching, KV cache, autoscaling, TTFT/TPOT/p99, cost per request                                 | Paged [attention](glossary.md#g-transformer "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning."), [speculative decoding](glossary.md#g-speculative "A speed-up where a small, fast model guesses the next several tokens and the big model checks them all at once, keeping the ones it agrees with."), prefill/decode split, quantisation with quality gates, multi-tenant fairness                                                                             |
| Agentic support workflow       | Autonomy level, tool permissions, per-ticket state, HITL, side-effect guardrails, task-success evals          | Agent vs workflow justified, idempotency keys, [rollback](glossary.md#g-rollback "Safe ways to release changes. A canary sends a small share of traffic to the new version first. Blue-green keeps the old version running alongside so traffic can switch back instantly. A rollback returns to the previous version."), step budgets, shadow → draft-only → limited auto-action                                                                                                                                                                         |
| Multi-agent research system    | Decomposition, parallel vs sequential, shared scratchpad, citation tracking, conflict resolution              | Budget caps and loop detection, partial-failure handling, verifier gates, preferring one agent when it suffices                                                                                                                                                                                                                                                                                                                                                                                                                                           |

### Agentic pattern catalogue

> **💡 In plain words**
>
> A glossary of 20 ways to organise AI agents, each in one line. The main families: **chaining and routing** (fixed steps, or sending each task down the right path); **parallel and delegated work** (many calls at once, or a coordinator handing tasks to specialists); **reasoning styles** (think first, think-act-observe, plan everything first); **self-improvement** (critique and revise, or learn across attempts); and **multi-agent set-ups** (supervisors, teams, debates judged by another agent). In an interview, pick the simplest pattern that fits and say why.

**[Prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") chaining**Sequential prompts with gates

**Routing**Send each task to the right model or path

**Parallelisation**Many calls at once, aggregate

**Orchestrator–workers**Decompose, delegate, synthesise

**Chain-of-thought**Reason before answering

**[ReAct](glossary.md#g-react "Ways an AI uses tools. Function calling: the model outputs a precise request to run a named tool with arguments. ReAct: the model alternates reasoning ('I need the policy') and acting (calling a tool). Structured output: the answer is forced into a fixed format like a form, so code can read it.")**Reason, act, observe, repeat

**ReWOO**Plan all tool calls up front, run in parallel

**CodeAct**Act by writing code run in a sandbox

**Evaluator–optimiser**A second model critiques until accepted

**Reflection**Critique and revise within a session

**Reflexion**Learn across attempts via memory

**Agentic RAG**The agent decides when and what to retrieve

**Plan-and-execute**Planner writes the plan, executor runs it

**Supervisor**Central agent coordinates specialists

**Hierarchical teams**Supervisors of supervisors

**Decentralised collaboration**Peers refine each other's work

**Debate**Agents argue, a judge decides

**Mixture of agents**Router picks an expert agent

**Tool use / [MCP](glossary.md#g-mcp "Two emerging standards. MCP (Model Context Protocol) is a standard way for AI agents to connect to tools and data. A2A (agent-to-agent) is a standard way for separate agents to find each other and hand over tasks.")**Call tools, via a standard protocol

**Agents as tools**One agent is another's tool

### ⚖️ The trade-off card

**Why this**

One method applied to many problems beats [memorised](glossary.md#g-overfitting "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.") answers: the same steps (the business goal, how to measure success, data, model, running it, what can go wrong) work for every design.

**Where it breaks**

- Reciting a template without adapting it to the question.
- Skipping the numbers: request volumes, costs, response times.
- Designing the complicated version first.

**How you'd know it's getting worse**

- Score yourself against the checklist after each practice.
- Time to a first complete sketch (aim for five minutes).
- How many gaps the interviewer had to point out.

#### ⚙️ The technical version, for the interview

**Why this**

One method applied to many problems beats memorised answers: framing, metrics, data, model, serving and failure modes transfer across every design.

**Where it breaks**

- Reciting a template without adapting it to the scenario's constraints.
- Skipping the numbers: no QPS, tokens or [latency budget](glossary.md#g-observability "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it.").
- Designing the complex version first.

**How you'd know it's getting worse**

- Run the self-grading checklist after each mock.
- Time to a first end-to-end diagram (aim for five minutes).
- Count the red flags the interviewer had to prompt you about.

### 🎤 Say it in the room

> "Let me frame it first: who are the users, what decision does the system make, what's success offline and online, and what are the latency, scale, privacy and cost limits? I'll sketch an MVP end to end, data to serving to monitoring, then go deep where you'd like. Throughout I'll name the trade-off for each choice, how it fails, and how we'd detect that. I'll finish with rollout and the next iteration."

---
[← Chapter 31](31-gym.md) · [Contents](../README.md#chapters) · [Chapter 33 →](33-breadth.md)
