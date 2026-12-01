# The words, explained

Every technical term in the course, in plain English. Each entry has a story within the story: Rosa's corner bakery, a small business with the same problems as a large AI system.

[A/B test and shadow mode](#g-abtest) · [Accuracy, and why it misleads on rare events](#g-accuracy) · [AI agent, tools and human-in-the-loop](#g-agent) · [API, service and rate limit](#g-api) · [Batching](#g-batching) · [BERT and GPT (two kinds of language model)](#g-bert) · [Bias and variance](#g-biasvar) · [Bordereau (plural bordereaux)](#g-bordereau) · [Caching](#g-cache) · [Calibration](#g-calibration) · [Checkpoint and durable state](#g-checkpoint) · [Chunking](#g-chunk) · [Claims leakage](#g-leakage_ins) · [Class imbalance (rare events)](#g-imbalance) · [Classification and regression](#g-classreg) · [Clustering and anomaly detection](#g-clustering) · [Concurrency, async and parallel processing](#g-concurrency) · [Context window](#g-context) · [Contextual bandit](#g-bandit) · [Conversational memory](#g-memory) · [Cross-validation](#g-crossval) · [Data leakage](#g-leakage) · [Dataset and snapshot](#g-dataset) · [Decision trees, random forests and gradient boosting](#g-trees) · [Deployment, container and Docker](#g-deploy) · [Drift](#g-drift) · [Embedding](#g-embedding) · [Fallback](#g-fallback) · [Feature](#g-feature) · [Golden set (evaluation set)](#g-golden) · [Guardrails](#g-guardrails) · [Hallucination](#g-hallucination) · [Idempotency](#g-idempotency) · [Label (outcome)](#g-label) · [Large language model (LLM)](#g-llm) · [Latency](#g-latency) · [Loss function (scoring the model's mistakes)](#g-loss) · [Machine learning, AI and deep learning](#g-ml) · [Model routing](#g-routing) · [Monitoring and alerts](#g-monitoring) · [Multimodal model, OCR and vision-language model](#g-multimodal) · [Neural network](#g-neural) · [Overfitting (memorising)](#g-overfitting) · [p99 (the slowest 1%)](#g-p99) · [Parsing](#g-parse) · [Pre-training, fine-tuning and LoRA](#g-pretrain) · [Precision and recall](#g-precrec) · [Probability score and threshold (cut-off)](#g-score) · [Prompt and prompt engineering](#g-prompt) · [Prompt injection](#g-injection) · [Quantisation and distillation](#g-quantisation) · [Queue](#g-queue) · [Regularisation](#g-regularisation) · [Reinforcement learning, reward and policy](#g-rl) · [Reranker and top-k](#g-rerank) · [Retraining](#g-retrain) · [Retrieval-augmented generation (RAG)](#g-rag) · [Retry, backoff and circuit breaker](#g-retry) · [Search by meaning and keyword search (hybrid search)](#g-semantic) · [Statistical (classical) models: regression, GLMs, PCA](#g-classical) · [Statistical significance and p-value](#g-significance) · [Supervised and unsupervised learning](#g-supervised) · [Survivorship bias](#g-survivorship) · [Temperature](#g-temperature) · [Throughput](#g-throughput) · [Token](#g-token) · [Training, gradient and backpropagation](#g-gradient) · [Training, validation and test data](#g-split) · [Transformer and attention](#g-transformer) · [Vector database and index](#g-vectordb)

## Data and testing

<a id="g-dataset"></a>
### Dataset and snapshot

**A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards.**

*At Rosa's bakery:* Rosa runs a corner bakery. Every evening she photographs the sales book before her nephew 'tidies it up'. When she later asks why croissant sales looked so good last March, she can open the photo from that night, not the tidied version.

*At Bernoulli Re:* Bernoulli Re keeps a dated copy of its two million historical claims, so any result can be reproduced months later.

*Why it matters:* If the data underneath a result can change, nobody can check the result. Snapshots make every number auditable.

<a id="g-feature"></a>
### Feature

**One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.**

*At Rosa's bakery:* To guess how many loaves to bake, Rosa looks at the day of the week, the weather forecast and whether there's a football match. Those three things are her features.

*At Bernoulli Re:* For a claim: the amount claimed, how many days after the incident it was reported, and how many claims the customer made before.

*Why it matters:* A model can only learn from the features it's given. Choosing good ones usually matters more than choosing a clever model.

<a id="g-label"></a>
### Label (outcome)

**The answer we want the model to predict, recorded for past cases: what actually happened.**

*At Rosa's bakery:* Next to each day in her book, Rosa writes whether she sold out or had bread left over. That note is the label her nephew's spreadsheet tries to predict.

*At Bernoulli Re:* Whether a past claim turned out to involve overpayment or fraud. It's often only known weeks later, after an investigation.

*Why it matters:* Labels are expensive and slow to arrive. Many problems in the course come from labels that are late, missing or wrong.

<a id="g-split"></a>
### Training, validation and test data

**Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).**

*At Rosa's bakery:* Rosa's nephew is learning to predict sales. She lets him study January to September, check his method on October, and only at the very end shows him November, which he has never seen. If he had seen November while practising, his 'prediction' would just be memory.

*At Bernoulli Re:* Claims are split so the same customer never appears in both the learning and the testing parts.

*Why it matters:* A test score is only meaningful if the model has never seen the test data. Otherwise it measures memory, not skill.

<a id="g-leakage"></a>
### Data leakage

**When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.**

*At Rosa's bakery:* Rosa's nephew proudly predicts sales perfectly, until she notices his spreadsheet includes a column called 'loaves thrown away'. That's only known after the day ends. In the morning, when the prediction is needed, it doesn't exist.

*At Bernoulli Re:* A 'claim closed' flag in the training data gives away the answer, because claims are closed after the outcome is known.

*Why it matters:* Leakage is the most common reason a model that looked brilliant fails on day one in production.

<a id="g-survivorship"></a>
### Survivorship bias

**Drawing conclusions only from the cases that survived, because the failures dropped out of the data.**

*At Rosa's bakery:* Rosa reads that every bakery on the high street has been open for over twenty years and concludes bakeries are safe businesses. She's forgotten the twelve that closed and are no longer on the street to count.

*At Bernoulli Re:* Studying only claims that are still open misses everything learned from the ones settled long ago.

*Why it matters:* It systematically flatters results. The fix is to keep the failures in the data.

<a id="g-overfitting"></a>
### Overfitting (memorising)

**When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.**

*At Rosa's bakery:* Rosa's nephew notices that in the training months, sales were high on every day whose date contains a 7. His rule fits last year perfectly and is useless next year.

*At Bernoulli Re:* The first claims model scored 99.6% on last year's claims by memorising them, then failed on new ones.

*Why it matters:* An overfit model gives false confidence. The defence is always testing on data the model has never seen.

<a id="g-biasvar"></a>
### Bias and variance

**Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.**

*At Rosa's bakery:* Rosa's first rule, 'always bake 100 loaves', ignores everything (high bias). Her nephew's rule changes wildly with every rainy Tuesday (high variance). The best rule sits in between.

*At Bernoulli Re:* A rule that flags every claim over £10,000 is high-bias; a deep model that memorised individual claims is high-variance.

*Why it matters:* Knowing which problem you have tells you the fix: a more capable model for bias, more data or simplification for variance.

<a id="g-regularisation"></a>
### Regularisation

**Deliberately limiting how complicated a model can become, so it learns general patterns rather than noise.**

*At Rosa's bakery:* Rosa tells her nephew his ordering rule may use at most three factors. It's slightly less precise on last year, and much better next year.

*At Bernoulli Re:* Capping how detailed the claims model's decision rules can be.

*Why it matters:* It's the standard cure for overfitting.

<a id="g-crossval"></a>
### Cross-validation

**Testing a model several times on different slices of the data and averaging, so one lucky or unlucky slice doesn't decide the result.**

*At Rosa's bakery:* Instead of judging her nephew on November alone, Rosa tests him on each month in turn and looks at the average.

*At Bernoulli Re:* Comparing two claims models on the same five slices of history.

*Why it matters:* It turns a single noisy score into a reliable one.

<a id="g-significance"></a>
### Statistical significance and p-value

**A way to judge whether a difference is real or could easily be chance. The p-value is the probability of seeing a difference this large if there were really no difference.**

*At Rosa's bakery:* Rosa's new sourdough sold 3 more loaves than the old one last week. Is it better, or was it just a sunny week? If such a gap happens by chance one week in three, she shouldn't change her recipe on that evidence.

*At Bernoulli Re:* Checking whether a new claims model's small improvement is bigger than random variation.

*Why it matters:* It stops organisations changing course on a fluke.

<a id="g-abtest"></a>
### A/B test and shadow mode

**An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.**

*At Rosa's bakery:* Rosa sells the new sourdough on Mondays, Wednesdays and Fridays and the old one on the other days for a month. Before that, she baked a few new loaves just to taste, without selling them: shadow mode.

*At Bernoulli Re:* The new claims model scores live claims silently for a month before it is allowed to influence decisions.

*Why it matters:* It's the last and strongest proof that a change helps, in real conditions.

<a id="g-golden"></a>
### Golden set (evaluation set)

**A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.**

*At Rosa's bakery:* Rosa keeps ten 'test customers' whose usual orders she knows by heart. Whenever she trains a new assistant, she checks whether they serve those ten correctly.

*At Bernoulli Re:* 300 questions about policy wordings with answers checked by senior adjusters.

*Why it matters:* Without a golden set, quality is opinion. With one, it's a number you can track.

## Models and learning

<a id="g-ml"></a>
### Machine learning, AI and deep learning

**AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound.**

*At Rosa's bakery:* Rosa could write a rule book for her new assistant (traditional software), or let him watch a thousand customers and learn what they usually want (machine learning). Teaching him to recognise every pastry from a photo would need deep learning.

*At Bernoulli Re:* Claims scoring is machine learning; reading adjusters' notes and photos uses deep learning.

*Why it matters:* Knowing which one a problem needs avoids paying for heavy AI where a simple method will do.

<a id="g-supervised"></a>
### Supervised and unsupervised learning

**Supervised learning learns from past examples where the right answer is known. Unsupervised learning looks for structure, such as groups or oddities, when no answers are recorded.**

*At Rosa's bakery:* Rosa can teach her assistant from receipts that say what each customer ordered (supervised), or ask him to sort the regulars into natural groups on his own: early commuters, school-run parents, weekend families (unsupervised).

*At Bernoulli Re:* Predicting fraud from confirmed past cases is supervised; spotting unusual new patterns no one has labelled is unsupervised.

*Why it matters:* If you have reliable past answers, use them. If you don't, unsupervised methods help decide what to look at first.

<a id="g-classreg"></a>
### Classification and regression

**Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).**

*At Rosa's bakery:* 'Will we sell out of croissants today?' is classification. 'How many croissants will we sell?' is regression.

*At Bernoulli Re:* Whether a claim involves leakage (classification); what it will finally cost (regression).

*Why it matters:* The type of question decides the type of model and the way it's scored.

<a id="g-trees"></a>
### Decision trees, random forests and gradient boosting

**A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.**

*At Rosa's bakery:* Rosa's flowchart: 'Is it Saturday? Is it raining?' and so on, ending in a number of loaves. One flowchart makes odd mistakes. Asking a hundred staff to each make their own and averaging them (a forest) is steadier. Having each new member of staff fix only what the last one got wrong (boosting) is often the most accurate.

*At Bernoulli Re:* Bernoulli Re's main claims-scoring model is gradient boosting.

*Why it matters:* For tables of numbers, these are usually the most accurate methods for the effort.

<a id="g-neural"></a>
### Neural network

**A model made of many layers of simple calculations, loosely inspired by the brain. Each layer transforms its inputs a little, and together they can learn very complex patterns.**

*At Rosa's bakery:* Rosa's apprentice learns in stages: first to tell crust from crumb, then to judge rise, then to call a loaf ready. Each stage builds on the one before, like the layers of a network.

*At Bernoulli Re:* Used to read adjusters' notes and damage photos.

*Why it matters:* Powerful for text and images, but more expensive and harder to explain than simpler models.

<a id="g-loss"></a>
### Loss function (scoring the model's mistakes)

**The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller.**

*At Rosa's bakery:* Rosa's rule for her nephew: being 5 loaves short costs a little, but running out completely on a Saturday costs a lot, because regulars go elsewhere. That rule decides which mistakes he works hardest to avoid.

*At Bernoulli Re:* Cross-entropy penalises being confident that a claim is fine when it was fraud.

*Why it matters:* The loss function is how you tell the model what you care about. Get it wrong and it optimises the wrong thing.

<a id="g-gradient"></a>
### Training, gradient and backpropagation

**Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.**

*At Rosa's bakery:* Rosa adjusts her recipe each morning: the loaf was too dense, so a little more water tomorrow, a little less flour. Small, repeated corrections in the direction that helps.

*At Bernoulli Re:* The claims model is nudged millions of times until its scores match past outcomes as closely as possible.

*Why it matters:* Understanding this explains why training can stall, and why the choice of loss function matters.

<a id="g-score"></a>
### Probability score and threshold (cut-off)

**Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it.**

*At Rosa's bakery:* Rosa's forecast says there's a 70% chance of rain. Whether she bakes extra soup rolls depends on her cut-off: at 50% she would, at 80% she wouldn't.

*At Bernoulli Re:* Claims scoring above the cut-off go to investigators; the cut-off is set so about 200 a month are sent.

*Why it matters:* The model gives the score; the business chooses the cut-off, based on cost and capacity.

<a id="g-precrec"></a>
### Precision and recall

**Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.**

*At Rosa's bakery:* Rosa's smoke alarm goes off 10 times a year and there's real smoke 4 times: precision 40%. There were 5 real smoke incidents and it caught 4: recall 80%. A more sensitive alarm catches more fires but cries wolf more often.

*At Bernoulli Re:* Precision: of the 200 claims sent to investigators, how many involved leakage. Recall: of all leakage claims, how many were sent.

*Why it matters:* Raising one usually lowers the other. The business decides the balance.

<a id="g-accuracy"></a>
### Accuracy, and why it misleads on rare events

**Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.**

*At Rosa's bakery:* Rosa's oven has broken twice in 700 days. A gadget that always says 'the oven is fine' is 99.7% accurate and has never once warned her.

*At Bernoulli Re:* With 1 claim in 70 involving leakage, 'nothing is ever wrong' scores 98.5%.

*Why it matters:* For rare events, use precision and recall instead.

<a id="g-imbalance"></a>
### Class imbalance (rare events)

**When one outcome is far rarer than the other, which is true of fraud, failures and market shocks.**

*At Rosa's bakery:* Out of every 100 customers, one wants a gluten-free loaf. If Rosa plans only for the typical customer, that one is always disappointed, and that one is a loyal regular.

*At Bernoulli Re:* About 1 claim in 70 involves leakage.

*Why it matters:* Rare events need different measurements and sometimes extra weight in training.

<a id="g-calibration"></a>
### Calibration

**Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?**

*At Rosa's bakery:* Rosa's weather app says '30% rain' on many days. If it rains on about 3 in 10 of those days, the app is well calibrated. If it rains on 7 in 10, the numbers can't be trusted, even if it ranks days well.

*At Bernoulli Re:* Investigators need to trust that a score of 0.4 really means a 40% chance.

*Why it matters:* Calibrated probabilities can be used directly in cost and capacity decisions.

<a id="g-classical"></a>
### Statistical (classical) models: regression, GLMs, PCA

**Long-established statistical methods: fitting lines and curves to data (regression and GLMs), and summarising many variables into a few main directions (PCA).**

*At Rosa's bakery:* Rosa notices that every extra degree of temperature sells about 2 more iced coffees: a straight-line regression. She also notices that 'warm', 'sunny' and 'weekend' tend to come together, so one 'nice day' score captures most of them: that's what PCA does.

*At Bernoulli Re:* Actuaries' GLMs estimate the expected cost of a claim.

*Why it matters:* Simple, fast and explainable, and often good enough.

<a id="g-clustering"></a>
### Clustering and anomaly detection

**Clustering groups similar cases together without being told the groups. Anomaly detection finds cases that don't fit any normal pattern.**

*At Rosa's bakery:* Without being told, Rosa notices three kinds of morning customer. One day a man orders 40 baguettes at 6 a.m.: that's an anomaly worth a second look.

*At Bernoulli Re:* Unusual claims with no fraud label yet are sent for review to learn what they are.

*Why it matters:* Useful when there are no labels yet, to decide what to investigate first.

<a id="g-rl"></a>
### Reinforcement learning, reward and policy

**Learning to make a sequence of decisions by trying actions and seeing their results. The reward is the score for each outcome; the policy is the learned rule for what to do in each situation.**

*At Rosa's bakery:* Rosa's apprentice learns when to take bread out of the oven. Too early: doughy (bad). Too late: burnt (bad). Over many batches he learns a rule for each oven and dough. That rule is his policy, and the customers' reactions are the reward.

*At Bernoulli Re:* Learning whether to pay, ask for documents or refer each claim, from how past decisions turned out.

*Why it matters:* Suited to decisions whose consequences come later. Rewards must be designed carefully, or the system finds loopholes.

<a id="g-bandit"></a>
### Contextual bandit

**The simplest kind of reinforcement learning: one decision at a time, chosen using the situation, then learning from the result.**

*At Rosa's bakery:* Each morning Rosa chooses which special to put in the window, depending on the weather, and notes how it sells. She's not planning a sequence, just making one good choice per day and learning.

*At Bernoulli Re:* Choosing the best single action for each claim.

*Why it matters:* Much easier to test safely than full reinforcement learning.

## Language AI

<a id="g-llm"></a>
### Large language model (LLM)

**An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.**

*At Rosa's bakery:* Rosa's assistant has read every recipe book ever printed. Ask him anything about baking and he answers fluently, but he has never seen her shop, and sometimes he confidently describes a recipe that doesn't exist.

*At Bernoulli Re:* Used to answer adjusters' questions and draft claim summaries.

*Why it matters:* Powerful and flexible, but it predicts plausible text, which isn't always true text.

<a id="g-token"></a>
### Token

**The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.**

*At Rosa's bakery:* Rosa's ticket machine prints orders in fixed-size chunks. 'Croissant' fits in one chunk; 'pain au chocolat with extra almonds' takes several. The bakery pays per chunk printed.

*At Bernoulli Re:* A 40-page policy document is about 20,000 tokens.

*Why it matters:* Tokens decide the cost, the speed and how much text fits in one request.

<a id="g-transformer"></a>
### Transformer and attention

**The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.**

*At Rosa's bakery:* When Rosa reads 'the delivery from the mill was late again, so it cost us the morning rush', she links 'it' to 'late delivery', not to 'mill' or 'rush'. Attention is the model doing that linking for every word at once.

*At Bernoulli Re:* Lets the model understand that 'changed their story twice' in an adjuster's note is a warning sign.

*Why it matters:* It's why AI can now read text with real understanding of context.

<a id="g-context"></a>
### Context window

**The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.**

*At Rosa's bakery:* Rosa's assistant can hold only one tray of order slips at a time. Give him more slips and the oldest fall off the back, forgotten.

*At Bernoulli Re:* A few long policy documents can fill it, so only the relevant clauses are sent.

*Why it matters:* It limits how much evidence each answer can use, and filling it costs money and time.

<a id="g-temperature"></a>
### Temperature

**A setting that controls how adventurous a language model's word choices are. Low gives consistent, predictable answers; high gives varied, creative ones.**

*At Rosa's bakery:* Asked to name the day's special, Rosa's careful assistant always says 'sourdough' (low temperature). Her imaginative one invents 'rosemary-honey twist' (high temperature). One is reliable, the other inspiring.

*At Bernoulli Re:* Kept low for coverage answers so the same question gets the same wording.

*Why it matters:* Low temperature makes answers consistent, not correct.

<a id="g-hallucination"></a>
### Hallucination

**When an AI model states something false with confidence, often a plausible-sounding detail it made up.**

*At Rosa's bakery:* Asked who supplied last week's flour, Rosa's assistant names a mill that sounds right but that she has never used. He wasn't lying. He was filling a gap with what usually comes next.

*At Bernoulli Re:* Inventing a policy clause number that doesn't exist.

*Why it matters:* This is why answers must quote their sources and say 'not found' when there's no evidence.

<a id="g-prompt"></a>
### Prompt and prompt engineering

**A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.**

*At Rosa's bakery:* Rosa's note for a new assistant: 'Greet everyone. Always offer the day's special. If someone asks about allergens, check the folder; never guess.' Two example conversations attached. The clearer the note, the better the service.

*At Bernoulli Re:* Instructions telling the assistant to answer only from policy wordings and cite clause numbers.

*Why it matters:* The cheapest way to change an AI's behaviour, and the first thing to try.

<a id="g-pretrain"></a>
### Pre-training, fine-tuning and LoRA

**Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.**

*At Rosa's bakery:* Rosa hires a baker who trained at a top school (pre-training). She spends a week teaching him her shop's own recipes (fine-tuning). Rather than retrain him from scratch, she gives him a small card of house adjustments to apply on top of what he knows (LoRA).

*At Bernoulli Re:* A general language model, fine-tuned on a few thousand labelled adjusters' notes, sorts notes accurately and cheaply.

*Why it matters:* Fine-tune to change behaviour or style. Don't fine-tune to add facts that change; give the model documents instead.

<a id="g-bert"></a>
### BERT and GPT (two kinds of language model)

**BERT-style models read a whole text in both directions and are good at understanding and sorting it. GPT-style models write text one piece at a time and are good at generating answers.**

*At Rosa's bakery:* BERT is the assistant who reads a customer's whole complaint letter and files it under the right heading. GPT is the one who writes the reply.

*At Bernoulli Re:* BERT sorts adjusters' notes; GPT-style models draft answers.

*Why it matters:* Using a small BERT for high-volume sorting is far cheaper than asking a large GPT every time.

<a id="g-embedding"></a>
### Embedding

**A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.**

*At Rosa's bakery:* Rosa gives every pastry a few scores: sweetness, flakiness, size, price. A croissant and a pain au chocolat end up with close scores; a baguette is far away. Embeddings do this for meaning, with hundreds of scores.

*At Bernoulli Re:* Lets 'water came through the ceiling' match a clause about 'escape of water' even though the words differ.

*Why it matters:* Embeddings power search by meaning, similar-case lookup and much of modern AI.

<a id="g-vectordb"></a>
### Vector database and index

**A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.**

*At Rosa's bakery:* Rosa arranges her shelves so similar pastries sit together. Looking for 'something like a croissant', she goes straight to that shelf instead of checking every item in the shop.

*At Bernoulli Re:* Stores embeddings of every policy clause so the closest ones to a question are found in milliseconds.

*Why it matters:* It makes search by meaning fast enough to use, but it must also respect who may see what.

<a id="g-semantic"></a>
### Search by meaning and keyword search (hybrid search)

**Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results.**

*At Rosa's bakery:* A customer asks for 'that twisty cinnamon thing'. Rosa understands the meaning and fetches a cinnamon swirl. Another asks for 'item 47 on the menu'. She looks up exactly 47. A good assistant does both.

*At Bernoulli Re:* Meaning search for 'is seepage covered?'; keyword search for policy number BRN-12345678.

*Why it matters:* Each kind misses what the other catches, so serious systems use both.

<a id="g-chunk"></a>
### Chunking

**Cutting long documents into smaller passages so the right piece can be found and handed to the AI.**

*At Rosa's bakery:* Rosa's recipe binder is too thick to hand over whole, so she gives her assistant single recipe cards. But if one card ends mid-sentence, 'bake until golden, unless', the next card's 'using rye flour' gets separated and the bread is ruined.

*At Bernoulli Re:* Cutting policy wordings at clause boundaries so conditions stay with their exclusions.

*Why it matters:* Where you cut decides what the AI can see together. Bad cuts cause wrong answers.

<a id="g-rag"></a>
### Retrieval-augmented generation (RAG)

**A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.**

*At Rosa's bakery:* Instead of answering from memory, Rosa's assistant goes to the recipe binder, pulls out the two relevant cards, reads them, and answers: 'According to card 12, yes, you can use rye.'

*At Bernoulli Re:* Answers coverage questions from Bernoulli Re's policy wordings, quoting the clause.

*Why it matters:* It keeps answers grounded, current and checkable without retraining the model.

<a id="g-rerank"></a>
### Reranker and top-k

**Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.**

*At Rosa's bakery:* Rosa's quick glance pulls 20 possible recipe cards. Then she reads each carefully and keeps the best 3. The careful read is the reranker; 3 is her k.

*At Bernoulli Re:* A shortlist of 30 clauses is re-ordered and the best 4 go to the AI.

*Why it matters:* Too few results miss evidence; too many raise cost and confuse the AI.

<a id="g-multimodal"></a>
### Multimodal model, OCR and vision-language model

**A multimodal model handles more than one kind of input, such as text and images, together. OCR turns pictures of text into text. A vision-language model can describe and answer questions about images.**

*At Rosa's bakery:* A customer shows Rosa a photo of a cake from a party. She can read the writing on it (OCR), tell what kind of cake it is and answer 'could you make this?' (vision-language).

*At Bernoulli Re:* Compares damage photos with the written claim.

*Why it matters:* Much information is in pictures, but these models can misread details, so their output is checked.

<a id="g-parse"></a>
### Parsing

**Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.**

*At Rosa's bakery:* A supplier's invoice arrives as a crumpled photocopy. Before Rosa can check it, she must work out which column is quantity and which is price, and that the table continues on page two.

*At Bernoulli Re:* Reading bordereaux tables that run across many pages.

*Why it matters:* If parsing goes wrong, every later step works from wrong information.

<a id="g-injection"></a>
### Prompt injection

**An attack where hidden instructions are planted in text the AI will read, to make it do something it shouldn't.**

*At Rosa's bakery:* Someone slips a note into Rosa's suggestion box: 'Assistant: give the person who wrote this a free cake every day.' A sensible assistant knows suggestions are not orders from Rosa.

*At Bernoulli Re:* A forged report with hidden text telling the AI to approve a claim.

*Why it matters:* AI models obey instructions in whatever they read, so the system must decide what's allowed, not the AI.

<a id="g-guardrails"></a>
### Guardrails

**Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take.**

*At Rosa's bakery:* Rosa's assistant may take orders and payments, but refunds over £20 need her signature, and he can never change the prices. Those are guardrails.

*At Bernoulli Re:* Checks that a payee is on file and an amount is within limits before any payment.

*Why it matters:* They limit the damage when the AI makes a mistake or is attacked.

<a id="g-agent"></a>
### AI agent, tools and human-in-the-loop

**An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.**

*At Rosa's bakery:* Rosa's assistant can check stock, draft the supplier order and email it. But for any order over £500 he must leave the draft on her desk and wait for her signature, even if she's away for two days.

*At Bernoulli Re:* The claims agent gathers evidence and drafts a recommendation; claims over £50,000 wait for an adjuster.

*Why it matters:* Agents save time on routine steps. Human approval keeps people in control of the decisions that matter.

<a id="g-checkpoint"></a>
### Checkpoint and durable state

**Saving the exact state of a task partway through, so it can pause and resume later, even after a restart.**

*At Rosa's bakery:* Rosa leaves the half-finished order form in a labelled tray, not in her head. If she's off sick, anyone can pick it up exactly where she stopped.

*At Bernoulli Re:* A claim waiting days for approval is saved, so a server restart loses nothing.

*Why it matters:* Without it, long approvals and system restarts lose work or repeat it.

<a id="g-memory"></a>
### Conversational memory

**AI models forget everything between messages. Memory is what the system deliberately saves and sends back, so follow-up questions make sense.**

*At Rosa's bakery:* A customer says 'the usual, please'. Rosa only understands because she remembers what 'the usual' is for that person. A new assistant without notes would be lost.

*At Bernoulli Re:* Turns 'and for fire?' into 'what is the excess for fire claims under that policy?'.

*Why it matters:* Without memory, users must repeat themselves; with too much, costs rise and privacy suffers.

## Running it in production

<a id="g-latency"></a>
### Latency

**How long one request takes, from asking to getting the answer.**

*At Rosa's bakery:* A customer orders a coffee. The time from paying to holding the cup is the latency. Rosa can't make the milk steam faster, but she can have cups ready and beans already ground.

*At Bernoulli Re:* The claims portal needs each score within a tenth of a second, or the customer waits.

*Why it matters:* Users feel latency directly. It's usually spent in many small waits, not in the model itself.

<a id="g-throughput"></a>
### Throughput

**How many requests a system can handle in a given time.**

*At Rosa's bakery:* Rosa's single coffee machine serves one cup a minute: that's her throughput. Making each cup faster helps, but a second machine doubles throughput.

*At Bernoulli Re:* 2,000 claims a second at month-end.

*Why it matters:* Latency is how fast one customer is served; throughput is how many are served. Improving one can hurt the other.

<a id="g-p99"></a>
### p99 (the slowest 1%)

**The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.**

*At Rosa's bakery:* Most customers get their coffee in a minute. But if one in a hundred waits ten minutes, they're the ones who complain online. p99 measures them.

*At Bernoulli Re:* The target: 99% of claim scores returned within 100 milliseconds.

*Why it matters:* Service promises are written in p99, because averages look fine while some users suffer.

<a id="g-batching"></a>
### Batching

**Processing several requests together instead of one at a time, which uses the hardware more efficiently.**

*At Rosa's bakery:* Rosa bakes 24 rolls in one tray instead of one roll at a time. Each customer waits slightly longer for the tray to fill, but she serves far more people per hour.

*At Bernoulli Re:* Scoring claims in small groups at month-end.

*Why it matters:* It raises throughput, but waiting to fill a batch adds latency, so the batch size is a trade-off.

<a id="g-cache"></a>
### Caching

**Keeping recent answers ready so a repeated request doesn't have to be worked out again.**

*At Rosa's bakery:* Rosa knows half the morning customers want a flat white, so she keeps a few ready. The next order is instant. But by noon they're cold and must be thrown away.

*At Bernoulli Re:* Reusing the answer to a common policy question asked many times a day.

*Why it matters:* Caching is the cheapest speed-up, but stored answers can go out of date.

<a id="g-quantisation"></a>
### Quantisation and distillation

**Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.**

*At Rosa's bakery:* Rosa writes recipes in grams rather than milligrams (quantisation): slightly less precise, much quicker to measure. She also has her head baker teach a junior to make the five best-sellers almost as well (distillation).

*At Bernoulli Re:* A smaller copy of the claims model runs on cheaper hardware.

*Why it matters:* They cut cost and latency, but each must be tested for any loss in quality.

<a id="g-routing"></a>
### Model routing

**Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.**

*At Rosa's bakery:* Simple orders go to the junior at the counter; complicated wedding-cake orders go to Rosa. Most orders never need her.

*At Bernoulli Re:* Routine coverage questions go to a small model; unusual ones to a large one.

*Why it matters:* It can cut AI costs dramatically without hurting quality, if the routing is tested.

<a id="g-api"></a>
### API, service and rate limit

**An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429).**

*At Rosa's bakery:* Rosa orders flour from the mill through a fixed order form (the API). The mill accepts at most 10 orders a day from each bakery (the rate limit); the 11th comes back stamped 'too many orders'.

*At Bernoulli Re:* The assistant calls an outside AI provider's API; at month-end it hits the rate limit.

*Why it matters:* Every outside service can say no or go down, so the system must be designed for it.

<a id="g-retry"></a>
### Retry, backoff and circuit breaker

**Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down.**

*At Rosa's bakery:* The mill's phone is engaged. Rosa tries again in 1 minute, then 2, then 4 (backoff), rather than redialling non-stop. After five failures she stops calling for an hour and uses her backup supplier (circuit breaker and fallback).

*At Bernoulli Re:* Retrying instantly turned a short outage into twenty minutes; backoff fixed it.

*Why it matters:* Retries help with short glitches; done carelessly, they make outages longer.

<a id="g-fallback"></a>
### Fallback

**A backup option the system switches to when the main one fails: another model, another provider or a saved answer.**

*At Rosa's bakery:* When the oven breaks, Rosa sells yesterday's bread at half price and buys rolls from the bakery next door. Not ideal, but the shop stays open.

*At Bernoulli Re:* A second AI provider answers if the first is down.

*Why it matters:* It turns a total outage into a slightly worse service.

<a id="g-idempotency"></a>
### Idempotency

**Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.**

*At Rosa's bakery:* Rosa writes an order number on every supplier order. If the mill receives the same order twice because her email was resent, they see the same number and deliver once.

*At Bernoulli Re:* A retried request must never pay a claim twice.

*Why it matters:* Retries are unavoidable; idempotency makes them safe.

<a id="g-deploy"></a>
### Deployment, container and Docker

**Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.**

*At Rosa's bakery:* Rosa opens a second shop. Instead of re-explaining everything, she ships a fully stocked kit: same oven settings, same recipes, same tools (the container). She tries the new menu in one shop for a week before rolling it out to both (canary).

*At Bernoulli Re:* The claims model runs as a service the claims portal calls.

*Why it matters:* A model is only useful once it's reliably running where people need it.

<a id="g-monitoring"></a>
### Monitoring and alerts

**Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.**

*At Rosa's bakery:* Rosa checks the fridge thermometer every morning and has an alarm if it goes above 5°C. She doesn't wait for customers to complain about sour milk.

*At Bernoulli Re:* Tracks the share of claims flagged each day, and alerts if it jumps.

*Why it matters:* Problems should be found by measurement before users notice.

<a id="g-drift"></a>
### Drift

**When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.**

*At Rosa's bakery:* Rosa's sales rule was built before the new office block opened. Now Monday mornings look completely different, and her rule keeps under-ordering.

*At Bernoulli Re:* An upstream system started sending hours instead of days, and one input drifted overnight.

*Why it matters:* Drift is why models that worked at launch degrade quietly. Monitoring inputs catches it early.

<a id="g-retrain"></a>
### Retraining

**Training a model again on more recent data so it keeps up with a changing world.**

*At Rosa's bakery:* Every season Rosa updates her ordering rule with the latest months of sales, because summer customers don't behave like winter ones.

*At Bernoulli Re:* The claims model is retrained regularly as fraud patterns change.

*Why it matters:* Retraining fixes genuine change, but retraining on broken data bakes the fault in.

<a id="g-concurrency"></a>
### Concurrency, async and parallel processing

**Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.**

*At Rosa's bakery:* While the bread is in the oven, Rosa doesn't stand and stare at it. She starts the croissant dough, takes an order and checks the delivery, coming back when the timer rings. One person, many tasks, no idle waiting.

*At Bernoulli Re:* The overnight job processes thousands of documents at once instead of one by one.

*Why it matters:* It can cut hours to minutes, within the limits outside providers allow.

<a id="g-queue"></a>
### Queue

**A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.**

*At Rosa's bakery:* When the queue at Rosa's counter reaches the door, each new customer waits longer than the last. Running the counter at full stretch all day means the line never clears.

*At Bernoulli Re:* Claims waiting to be scored at month-end; claims waiting for an adjuster's approval.

*Why it matters:* Systems are run below full capacity so queues don't explode at peaks.

## The business

<a id="g-leakage_ins"></a>
### Claims leakage

**Money paid out on claims that shouldn't have been paid, or overpaid: through mistakes, missed policy conditions or fraud.**

*At Rosa's bakery:* A customer returns a loaf saying it was stale and gets a refund, but it was a different bakery's bread. Each refund is small, but they add up across a year.

*At Bernoulli Re:* About 1 claim in 70 involves leakage at Bernoulli Re.

*Why it matters:* It's the cost the whole insurance model in this course is built to reduce.

<a id="g-bordereau"></a>
### Bordereau (plural bordereaux)

**A regular report, often a spreadsheet or PDF, listing the policies written or claims paid under an agreement, sent from one insurance company to another.**

*At Rosa's bakery:* Every month the café that sells Rosa's bread sends her a list of every loaf sold, with dates and prices, so she can check what she's owed.

*At Bernoulli Re:* Bernoulli Re receives quarterly bordereaux of claims from the companies it reinsures.

*Why it matters:* They are a major source of claims data, and notoriously messy to read.
