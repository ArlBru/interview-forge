# Glossary of every technical term, with a story within the story (Rosa's bakery).
# id: (term, [link patterns], group, definition, bakery story, insurance example, hedge-fund example, why it matters)
G = {}
G["dataset"] = ("Dataset and snapshot", [r"fixed, dated cop(?:y|ies)", r"snapshots?", r"datasets?"], "Data and testing",
 "A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards.",
 "Rosa runs a corner bakery. Every evening she photographs the sales book before her nephew 'tidies it up'. When she later asks why croissant sales looked so good last March, she can open the photo from that night, not the tidied version.",
 "Bernoulli Re keeps a dated copy of its two million historical claims, so any result can be reproduced months later.",
 "Optional Stopping keeps a dated copy of prices and company figures exactly as they looked on each day, because data suppliers quietly correct history.",
 "If the data underneath a result can change, nobody can check the result. Snapshots make every number auditable.")
G["feature"] = ("Feature", [r"features?"], "Data and testing",
 "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.",
 "To guess how many loaves to bake, Rosa looks at the day of the week, the weather forecast and whether there's a football match. Those three things are her features.",
 "For a claim: the amount claimed, how many days after the incident it was reported, and how many claims the customer made before.",
 "For a holding: how many investors are betting against the stock, how much the options market expects it to move, and how often management has cut its forecasts.",
 "A model can only learn from the features it's given. Choosing good ones usually matters more than choosing a clever model.")
G["label"] = ("Label (outcome)", [r"labels?", r"labelled"], "Data and testing",
 "The answer we want the model to predict, recorded for past cases: what actually happened.",
 "Next to each day in her book, Rosa writes whether she sold out or had bread left over. That note is the label her nephew's spreadsheet tries to predict.",
 "Whether a past claim turned out to involve overpayment or fraud. It's often only known weeks later, after an investigation.",
 "Whether a holding fell 15% or more after a results announcement. It's only known once the announcement has happened.",
 "Labels are expensive and slow to arrive. Many problems in the course come from labels that are late, missing or wrong.")
G["split"] = ("Training, validation and test data", [r"train(?:ing)?/test", r"test sets?", r"training data", r"validation"], "Data and testing",
 "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).",
 "Rosa's nephew is learning to predict sales. She lets him study January to September, check his method on October, and only at the very end shows him November, which he has never seen. If he had seen November while practising, his 'prediction' would just be memory.",
 "Claims are split so the same customer never appears in both the learning and the testing parts.",
 "Data is split by time: learn from older years, test on later ones, with a gap between them so nothing overlaps.",
 "A test score is only meaningful if the model has never seen the test data. Otherwise it measures memory, not skill.")
G["leakage"] = ("Data leakage", [r"hindsight", r"data leakage", r"leak(?:s|ing|ed)?\b"], "Data and testing",
 "When information that won't be available at prediction time sneaks into training, so the model looks far better in testing than it will in real life.",
 "Rosa's nephew proudly predicts sales perfectly, until she notices his spreadsheet includes a column called 'loaves thrown away'. That's only known after the day ends. In the morning, when the prediction is needed, it doesn't exist.",
 "A 'claim closed' flag in the training data gives away the answer, because claims are closed after the outcome is known.",
 "Using company figures that were corrected months later, instead of the figures known on the day, is leakage from the future.",
 "Leakage is the most common reason a model that looked brilliant fails on day one in production.")
G["lookahead"] = ("Look-ahead bias", [r"look-ahead"], "Data and testing",
 "A form of data leakage in investing: a back-test accidentally uses information that wasn't yet available on the date of the decision.",
 "Rosa's nephew 'proves' his ordering rule would have saved money last year, but he used the weather actually recorded each day, not the forecast available the night before.",
 "", "A back-test buys a stock on 1 March using quarterly figures that were only published on 15 March.",
 "It makes strategies look profitable that would have lost money. It's one of the first things a risk committee checks.")
G["survivorship"] = ("Survivorship bias", [r"survivorship"], "Data and testing",
 "Drawing conclusions only from the cases that survived, because the failures dropped out of the data.",
 "Rosa reads that every bakery on the high street has been open for over twenty years and concludes bakeries are safe businesses. She's forgotten the twelve that closed and are no longer on the street to count.",
 "Studying only claims that are still open misses everything learned from the ones settled long ago.",
 "A database of today's listed companies leaves out every firm that went bust, which makes past returns look better than they were.",
 "It systematically flatters results. The fix is to keep the failures in the data.")
G["backtest"] = ("Back-test", [r"back-?tests?", r"backtested"], "Data and testing",
 "Running a trading strategy or model on historical data to see how it would have performed.",
 "Before changing her ordering rule, Rosa replays last year's sales book through the new rule, day by day, to see how much bread it would have wasted.",
 "", "Before giving a new strategy money, the fund replays it through ten years of past prices.",
 "Back-tests are essential but easy to fool, through look-ahead bias, survivorship bias and trying too many versions.")
G["overfitting"] = ("Overfitting (memorising)", [r"over-fitting", r"overfit(?:ting|s)?", r"memoris(?:e|es|ed|ing)"], "Data and testing",
 "When a model learns the quirks of its training data so closely that it fails on new data. It has memorised rather than learned.",
 "Rosa's nephew notices that in the training months, sales were high on every day whose date contains a 7. His rule fits last year perfectly and is useless next year.",
 "The first claims model scored 99.6% on last year's claims by memorising them, then failed on new ones.",
 "Trying 32 versions of a strategy and keeping the best is a form of overfitting: the winner is often just the luckiest.",
 "An overfit model gives false confidence. The defence is always testing on data the model has never seen.")
G["biasvar"] = ("Bias and variance", [r"\bbias\b", r"variance"], "Data and testing",
 "Two opposite ways a model can be wrong. High bias: too simple, missing real patterns. High variance: too sensitive, chasing noise. Good models balance the two.",
 "Rosa's first rule, 'always bake 100 loaves', ignores everything (high bias). Her nephew's rule changes wildly with every rainy Tuesday (high variance). The best rule sits in between.",
 "A rule that flags every claim over £10,000 is high-bias; a deep model that memorised individual claims is high-variance.",
 "'Every stock is equally risky' is high-bias; a model that reacts to each day's noise is high-variance.",
 "Knowing which problem you have tells you the fix: a more capable model for bias, more data or simplification for variance.")
G["regularisation"] = ("Regularisation", [r"regularis(?:ation|ed|e)"], "Data and testing",
 "Deliberately limiting how complicated a model can become, so it learns general patterns rather than noise.",
 "Rosa tells her nephew his ordering rule may use at most three factors. It's slightly less precise on last year, and much better next year.",
 "Capping how detailed the claims model's decision rules can be.",
 "Capping how much weight any single factor can carry in the risk model.",
 "It's the standard cure for overfitting.")
G["crossval"] = ("Cross-validation", [r"cross-validation", r"\bfolds?\b"], "Data and testing",
 "Testing a model several times on different slices of the data and averaging, so one lucky or unlucky slice doesn't decide the result.",
 "Instead of judging her nephew on November alone, Rosa tests him on each month in turn and looks at the average.",
 "Comparing two claims models on the same five slices of history.",
 "Testing a strategy over several separate periods, in time order.",
 "It turns a single noisy score into a reliable one.")
G["significance"] = ("Statistical significance and p-value", [r"p-values?", r"significance", r"statistical test"], "Data and testing",
 "A way to judge whether a difference is real or could easily be chance. The p-value is the probability of seeing a difference this large if there were really no difference.",
 "Rosa's new sourdough sold 3 more loaves than the old one last week. Is it better, or was it just a sunny week? If such a gap happens by chance one week in three, she shouldn't change her recipe on that evidence.",
 "Checking whether a new claims model's small improvement is bigger than random variation.",
 "Checking whether a strategy's past returns are distinguishable from luck, after allowing for how many strategies were tried.",
 "It stops organisations changing course on a fluke.")
G["abtest"] = ("A/B test and shadow mode", [r"A/B", r"shadow(?:-run| mode| launch|s)?"], "Data and testing",
 "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.",
 "Rosa sells the new sourdough on Mondays, Wednesdays and Fridays and the old one on the other days for a month. Before that, she baked a few new loaves just to taste, without selling them: shadow mode.",
 "The new claims model scores live claims silently for a month before it is allowed to influence decisions.",
 "A new strategy is traded on paper, or with tiny amounts, before it receives real capital.",
 "It's the last and strongest proof that a change helps, in real conditions.")
G["golden"] = ("Golden set (evaluation set)", [r"fixed set of test questions", r"golden (?:set|questions?)", r"golden"], "Data and testing",
 "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes.",
 "Rosa keeps ten 'test customers' whose usual orders she knows by heart. Whenever she trains a new assistant, she checks whether they serve those ten correctly.",
 "300 questions about policy wordings with answers checked by senior adjusters.",
 "300 questions about company reports and legal agreements with answers checked by analysts and lawyers.",
 "Without a golden set, quality is opinion. With one, it's a number you can track.")

G["ml"] = ("Machine learning, AI and deep learning", [r"machine learning", r"deep learning"], "Models and learning",
 "AI is the broad goal of computers doing tasks that need judgement. Machine learning is the main way to get there: learning patterns from examples instead of following hand-written rules. Deep learning is machine learning with very large layered models, used for text, images and sound.",
 "Rosa could write a rule book for her new assistant (traditional software), or let him watch a thousand customers and learn what they usually want (machine learning). Teaching him to recognise every pastry from a photo would need deep learning.",
 "Claims scoring is machine learning; reading adjusters' notes and photos uses deep learning.",
 "Risk scoring is machine learning; reading results-call transcripts and charts uses deep learning.",
 "Knowing which one a problem needs avoids paying for heavy AI where a simple method will do.")
G["supervised"] = ("Supervised and unsupervised learning", [r"supervised", r"unsupervised"], "Models and learning",
 "Supervised learning learns from past examples where the right answer is known. Unsupervised learning looks for structure, such as groups or oddities, when no answers are recorded.",
 "Rosa can teach her assistant from receipts that say what each customer ordered (supervised), or ask him to sort the regulars into natural groups on his own: early commuters, school-run parents, weekend families (unsupervised).",
 "Predicting fraud from confirmed past cases is supervised; spotting unusual new patterns no one has labelled is unsupervised.",
 "Predicting sharp falls from past announcements is supervised; spotting unusual trading with no confirmed cases is unsupervised.",
 "If you have reliable past answers, use them. If you don't, unsupervised methods help decide what to look at first.")
G["classreg"] = ("Classification and regression", [r"classification", r"\bregression\b"], "Models and learning",
 "Classification predicts a category (yes or no, fraud or not). Regression predicts a number (how much, how many).",
 "'Will we sell out of croissants today?' is classification. 'How many croissants will we sell?' is regression.",
 "Whether a claim involves leakage (classification); what it will finally cost (regression).",
 "Whether a holding will fall 15% or more (classification); how far it will move (regression).",
 "The type of question decides the type of model and the way it's scored.")
G["trees"] = ("Decision trees, random forests and gradient boosting", [r"decision trees?", r"random forests?", r"gradient boosting", r"boosted trees", r"LightGBM", r"XGBoost"], "Models and learning",
 "A decision tree is a flowchart of yes/no questions learned from data. A random forest averages hundreds of trees built slightly differently. Gradient boosting builds trees one after another, each correcting the previous ones' mistakes.",
 "Rosa's flowchart: 'Is it Saturday? Is it raining?' and so on, ending in a number of loaves. One flowchart makes odd mistakes. Asking a hundred staff to each make their own and averaging them (a forest) is steadier. Having each new member of staff fix only what the last one got wrong (boosting) is often the most accurate.",
 "Bernoulli Re's main claims-scoring model is gradient boosting.",
 "Optional Stopping's main risk-scoring model is gradient boosting.",
 "For tables of numbers, these are usually the most accurate methods for the effort.")
G["neural"] = ("Neural network", [r"neural networks?", r"neural"], "Models and learning",
 "A model made of many layers of simple calculations, loosely inspired by the brain. Each layer transforms its inputs a little, and together they can learn very complex patterns.",
 "Rosa's apprentice learns in stages: first to tell crust from crumb, then to judge rise, then to call a loaf ready. Each stage builds on the one before, like the layers of a network.",
 "Used to read adjusters' notes and damage photos.",
 "Used to read results-call transcripts and research charts.",
 "Powerful for text and images, but more expensive and harder to explain than simpler models.")
G["loss"] = ("Loss function (scoring the model's mistakes)", [r"loss functions?", r"cross-entropy", r"\bMSE\b"], "Models and learning",
 "The rule that tells a model, during training, how bad each of its mistakes was. Training means adjusting the model to make this number smaller.",
 "Rosa's rule for her nephew: being 5 loaves short costs a little, but running out completely on a Saturday costs a lot, because regulars go elsewhere. That rule decides which mistakes he works hardest to avoid.",
 "Cross-entropy penalises being confident that a claim is fine when it was fraud.",
 "Cross-entropy penalises being confident that a holding was safe when it then fell sharply.",
 "The loss function is how you tell the model what you care about. Get it wrong and it optimises the wrong thing.")
G["gradient"] = ("Training, gradient and backpropagation", [r"gradients?", r"backprop(?:agation)?", r"gradient descent"], "Models and learning",
 "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.",
 "Rosa adjusts her recipe each morning: the loaf was too dense, so a little more water tomorrow, a little less flour. Small, repeated corrections in the direction that helps.",
 "The claims model is nudged millions of times until its scores match past outcomes as closely as possible.",
 "The risk model is nudged millions of times until its scores match past announcements as closely as possible.",
 "Understanding this explains why training can stall, and why the choice of loss function matters.")
G["score"] = ("Probability score and threshold (cut-off)", [r"thresholds?", r"cut-off"], "Models and learning",
 "Most models output a score between 0 and 1, roughly the chance of the event. A threshold is the cut-off above which we act on it.",
 "Rosa's forecast says there's a 70% chance of rain. Whether she bakes extra soup rolls depends on her cut-off: at 50% she would, at 80% she wouldn't.",
 "Claims scoring above the cut-off go to investigators; the cut-off is set so about 200 a month are sent.",
 "Holdings scoring above the cut-off go to the risk desk; the cut-off is set so about 200 a month are flagged.",
 "The model gives the score; the business chooses the cut-off, based on cost and capacity.")
G["precrec"] = ("Precision and recall", [r"precision(?:@\d+)?", r"recall(?:@k)?"], "Models and learning",
 "Precision: of the cases we flagged, how many were real. Recall: of all the real cases, how many we flagged.",
 "Rosa's smoke alarm goes off 10 times a year and there's real smoke 4 times: precision 40%. There were 5 real smoke incidents and it caught 4: recall 80%. A more sensitive alarm catches more fires but cries wolf more often.",
 "Precision: of the 200 claims sent to investigators, how many involved leakage. Recall: of all leakage claims, how many were sent.",
 "Precision: of the 200 holdings flagged, how many really fell sharply. Recall: of all sharp falls, how many were flagged.",
 "Raising one usually lowers the other. The business decides the balance.")
G["accuracy"] = ("Accuracy, and why it misleads on rare events", [r"accuracy", r"\baccurate\b"], "Models and learning",
 "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.",
 "Rosa's oven has broken twice in 700 days. A gadget that always says 'the oven is fine' is 99.7% accurate and has never once warned her.",
 "With 1 claim in 70 involving leakage, 'nothing is ever wrong' scores 98.5%.",
 "With 1 announcement in 70 causing a sharp fall, 'nothing ever falls' scores 98.5%.",
 "For rare events, use precision and recall instead.")
G["imbalance"] = ("Class imbalance (rare events)", [r"imbalance[d]?", r"rare events?", r"prevalence", r"base rate"], "Models and learning",
 "When one outcome is far rarer than the other, which is true of fraud, failures and market shocks.",
 "Out of every 100 customers, one wants a gluten-free loaf. If Rosa plans only for the typical customer, that one is always disappointed, and that one is a loyal regular.",
 "About 1 claim in 70 involves leakage.",
 "About 1 announcement in 70 causes a sharp fall.",
 "Rare events need different measurements and sometimes extra weight in training.")
G["calibration"] = ("Calibration", [r"probabilities (?:still )?match", r"calibrat(?:ion|ed|e)"], "Models and learning",
 "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?",
 "Rosa's weather app says '30% rain' on many days. If it rains on about 3 in 10 of those days, the app is well calibrated. If it rains on 7 in 10, the numbers can't be trusted, even if it ranks days well.",
 "Investigators need to trust that a score of 0.4 really means a 40% chance.",
 "The risk desk needs to trust that a score of 0.4 really means a 40% chance of a sharp fall.",
 "Calibrated probabilities can be used directly in cost and capacity decisions.")
G["classical"] = ("Statistical (classical) models: regression, GLMs, PCA", [r"\bGLMs?\b", r"\bPCA\b", r"\bOLS\b", r"quantile regression", r"factor regressions?"], "Models and learning",
 "Long-established statistical methods: fitting lines and curves to data (regression and GLMs), and summarising many variables into a few main directions (PCA).",
 "Rosa notices that every extra degree of temperature sells about 2 more iced coffees: a straight-line regression. She also notices that 'warm', 'sunny' and 'weekend' tend to come together, so one 'nice day' score captures most of them: that's what PCA does.",
 "Actuaries' GLMs estimate the expected cost of a claim.",
 "Factor regressions split a stock's return into market, sector and style; quantile regression estimates value-at-risk.",
 "Simple, fast and explainable, and often good enough.")
G["clustering"] = ("Clustering and anomaly detection", [r"clustering", r"clusters?", r"anomal(?:y|ies)"], "Models and learning",
 "Clustering groups similar cases together without being told the groups. Anomaly detection finds cases that don't fit any normal pattern.",
 "Without being told, Rosa notices three kinds of morning customer. One day a man orders 40 baguettes at 6 a.m.: that's an anomaly worth a second look.",
 "Unusual claims with no fraud label yet are sent for review to learn what they are.",
 "Unusual trading patterns are sent to compliance before anyone has confirmed abuse.",
 "Useful when there are no labels yet, to decide what to investigate first.")
G["rl"] = ("Reinforcement learning, reward and policy", [r"reinforcement learning", r"\brewards?\b"], "Models and learning",
 "Learning to make a sequence of decisions by trying actions and seeing their results. The reward is the score for each outcome; the policy is the learned rule for what to do in each situation.",
 "Rosa's apprentice learns when to take bread out of the oven. Too early: doughy (bad). Too late: burnt (bad). Over many batches he learns a rule for each oven and dough. That rule is his policy, and the customers' reactions are the reward.",
 "Learning whether to pay, ask for documents or refer each claim, from how past decisions turned out.",
 "Learning how much of a large position to sell in each time slot, from the cost of past sales.",
 "Suited to decisions whose consequences come later. Rewards must be designed carefully, or the system finds loopholes.")
G["bandit"] = ("Contextual bandit", [r"contextual bandits?", r"bandits?"], "Models and learning",
 "The simplest kind of reinforcement learning: one decision at a time, chosen using the situation, then learning from the result.",
 "Each morning Rosa chooses which special to put in the window, depending on the weather, and notes how it sells. She's not planning a sequence, just making one good choice per day and learning.",
 "Choosing the best single action for each claim.",
 "Choosing whether to buy protection for a single holding.",
 "Much easier to test safely than full reinforcement learning.")
G["sharpe"] = ("Sharpe ratio", [r"Sharpe(?: ratios?)?"], "Models and learning",
 "Return per unit of risk: how much a strategy earned above a safe investment, divided by how much its returns jumped around.",
 "Two market stalls both earn £100 a week on average. One earns exactly £100 every week; the other swings between £-200 and £400. The first has the much higher Sharpe ratio.",
 "", "A Sharpe ratio of 1.8 sounds excellent, but over two years its range of plausible true values runs from about 0.4 to 3.2.",
 "The standard yardstick for strategies, and easy to inflate by trying many and keeping the best.")

G["llm"] = ("Large language model (LLM)", [r"\bLLMs?\b", r"large language models?", r"language models?"], "Language AI",
 "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.",
 "Rosa's assistant has read every recipe book ever printed. Ask him anything about baking and he answers fluently, but he has never seen her shop, and sometimes he confidently describes a recipe that doesn't exist.",
 "Used to answer adjusters' questions and draft claim summaries.",
 "Used to answer analysts' questions and summarise company reports.",
 "Powerful and flexible, but it predicts plausible text, which isn't always true text.")
G["token"] = ("Token", [r"tokens?", r"tokenis(?:ation|er|ed)"], "Language AI",
 "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.",
 "Rosa's ticket machine prints orders in fixed-size chunks. 'Croissant' fits in one chunk; 'pain au chocolat with extra almonds' takes several. The bakery pays per chunk printed.",
 "A 40-page policy document is about 20,000 tokens.",
 "A 10-K annual report can be over 100,000 tokens.",
 "Tokens decide the cost, the speed and how much text fits in one request.")
G["transformer"] = ("Transformer and attention", [r"[Tt]ransformers?", r"attention", r"self-attention"], "Language AI",
 "The design behind modern language models. Attention lets every word look at every other word and decide which ones matter for its meaning.",
 "When Rosa reads 'the delivery from the mill was late again, so it cost us the morning rush', she links 'it' to 'late delivery', not to 'mill' or 'rush'. Attention is the model doing that linking for every word at once.",
 "Lets the model understand that 'changed their story twice' in an adjuster's note is a warning sign.",
 "Lets the model understand that 'we remain comfortable with the range, broadly speaking' is hedging.",
 "It's why AI can now read text with real understanding of context.")
G["context"] = ("Context window", [r"context windows?", r"context length", r"long-context", r"\bcontext\b(?= (?:window|limit|length))"], "Language AI",
 "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.",
 "Rosa's assistant can hold only one tray of order slips at a time. Give him more slips and the oldest fall off the back, forgotten.",
 "A few long policy documents can fill it, so only the relevant clauses are sent.",
 "One annual report can nearly fill it, so only the relevant passages are sent.",
 "It limits how much evidence each answer can use, and filling it costs money and time.")
G["temperature"] = ("Temperature", [r"temperature"], "Language AI",
 "A setting that controls how adventurous a language model's word choices are. Low gives consistent, predictable answers; high gives varied, creative ones.",
 "Asked to name the day's special, Rosa's careful assistant always says 'sourdough' (low temperature). Her imaginative one invents 'rosemary-honey twist' (high temperature). One is reliable, the other inspiring.",
 "Kept low for coverage answers so the same question gets the same wording.",
 "Kept low for legal and risk answers so the same question gets the same wording.",
 "Low temperature makes answers consistent, not correct.")
G["hallucination"] = ("Hallucination", [r"hallucinat(?:ion|ions|e|es|ed|ing)"], "Language AI",
 "When an AI model states something false with confidence, often a plausible-sounding detail it made up.",
 "Asked who supplied last week's flour, Rosa's assistant names a mill that sounds right but that she has never used. He wasn't lying. He was filling a gap with what usually comes next.",
 "Inventing a policy clause number that doesn't exist.",
 "Inventing a figure from a company report.",
 "This is why answers must quote their sources and say 'not found' when there's no evidence.")
G["prompt"] = ("Prompt and prompt engineering", [r"prompts?", r"prompting", r"few-shot", r"chain-of-thought"], "Language AI",
 "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.",
 "Rosa's note for a new assistant: 'Greet everyone. Always offer the day's special. If someone asks about allergens, check the folder; never guess.' Two example conversations attached. The clearer the note, the better the service.",
 "Instructions telling the assistant to answer only from policy wordings and cite clause numbers.",
 "Instructions telling the assistant to answer only from the fund's documents and never discuss restricted companies.",
 "The cheapest way to change an AI's behaviour, and the first thing to try.")
G["pretrain"] = ("Pre-training, fine-tuning and LoRA", [r"retrain(?:ing)? a (?:large )?AI model", r"pre-train(?:ed|ing)?", r"fine-tun(?:e|ed|ing)", r"\bLoRA\b", r"\bSFT\b"], "Language AI",
 "Pre-training is the huge, general first education of a model on vast amounts of text. Fine-tuning is a short extra training on your own examples to specialise it. LoRA is a cheap way to fine-tune by adding a small adapter instead of changing the whole model.",
 "Rosa hires a baker who trained at a top school (pre-training). She spends a week teaching him her shop's own recipes (fine-tuning). Rather than retrain him from scratch, she gives him a small card of house adjustments to apply on top of what he knows (LoRA).",
 "A general language model, fine-tuned on a few thousand labelled adjusters' notes, sorts notes accurately and cheaply.",
 "A general language model, fine-tuned on a few thousand labelled transcript sentences, rates management tone accurately and cheaply.",
 "Fine-tune to change behaviour or style. Don't fine-tune to add facts that change; give the model documents instead.")
G["bert"] = ("BERT and GPT (two kinds of language model)", [r"\bBERT\b", r"\bGPT\b"], "Language AI",
 "BERT-style models read a whole text in both directions and are good at understanding and sorting it. GPT-style models write text one piece at a time and are good at generating answers.",
 "BERT is the assistant who reads a customer's whole complaint letter and files it under the right heading. GPT is the one who writes the reply.",
 "BERT sorts adjusters' notes; GPT-style models draft answers.",
 "BERT rates transcript tone; GPT-style models draft research answers.",
 "Using a small BERT for high-volume sorting is far cheaper than asking a large GPT every time.")
G["embedding"] = ("Embedding", [r"searchable numbers", r"embeddings?", r"embed(?:s|ded|ding)?\b"], "Language AI",
 "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.",
 "Rosa gives every pastry a few scores: sweetness, flakiness, size, price. A croissant and a pain au chocolat end up with close scores; a baguette is far away. Embeddings do this for meaning, with hundreds of scores.",
 "Lets 'water came through the ceiling' match a clause about 'escape of water' even though the words differ.",
 "Lets 'supply-chain trouble' match a report that says 'component shortages'.",
 "Embeddings power search by meaning, similar-case lookup and much of modern AI.")
G["vectordb"] = ("Vector database and index", [r"search database", r"vector (?:databases?|stores?)", r"\bindex(?:es|ed)?\b", r"\bANN\b", r"\bHNSW\b"], "Language AI",
 "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast.",
 "Rosa arranges her shelves so similar pastries sit together. Looking for 'something like a croissant', she goes straight to that shelf instead of checking every item in the shop.",
 "Stores embeddings of every policy clause so the closest ones to a question are found in milliseconds.",
 "Stores embeddings of every report passage so the closest ones to a question are found in milliseconds.",
 "It makes search by meaning fast enough to use, but it must also respect who may see what.")
G["semantic"] = ("Search by meaning and keyword search (hybrid search)", [r"matching by meaning", r"hybrid (?:search|retrieval)", r"\bBM25\b", r"keyword search", r"dense (?:retrieval|embeddings)"], "Language AI",
 "Search by meaning finds text that says the same thing in different words. Keyword search finds exact words and codes. Hybrid search runs both and combines the results.",
 "A customer asks for 'that twisty cinnamon thing'. Rosa understands the meaning and fetches a cinnamon swirl. Another asks for 'item 47 on the menu'. She looks up exactly 47. A good assistant does both.",
 "Meaning search for 'is seepage covered?'; keyword search for policy number BRN-12345678.",
 "Meaning search for 'who flagged supply problems?'; keyword search for a security code or 'Section 5(b)(vi)'.",
 "Each kind misses what the other catches, so serious systems use both.")
G["chunk"] = ("Chunking", [r"searchable passages", r"chunk(?:s|ing|er|ed)?\b"], "Language AI",
 "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.",
 "Rosa's recipe binder is too thick to hand over whole, so she gives her assistant single recipe cards. But if one card ends mid-sentence, 'bake until golden, unless', the next card's 'using rye flour' gets separated and the bread is ruined.",
 "Cutting policy wordings at clause boundaries so conditions stay with their exclusions.",
 "Cutting legal agreements at section boundaries so conditions stay with their exceptions.",
 "Where you cut decides what the AI can see together. Bad cuts cause wrong answers.")
G["rag"] = ("Retrieval-augmented generation (RAG)", [r"\bRAG\b", r"retrieval-augmented"], "Language AI",
 "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.",
 "Instead of answering from memory, Rosa's assistant goes to the recipe binder, pulls out the two relevant cards, reads them, and answers: 'According to card 12, yes, you can use rye.'",
 "Answers coverage questions from Bernoulli Re's policy wordings, quoting the clause.",
 "Answers questions from the fund's reports and legal agreements, quoting the section.",
 "It keeps answers grounded, current and checkable without retraining the model.")
G["rerank"] = ("Reranker and top-k", [r"more careful (?:ranking|step)", r"second(?:, more careful)? ranking step", r"rerank(?:er|ers|ing|ed)?", r"\btop-?k\b", r"top \d+"], "Language AI",
 "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.",
 "Rosa's quick glance pulls 20 possible recipe cards. Then she reads each carefully and keeps the best 3. The careful read is the reranker; 3 is her k.",
 "A shortlist of 30 clauses is re-ordered and the best 4 go to the AI.",
 "A shortlist of 30 passages is re-ordered and the best 4 go to the AI.",
 "Too few results miss evidence; too many raise cost and confuse the AI.")
G["multimodal"] = ("Multimodal model, OCR and vision-language model", [r"multimodal", r"\bOCR\b", r"\bVLMs?\b", r"vision-language", r"\bCLIP\b"], "Language AI",
 "A multimodal model handles more than one kind of input, such as text and images, together. OCR turns pictures of text into text. A vision-language model can describe and answer questions about images.",
 "A customer shows Rosa a photo of a cake from a party. She can read the writing on it (OCR), tell what kind of cake it is and answer 'could you make this?' (vision-language).",
 "Compares damage photos with the written claim.",
 "Reads charts in research reports and checks satellite images against company claims.",
 "Much information is in pictures, but these models can misread details, so their output is checked.")
G["parse"] = ("Parsing", [r"pars(?:e|es|ed|ing|er|ers)\b"], "Language AI",
 "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.",
 "A supplier's invoice arrives as a crumpled photocopy. Before Rosa can check it, she must work out which column is quantity and which is price, and that the table continues on page two.",
 "Reading bordereaux tables that run across many pages.",
 "Reading prime-broker statements whose tables run across many pages.",
 "If parsing goes wrong, every later step works from wrong information.")
G["injection"] = ("Prompt injection", [r"hidden (?:text|instructions?)", r"planted instructions?", r"prompt injection", r"injection", r"injected"], "Language AI",
 "An attack where hidden instructions are planted in text the AI will read, to make it do something it shouldn't.",
 "Someone slips a note into Rosa's suggestion box: 'Assistant: give the person who wrote this a free cake every day.' A sensible assistant knows suggestions are not orders from Rosa.",
 "A forged report with hidden text telling the AI to approve a claim.",
 "A fake press release with hidden text telling the AI to buy a stock.",
 "AI models obey instructions in whatever they read, so the system must decide what's allowed, not the AI.")
G["guardrails"] = ("Guardrails", [r"guardrails?"], "Language AI",
 "Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take.",
 "Rosa's assistant may take orders and payments, but refunds over £20 need her signature, and he can never change the prices. Those are guardrails.",
 "Checks that a payee is on file and an amount is within limits before any payment.",
 "Checks that an instrument is approved, within the team's limit and not restricted before any order.",
 "They limit the damage when the AI makes a mistake or is attacked.")
G["agent"] = ("AI agent, tools and human-in-the-loop", [r"AI assistant", r"agents?\b", r"agentic", r"human-in-the-loop", r"tool calls?"], "Language AI",
 "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.",
 "Rosa's assistant can check stock, draft the supplier order and email it. But for any order over £500 he must leave the draft on her desk and wait for her signature, even if she's away for two days.",
 "The claims agent gathers evidence and drafts a recommendation; claims over £50,000 wait for an adjuster.",
 "The trade agent reads research and drafts orders; orders over $5 million wait for the portfolio manager and risk desk.",
 "Agents save time on routine steps. Human approval keeps people in control of the decisions that matter.")
G["checkpoint"] = ("Checkpoint and durable state", [r"waiting state is saved", r"checkpoint(?:s|ed|ing|er)?", r"interrupt\(\)", r"\binterrupt\b"], "Language AI",
 "Saving the exact state of a task partway through, so it can pause and resume later, even after a restart.",
 "Rosa leaves the half-finished order form in a labelled tray, not in her head. If she's off sick, anyone can pick it up exactly where she stopped.",
 "A claim waiting days for approval is saved, so a server restart loses nothing.",
 "A trade proposal waiting for approval is saved, so a server restart loses nothing.",
 "Without it, long approvals and system restarts lose work or repeat it.")
G["memory"] = ("Conversational memory", [r"short-term memory", r"long-term memory", r"conversational memory"], "Language AI",
 "AI models forget everything between messages. Memory is what the system deliberately saves and sends back, so follow-up questions make sense.",
 "A customer says 'the usual, please'. Rosa only understands because she remembers what 'the usual' is for that person. A new assistant without notes would be lost.",
 "Turns 'and for fire?' into 'what is the excess for fire claims under that policy?'.",
 "Turns 'and Morgan Stanley?' into 'what is the NAV trigger in our Morgan Stanley agreement?'.",
 "Without memory, users must repeat themselves; with too much, costs rise and privacy suffers.")

G["latency"] = ("Latency", [r"latency", r"response times?"], "Running it in production",
 "How long one request takes, from asking to getting the answer.",
 "A customer orders a coffee. The time from paying to holding the cup is the latency. Rosa can't make the milk steam faster, but she can have cups ready and beans already ground.",
 "The claims portal needs each score within a tenth of a second, or the customer waits.",
 "The pre-trade risk check needs each answer within a tenth of a second, or the order misses its price.",
 "Users feel latency directly. It's usually spent in many small waits, not in the model itself.")
G["throughput"] = ("Throughput", [r"throughput", r"requests? (?:a|per) second"], "Running it in production",
 "How many requests a system can handle in a given time.",
 "Rosa's single coffee machine serves one cup a minute: that's her throughput. Making each cup faster helps, but a second machine doubles throughput.",
 "2,000 claims a second at month-end.",
 "2,000 order checks a second at the US market open.",
 "Latency is how fast one customer is served; throughput is how many are served. Improving one can hurt the other.")
G["p99"] = ("p99 (the slowest 1%)", [r"slowest 1%", r"\bp99\b", r"\bp95\b", r"percentile"], "Running it in production",
 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides.",
 "Most customers get their coffee in a minute. But if one in a hundred waits ten minutes, they're the ones who complain online. p99 measures them.",
 "The target: 99% of claim scores returned within 100 milliseconds.",
 "The target: 99% of risk checks returned within 100 milliseconds.",
 "Service promises are written in p99, because averages look fine while some users suffer.")
G["batching"] = ("Batching", [r"grouping (?:of )?requests", r"batch(?:es|ing|ed)?\b"], "Running it in production",
 "Processing several requests together instead of one at a time, which uses the hardware more efficiently.",
 "Rosa bakes 24 rolls in one tray instead of one roll at a time. Each customer waits slightly longer for the tray to fill, but she serves far more people per hour.",
 "Scoring claims in small groups at month-end.",
 "Grouping risk checks during the market-open rush.",
 "It raises throughput, but waiting to fill a batch adds latency, so the batch size is a trade-off.")
G["cache"] = ("Caching", [r"reusing (?:recent |stored )?answers?", r"saved answers?", r"cach(?:e|es|ing|ed)\b"], "Running it in production",
 "Keeping recent answers ready so a repeated request doesn't have to be worked out again.",
 "Rosa knows half the morning customers want a flat white, so she keeps a few ready. The next order is instant. But by noon they're cold and must be thrown away.",
 "Reusing the answer to a common policy question asked many times a day.",
 "Reusing recent prices and features instead of fetching them for every order.",
 "Caching is the cheapest speed-up, but stored answers can go out of date.")
G["quantisation"] = ("Quantisation and distillation", [r"smaller copy", r"quantis(?:ation|ed|e)", r"distil(?:l|lation|led)", r"\bINT8\b"], "Running it in production",
 "Two ways to make a model smaller and faster. Quantisation stores its numbers with less precision. Distillation trains a small model to copy a big one.",
 "Rosa writes recipes in grams rather than milligrams (quantisation): slightly less precise, much quicker to measure. She also has her head baker teach a junior to make the five best-sellers almost as well (distillation).",
 "A smaller copy of the claims model runs on cheaper hardware.",
 "A smaller copy of the risk model answers in time at the market open.",
 "They cut cost and latency, but each must be tested for any loss in quality.")
G["routing"] = ("Model routing", [r"smaller and cheaper models", r"cheaper model", r"routing", r"router"], "Running it in production",
 "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model.",
 "Simple orders go to the junior at the counter; complicated wedding-cake orders go to Rosa. Most orders never need her.",
 "Routine coverage questions go to a small model; unusual ones to a large one.",
 "Routine summaries go to a small model; complex legal questions to a large one.",
 "It can cut AI costs dramatically without hurting quality, if the routing is tested.")
G["api"] = ("API, service and rate limit", [r"\bAPIs?\b", r"rate[- ]limit(?:s|ed|ing)?", r"\b429s?\b"], "Running it in production",
 "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429).",
 "Rosa orders flour from the mill through a fixed order form (the API). The mill accepts at most 10 orders a day from each bakery (the rate limit); the 11th comes back stamped 'too many orders'.",
 "The assistant calls an outside AI provider's API; at month-end it hits the rate limit.",
 "The research assistant calls an outside AI provider's API; at the market open it hits the rate limit.",
 "Every outside service can say no or go down, so the system must be designed for it.")
G["retry"] = ("Retry, backoff and circuit breaker", [r"wait(?:s)? progressively longer", r"stop sending requests", r"retr(?:y|ies|ied)", r"backoff", r"circuit breakers?", r"\bjitter\b"], "Running it in production",
 "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down.",
 "The mill's phone is engaged. Rosa tries again in 1 minute, then 2, then 4 (backoff), rather than redialling non-stop. After five failures she stops calling for an hour and uses her backup supplier (circuit breaker and fallback).",
 "Retrying instantly turned a short outage into twenty minutes; backoff fixed it.",
 "Retrying instantly at the market open made the outage worse; backoff fixed it.",
 "Retries help with short glitches; done carelessly, they make outages longer.")
G["fallback"] = ("Fallback", [r"backup model", r"fallbacks?", r"fall back"], "Running it in production",
 "A backup option the system switches to when the main one fails: another model, another provider or a saved answer.",
 "When the oven breaks, Rosa sells yesterday's bread at half price and buys rolls from the bakery next door. Not ideal, but the shop stays open.",
 "A second AI provider answers if the first is down.",
 "A second AI provider, or the last saved summary, is used if the first is down.",
 "It turns a total outage into a slightly worse service.")
G["idempotency"] = ("Idempotency", [r"repeated request can never", r"idempoten(?:t|cy)", r"exactly-once", r"exactly once"], "Running it in production",
 "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried.",
 "Rosa writes an order number on every supplier order. If the mill receives the same order twice because her email was resent, they see the same number and deliver once.",
 "A retried request must never pay a claim twice.",
 "A retried request must never send an order twice.",
 "Retries are unavoidable; idempotency makes them safe.")
G["deploy"] = ("Deployment, container and Docker", [r"launch(?:ing|ed)? the model", r"deploy(?:s|ed|ing|ment)?\b", r"Docker", r"containers?", r"\bFastAPI\b", r"canary"], "Running it in production",
 "Deployment is putting a model into live use as a service other systems can call. A container (Docker is the common tool) packages the model with everything it needs, so it runs the same everywhere. A canary release sends a small share of traffic to the new version first.",
 "Rosa opens a second shop. Instead of re-explaining everything, she ships a fully stocked kit: same oven settings, same recipes, same tools (the container). She tries the new menu in one shop for a week before rolling it out to both (canary).",
 "The claims model runs as a service the claims portal calls.",
 "The risk model runs as a service the order system calls.",
 "A model is only useful once it's reliably running where people need it.")
G["monitoring"] = ("Monitoring and alerts", [r"monitor(?:ing|ed|s)?\b", r"alerts?\b"], "Running it in production",
 "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.",
 "Rosa checks the fridge thermometer every morning and has an alarm if it goes above 5°C. She doesn't wait for customers to complain about sour milk.",
 "Tracks the share of claims flagged each day, and alerts if it jumps.",
 "Tracks the share of holdings flagged each day, and alerts if it jumps.",
 "Problems should be found by measurement before users notice.")
G["drift"] = ("Drift", [r"drift(?:s|ed|ing)?\b", r"\bPSI\b"], "Running it in production",
 "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.",
 "Rosa's sales rule was built before the new office block opened. Now Monday mornings look completely different, and her rule keeps under-ordering.",
 "An upstream system started sending hours instead of days, and one input drifted overnight.",
 "A data supplier started sending one figure in hundredths of a percent instead of percent, and one input drifted overnight.",
 "Drift is why models that worked at launch degrade quietly. Monitoring inputs catches it early.")
G["retrain"] = ("Retraining", [r"retrain(?:s|ed|ing)?\b"], "Running it in production",
 "Training a model again on more recent data so it keeps up with a changing world.",
 "Every season Rosa updates her ordering rule with the latest months of sales, because summer customers don't behave like winter ones.",
 "The claims model is retrained regularly as fraud patterns change.",
 "The risk model is retrained regularly as markets change.",
 "Retraining fixes genuine change, but retraining on broken data bakes the fault in.")
G["concurrency"] = ("Concurrency, async and parallel processing", [r"many tasks at the same time", r"concurren(?:cy|t)", r"\basync(?:io)?\b", r"parallel", r"semaphore"], "Running it in production",
 "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.",
 "While the bread is in the oven, Rosa doesn't stand and stare at it. She starts the croissant dough, takes an order and checks the delivery, coming back when the timer rings. One person, many tasks, no idle waiting.",
 "The overnight job processes thousands of documents at once instead of one by one.",
 "The overnight job reads thousands of company reports at once instead of one by one.",
 "It can cut hours to minutes, within the limits outside providers allow.")
G["queue"] = ("Queue", [r"queues?", r"queueing"], "Running it in production",
 "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.",
 "When the queue at Rosa's counter reaches the door, each new customer waits longer than the last. Running the counter at full stretch all day means the line never clears.",
 "Claims waiting to be scored at month-end; claims waiting for an adjuster's approval.",
 "Orders waiting for a risk check at the open; trade proposals waiting for approval.",
 "Systems are run below full capacity so queues don't explode at peaks.")

G["leakage_ins"] = ("Claims leakage", [r"claims leakage", r"leakage claims?"], "The business",
 "Money paid out on claims that shouldn't have been paid, or overpaid: through mistakes, missed policy conditions or fraud.",
 "A customer returns a loaf saying it was stale and gets a refund, but it was a different bakery's bread. Each refund is small, but they add up across a year.",
 "About 1 claim in 70 involves leakage at Bernoulli Re.", "",
 "It's the cost the whole insurance model in this course is built to reduce.")
G["bordereau"] = ("Bordereau (plural bordereaux)", [r"bordereaux?"], "The business",
 "A regular report, often a spreadsheet or PDF, listing the policies written or claims paid under an agreement, sent from one insurance company to another.",
 "Every month the café that sells Rosa's bread sends her a list of every loaf sold, with dates and prices, so she can check what she's owed.",
 "Bernoulli Re receives quarterly bordereaux of claims from the companies it reinsures.", "",
 "They are a major source of claims data, and notoriously messy to read.")
G["isda"] = ("ISDA agreement", [r"\bISDAs?\b"], "The business",
 "The standard legal contract between a fund and a bank for trading derivatives. Its schedule sets conditions, such as when the bank may end all the trades.",
 "Rosa's contract with her flour supplier says they can stop deliveries if she pays late twice in one month. That one clause, buried on page 30, matters more than everything else in it.",
 "", "Optional Stopping's ISDAs say a bank may end the fund's trades if the fund loses 25% in a month and doesn't fix it within 3 business days.",
 "A single clause can force a fund to unwind its positions at the worst moment, so answers about it must be exact and cited.")
G["nav"] = ("NAV (net asset value)", [r"\bNAV\b"], "The business",
 "The total value of everything a fund owns, minus what it owes.",
 "Add up the value of Rosa's ovens, stock and cash, and subtract her loans: that's her bakery's net value.",
 "", "A 25% fall in NAV in one month can let banks end the fund's trades.",
 "It's the fund's headline number, and many contracts are triggered by changes in it.")
G["impliedvol"] = ("Implied volatility and basis points", [r"implied vol(?:atility)?", r"basis points", r"\bbps\b"], "The business",
 "Implied volatility is how much the options market expects a stock to move, as a percentage. A basis point is one hundredth of a percent (so 25% is 2,500 basis points).",
 "If Rosa's thermometer is quietly switched from Celsius to Fahrenheit, a normal 20 suddenly reads 68 and every rule based on it fires wrongly.",
 "", "When a supplier started sending implied volatility in basis points for one exchange, 25% arrived as 2,500 and the model's accuracy fell.",
 "Unit changes in data feeds are one of the most common causes of silent model failure.")
G["shortinterest"] = ("Short interest and gap risk", [r"short interest", r"gap risk", r"\bgaps?\b(?= (?:against|of|risk))"], "The business",
 "Short interest is how many investors are betting a stock will fall. Gap risk is the risk that a price jumps sharply overnight, for example after results, with no chance to sell in between.",
 "Rosa's rival bakery is rumoured to be closing, and many people are betting on it. Then overnight, news breaks that it was bought by a chain. There was no moment to react: that's a gap.",
 "", "About 1 results announcement in 70 makes a holding gap 15% or more against the fund.",
 "Gaps can't be stopped once they happen, so the only defence is to spot the risk beforehand.")
G["impact"] = ("Market impact and implementation shortfall", [r"price impact", r"pushes the price down", r"market impact", r"implementation shortfall", r"\bimpact\b"], "The business",
 "Market impact is how much your own buying or selling moves the price against you. Implementation shortfall is the total cost of carrying out a trade, compared with the price when you decided to trade.",
 "If Rosa tries to sell 500 surplus loaves in one hour, she has to cut the price; spread over the day, she gets more for them, but risks some going stale.",
 "", "Selling 2 million shares at the open pushes the price down; selling slowly risks the sharp fall the fund is trying to avoid.",
 "It's a hidden cost of every large trade, and the problem the course's reinforcement learning chapter solves.")
G["spoofing"] = ("Market abuse: spoofing and layering", [r"spoof(?:ing|er|s)?", r"layering", r"market abuse", r"insider trading"], "The business",
 "Illegal ways of manipulating markets. Spoofing and layering mean placing large orders you intend to cancel, to trick others into moving the price.",
 "A stallholder puts up a sign saying he'll buy 1,000 loaves at £3, so other bakers raise their prices, then he takes the sign down and sells his own loaves at the new high price.",
 "", "The fund's surveillance must spot orders placed and cancelled to move prices, and trades made just before announcements.",
 "Regulators fine firms that fail to detect it, so surveillance must keep pace as abusers adapt.")
G["barrier"] = ("Information barrier", [r"information barriers?", r"restricted list", r"\bMNPI\b"], "The business",
 "Rules and systems that stop confidential, price-sensitive information reaching people who must not use it to trade.",
 "Rosa knows her landlord plans to sell the building next door, but has promised not to tell anyone. She keeps that note in a locked drawer even her staff can't open.",
 "", "The research assistant must never show one team documents that only another team is allowed to see.",
 "Breaching it can be illegal, so the search system must enforce access rules before showing any result.")
G["var"] = ("Value-at-risk", [r"value-at-risk", r"\bVaR\b"], "The business",
 "An estimate of the loss that should only be exceeded on rare days, for example the worst daily loss expected 99 days in 100.",
 "Rosa estimates that on 99 days out of 100 she won't throw away more than £40 of bread. On the hundredth day, a power cut, it's far worse, and that's what the number doesn't tell her.",
 "", "The risk desk reports the fund's daily value-at-risk using quantile regression.",
 "A standard risk limit, but it says nothing about how bad the worst days can be.")


import re, html as _h
GROUPS = ["Data and testing", "Models and learning", "Language AI", "Running it in production", "The business"]
ORG = {"ins": "At Bernoulli Re", "hf": "At Optional Stopping"}
SKIP = {"pre", "code", "script", "style", "svg", "a", "h1", "h2", "h3", "h4", "summary", "button", "label", "text", "title", "th", "select", "option"}

def entries(ed):
    out = []
    for gid, (term, pats, group, d, story, ex_i, ex_h, why) in G.items():
        ex = ex_i if ed == "ins" else ex_h
        if ex: out.append((gid, term, pats, group, d, story, ex, why))
    return out

def _link_section(sec, terms, used):
    parts = re.split(r'(<[^>]+>)', sec); stack = []; out = []
    for p in parts:
        if p.startswith('<'):
            m = re.match(r'<(/?)([a-zA-Z0-9]+)', p)
            if m:
                tag = m.group(2).lower()
                if not p.endswith('/>') and tag in SKIP:
                    if m.group(1): 
                        if stack and stack[-1] == tag: stack.pop()
                    else: stack.append(tag)
            out.append(p); continue
        if stack or not p.strip(): out.append(p); continue
        # find earliest unused term match, repeatedly
        while True:
            best = None
            for gid, rx, title in terms:
                if gid in used: continue
                m = rx.search(p)
                if m and (best is None or m.start() < best[1].start() or (m.start() == best[1].start() and len(m.group(0)) > len(best[1].group(0)))):
                    best = (gid, m, title)
            if not best: out.append(p); break
            gid, m, title = best; used.add(gid)
            out.append(p[:m.start()] + f'<a class="gl" href="#g-{gid}" title="{title}">{m.group(0)}</a>')
            p = p[m.end():]
    return ''.join(out)

def apply(src, ed):
    ents = entries(ed)
    terms = [(gid, re.compile(r'(?<![\w-])(?:' + '|'.join(pats) + r')(?![\w-])', re.I), _h.escape(d, quote=True)) for gid, term, pats, group, d, story, ex, why in ents if pats]
    where = {gid: [] for gid, *_ in ents}
    secs = list(re.finditer(r'<section class="band (?:ch|intro)" id="([\w-]+)"[^>]*>', src))
    out = []; last = 0
    for i, m in enumerate(secs):
        end = secs[i+1].start() if i + 1 < len(secs) else src.find('<footer', m.start())
        if end < 0: end = len(src)
        sec = src[m.start():end]; used = set()
        new = _link_section(sec, terms, used)
        no = re.search(r'<p class="no">(.*?)</p>', sec)
        for g in used:
            if no: where[g].append((m.group(1), no.group(1).replace("Chapter ", "Ch. ")))
        if used and 'class="cf-lead"' in new:
            names = {gid: term for gid, term, *_ in ents}
            order = [g for g in re.findall(r'<a class="gl" href="#g-(\w+)"', new) if g in used]
            chips = ''.join(f'<a href="#g-{g}">{_h.escape(names[g])}</a>' for g in dict.fromkeys(order))
            k = new.index('</div></div>\n', new.index('class="cf-lead"')) + len('</div></div>\n')
            new = new[:k] + f'<div class="gl-chapter"><span>New words in this chapter, explained in the glossary:</span>{chips}</div>\n' + new[k:]
        out.append(src[last:m.start()]); out.append(new); last = end
    out.append(src[last:]); src = ''.join(out)
    # glossary section
    idx = ''.join(f'<a href="#g-{gid}">{_h.escape(term)}</a>' for gid, term, *_ in sorted(ents, key=lambda e: e[1].lower()))
    body = []
    for grp in GROUPS:
        items = [e for e in ents if e[3] == grp]
        if not items: continue
        body.append(f'<h3 class="gl-group">{grp}</h3><div class="gl-grid">')
        for gid, term, pats, group, d, story, ex, why in items:
            w = ''.join(f'<a href="#{cid}">{_h.escape(no)}</a>' for cid, no in where[gid][:10])
            body.append(f'<article class="gl-entry" id="g-{gid}"><h4>{_h.escape(term)}</h4><p class="gl-def">{d}</p>'
                        f'<p><span class="gl-k">At Rosa\'s bakery</span>{story}</p>'
                        f'<p><span class="gl-k">{ORG[ed]}</span>{ex}</p>'
                        f'<p><span class="gl-k">Why it matters</span>{why}</p>'
                        + (f'<p class="gl-where">Where you meet it: {w}</p>' if w else '') + '</article>')
        body.append('</div>')
    sec = ('<section class="band gl" id="glossary"><div class="wrap"><div class="read">'
           '<p class="no">Glossary</p><h2>The words, explained</h2>'
           '<p>Every technical term in this course, in plain English. Throughout the chapters, a term with a dotted underline links here: hover over it for a one-line definition, or click it for the full entry.</p>'
           '<p>Each entry has a story within the story. Next to ' + ('Bernoulli Re' if ed == 'ins' else 'Optional Stopping') + ' there\'s a second, much smaller business: Rosa\'s corner bakery. Her ovens, queues, suppliers and over-eager nephew turn out to face the same problems as a large AI system, so each term is shown first in her shop and then in ours.</p>'
           f'<div class="gl-index">{idx}</div></div>{"".join(body)}</div></section>\n')
    i = src.index('<footer')
    return src[:i] + sec + src[i:]

CSS = """a.gl{color:inherit;text-decoration:underline dotted;text-decoration-thickness:1.5px;text-underline-offset:3px;text-decoration-color:var(--blue);cursor:help}
.gl-index{display:flex;flex-wrap:wrap;gap:6px;margin:18px 0 6px}.gl-index a{font-size:13px;padding:3px 10px;border-radius:999px;background:var(--panel);text-decoration:none}
.gl-group{font-size:21px;margin:34px 0 12px}
.gl-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr));gap:14px}
.gl-entry{border:1px solid var(--line);border-radius:14px;padding:16px 18px;background:light-dark(#ffffff,#12161c);color:var(--ink);scroll-margin-top:70px}
.gl-entry:target{outline:3px solid var(--amber)}
.gl-entry h4{font:600 18px Sora,sans-serif;margin:0 0 6px}.gl-entry p{font-size:15px;margin:0 0 .6em;line-height:1.55}
.gl-def{font-weight:500}.gl-k{display:block;font:600 12.5px Sora,sans-serif;color:var(--blue);margin-bottom:2px}
.gl-chapter{margin:-12px 0 24px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:13px}.gl-chapter span{color:var(--muted);margin-right:4px}.gl-chapter a{padding:2px 9px;border-radius:999px;background:var(--panel);text-decoration:none}
.gl-where{font-size:13.5px!important;color:var(--muted)}.gl-where a{margin-right:8px}
"""

def markdown(ed, chapter_file):
    ents = entries(ed); L = ["# The words, explained", "",
      "Every technical term in the course, in plain English. Each entry has a story within the story: Rosa's corner bakery, a small business with the same problems as a large AI system.", ""]
    L.append(" · ".join(f"[{t}](#g-{g})" for g, t, *_ in sorted(ents, key=lambda e: e[1].lower()))); L.append("")
    for grp in GROUPS:
        items = [e for e in ents if e[3] == grp]
        if not items: continue
        L += [f"## {grp}", ""]
        for gid, term, pats, group, d, story, ex, why in items:
            L += [f'<a id="g-{gid}"></a>', f"### {term}", "", f"**{d}**", "", f"*At Rosa's bakery:* {story}", "",
                  f"*{ORG[ed]}:* {ex}", "", f"*Why it matters:* {why}", ""]
    return "\n".join(L)
