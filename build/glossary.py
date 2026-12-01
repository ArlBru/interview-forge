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
G["vectordb"] = ("Vector database and index", [r"search database", r"vector (?:databases?|stores?)", r"\bindex(?:es|ed)?\b"], "Language AI",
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
G["multimodal"] = ("Multimodal model, OCR and vision-language model", [r"multimodal", r"\bOCR\b"], "Language AI",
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
G["drift"] = ("Drift", [r"drift(?:s|ed|ing)?\b"], "Running it in production",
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


# ---- extended entries: every concept the course names ----
G['fusion'] = ('Fusion: early, late and cross-attention', ['early (?:versus|vs\\.?|or) late fusion', 'late fusion', 'early fusion', 'fusion styles?', '\\bfusion\\b'], 'Language AI',
 "Fusion is how a model combines different kinds of input, such as an image and some text. Early fusion mixes them at the very start, so the model treats them as one input. Late fusion processes each separately and only combines the conclusions at the end. Cross-attention is a middle way: the text side can 'look into' the image side whenever it needs to.",
 "Rosa is judging a cake competition with a written recipe and a photo of each cake. Early fusion: she reads the recipe while looking at the photo, forming one impression. Late fusion: she scores the recipe alone, scores the photo alone, then averages. Cross-attention: she reads the recipe and, whenever it says 'glossy ganache', glances at the photo to check.",
 'Checking a damage photo against the written claim needs the two combined somehow; the choice of fusion affects cost and accuracy.',
 "Checking a chart against the CFO's words needs the two combined somehow; the choice of fusion affects cost and accuracy.",
 'Early fusion catches subtle links but is expensive to train; late fusion is cheap but misses connections between the inputs.')
G['flamingo'] = ('Flamingo-style model (cross-attention into a frozen LLM)', ['Flamingo(?:-style)?', 'frozen LLM', 'cross-attention'], 'Language AI',
 "A design, named after DeepMind's 2022 Flamingo model, that adds vision to an existing language model without retraining it. The language model is 'frozen' (left unchanged). New layers are slotted in between its layers, and they let the text look at the image through cross-attention.",
 "Rosa has a brilliant, set-in-his-ways head baker who has never worked with photos. Rather than retrain him, she gives him an assistant who stands beside him with the customer's cake photo and answers his questions about it ('what colour is the icing?'). The head baker is unchanged; the assistant is new, and only the assistant needs teaching.",
 'Lets a team add image understanding to a language model they already trust, training only the small new parts.',
 'Lets a team add image understanding to a language model they already trust, training only the small new parts.',
 "It's much cheaper than training a model from scratch, but the image and text never fully mix, so very fine visual detail can be missed.")
G['omni'] = ('Omni (natively multimodal) model', ['\\bomni\\b', 'natively multimodal', 'native \\"?omni\\"?'], 'Language AI',
 'A model trained from the start on text, images, audio and sometimes video together, as one system, rather than a language model with vision bolted on afterwards. It can take in and often produce any of these.',
 "Instead of hiring a baker and then giving him a photo assistant, Rosa trains an apprentice from day one by tasting, looking, listening to the oven and reading recipes all at once. He doesn't translate a photo into words first; he simply sees the cake.",
 'A single model that can read a chart, listen to a recorded call and answer in speech, without separate tools for each.',
 'A single model that can read a chart, listen to a recorded call and answer in speech, without separate tools for each.',
 'The most capable approach, but by far the most expensive to train, so most companies use one rather than build one.')
G['encoders'] = ('Encoder, vision encoder and projector', ['vision encoders?', 'image encoders?', 'text encoders?', 'projector', '\\bencoders?\\b'], 'Language AI',
 "An encoder turns an input (text, an image) into a list of numbers that captures its meaning. A vision encoder does this for images. A projector is a small translator that reshapes the vision encoder's numbers into the format a language model expects.",
 "Rosa's French supplier sends descriptions in French (the vision encoder's output). Her assistant only reads English (the language model). A translator in the middle (the projector) turns each French note into English he can use.",
 "A chart is turned into numbers by the vision encoder; the projector converts them into 'visual tokens' the language model reads like words.",
 "A chart is turned into numbers by the vision encoder; the projector converts them into 'visual tokens' the language model reads like words.",
 'Most vision-language models are built this way: a vision encoder, a projector, and a language model.')
G['clip'] = ('CLIP and contrastive learning', ['\\bCLIP\\b', 'SigLIP', 'contrastive', 'dual encoders?'], 'Language AI',
 "Contrastive learning teaches a model by showing it pairs that match and pairs that don't, and pushing matches together and mismatches apart. CLIP (OpenAI, 2021) used it on hundreds of millions of image–caption pairs, so pictures and their descriptions end up with similar numbers.",
 'Rosa trains a new assistant with a stack of cake photos and labels. \'This photo goes with "lemon drizzle"; it does not go with "chocolate fudge".\' After thousands of these, he can match a photo to a description he\'s never seen.',
 'Lets the system find the image that best matches a description, or the description that best matches an image.',
 'Lets the system find the image that best matches a description, or the description that best matches an image.',
 "It's what makes searching images by meaning possible.")
G['zeroshot'] = ('Zero-shot, few-shot', ['zero-shot', 'few-shot'], 'Language AI',
 "Zero-shot: the model handles a task it was never specifically trained for, guided only by the instruction. Few-shot: it's shown a handful of examples in the instruction first.",
 "Asked to make a 'raspberry pistachio tart' she's never made, Rosa manages from general skill (zero-shot). If the customer brings two photos of similar tarts, she does even better (few-shot).",
 'Classifying a chart or note into categories without collecting any training labels.',
 'Classifying a chart or note into categories without collecting any training labels.',
 'Saves the cost of collecting labelled data, but is usually less accurate than a model trained for the task.')
G['vlm'] = ('Vision-language model (VLM) and visual tokens', ['\\bVLMs?\\b', 'vision-language models?', 'visual tokens', 'LLaVA(?:-style)?'], 'Language AI',
 "A language model that can also look at images. The image is cut into small squares (patches); each is turned into numbers and handed to the language model as if it were a word: a 'visual token'.",
 "Rosa cuts a photo of a cake into a grid of small squares and describes each square on a card. Her assistant reads the cards in order alongside the customer's message, as if they were part of the conversation.",
 'Reads a broker chart or a scanned form and answers questions about it.',
 'Reads a broker chart or a scanned form and answers questions about it.',
 "Opens up all the information locked in pictures, but each image costs many tokens, so it's expensive.")
G['vla'] = ('Vision-language-action (VLA) model', ['\\bVLAs?\\b', 'vision-language-action', 'physical AI'], 'Language AI',
 "A vision-language model whose output isn't text but actions for a robot: move the arm, grip, release.",
 "Rosa's apprentice not only looks at the dough and understands 'knead it until smooth'; his hands then actually knead it.",
 "Not used in this course's business; it appears because interviewers ask about it as the next frontier.",
 "Not used in this course's business; it appears because interviewers ask about it as the next frontier.",
 "It's where AI meets robotics, so it raises safety questions text models don't.")
G['diffusion'] = ('Diffusion, flow matching and classifier-free guidance', ['diffusion', 'flow[- ]matching', 'classifier-free guidance'], 'Language AI',
 'Diffusion models create images (or other outputs) by starting from random noise and removing it step by step until a picture emerges. Flow matching is a newer, faster variant. Classifier-free guidance is a dial that controls how strictly the result follows the instruction.',
 "Rosa sculpts a sugar rose by starting from a rough lump and refining it in many small passes, each a little closer to a rose. The guidance dial is how closely she sticks to the customer's photo versus her own artistic sense.",
 'Mentioned in interviews alongside language models, which build their output one token at a time instead.',
 'Mentioned in interviews alongside language models, which build their output one token at a time instead.',
 'Explains how image generators work and why they differ from text generators.')
G['autoregressive'] = ('Autoregressive generation', ['autoregressive'], 'Language AI',
 'Producing output one piece at a time, where each new piece depends on all the pieces before it. This is how language models write.',
 "Rosa pipes 'Happy Birthday' letter by letter, each letter placed according to the ones already on the cake.",
 'Every answer the assistant writes is generated token by token.',
 'Every answer the assistant writes is generated token by token.',
 "It's why long answers take longer and cost more: each token is a separate step.")
G['kvcache'] = ('KV cache', ['KV[- ]cache', '\\bKV\\b'], 'Language AI',
 "While writing an answer, a language model stores a summary of every token it has already read (the 'keys' and 'values' that attention uses) so it doesn't recompute them for each new token. That store is the KV cache, and it grows with the length of the conversation.",
 'Writing a long order, Rosa keeps a running tally on a notepad instead of re-adding every line each time she writes a new item. The notepad saves time, but a very long order fills a lot of pages.',
 'The memory used per user, and so how many users one server can handle, depends mostly on the KV cache.',
 'The memory used per user, and so how many users one server can handle, depends mostly on the KV cache.',
 "It's the main reason long conversations are expensive and limit how many users share a machine.")
G['gqa'] = ('GQA and MQA (sharing the attention memory)', ['\\bGQA\\b', '\\bMQA\\b', 'grouped-query', 'multi-query'], 'Language AI',
 "Ways to shrink the KV cache. Normally each attention 'head' keeps its own notes; multi-query attention (MQA) makes all heads share one set, and grouped-query attention (GQA) makes small groups share.",
 "Rosa's eight assistants each kept a separate copy of the day's orders. Now groups of two share one copy (GQA) or everyone shares one master copy (MQA). Far less paper, at a small cost in each person's detail.",
 'Lets more users run on the same hardware at once.',
 'Lets more users run on the same hardware at once.',
 'A cheap way to cut memory, with a small possible loss in quality.')
G['moe'] = ('Mixture of experts (MoE)', ['\\bMoE\\b', 'mixtures? of experts'], 'Language AI',
 "A model made of many specialist sub-models ('experts'), where a router sends each token to only a few of them. The model is huge in total but each token only uses a small part, so it's cheaper to run than its size suggests.",
 "Rosa's kitchen has a bread expert, a pastry expert, a cake expert and so on. Each order goes only to the two most suitable, not to all of them. The kitchen knows a great deal, but each order only costs two people's time.",
 'Large commercial models often use this design to give high quality per unit of computing.',
 'Large commercial models often use this design to give high quality per unit of computing.',
 'More knowledge for the same running cost, but all the experts must still be kept in memory.')
G['speculative'] = ('Speculative decoding', ['speculative decoding', 'draft model', '\\bdraft\\b(?= (?:acceptance|disagrees))'], 'Language AI',
 'A speed-up where a small, fast model guesses the next several tokens and the big model checks them all at once, keeping the ones it agrees with.',
 'A junior writes the next five lines of a recipe card; Rosa reads them in one glance and keeps those that are right, fixing the first wrong one. Faster than writing every line herself, as long as the junior is usually right.',
 "Makes the assistant's answers appear faster without changing them.",
 "Makes the assistant's answers appear faster without changing them.",
 'Faster answers at no quality cost, but little gain if the small model often guesses wrong.')
G['prefill'] = ('Prefill and decode', ['prefill', '\\bdecode\\b', 'time-to-first-token', '\\bTTFT\\b'], 'Language AI',
 "The two phases of a language model's work. Prefill reads the whole input at once (fast per token, done in parallel). Decode writes the answer one token at a time (slower). Time-to-first-token mostly measures prefill.",
 'Rosa reads the whole order slip in one go (prefill), then writes the label letter by letter (decode).',
 'Long documents make prefill slow; long answers make decode slow.',
 'Long documents make prefill slow; long answers make decode slow.',
 'Knowing which phase is slow tells you which fix to apply.')
G['sampling'] = ('Sampling, top-k, top-p and beam search', ['top-p', 'nucleus', 'beam search', 'greedy decoding', 'sampling'], 'Language AI',
 'Ways a model chooses each next token from its list of probabilities. Greedy: always the most likely. Top-k / top-p: pick randomly among only the most likely few. Beam search: keep several candidate sentences going and pick the best at the end.',
 'Choosing the next ingredient, Rosa can always pick her favourite (greedy), pick at random among her top three (top-k), or try out a few whole recipes in her head before committing (beam search).',
 'Factual answers use near-greedy settings; creative drafts allow more randomness.',
 'Factual answers use near-greedy settings; creative drafts allow more randomness.',
 'Controls the balance between consistency and variety.')
G['softmax'] = ('Softmax, sigmoid and logits', ['softmax', 'sigmoid', 'logits?', 'σ\\(z\\)'], 'Maths and statistics',
 "A model's raw output scores are called logits. A sigmoid squashes a single score into a probability between 0 and 1. Softmax turns a list of scores into probabilities that add up to 1.",
 "Rosa gives each cake in a competition raw points (logits). To announce 'chance of winning', she converts the points so all the chances add up to 100% (softmax).",
 "The claims or risk model's final step is a sigmoid that turns its score into a probability.",
 "The claims or risk model's final step is a sigmoid that turns its score into a probability.",
 'They turn arbitrary numbers into probabilities people can use.')
G['positional'] = ('Positional encoding (RoPE, ALiBi)', ['positional (?:encodings?|schemes?)', '\\bRoPE\\b', 'ALiBi'], 'Language AI',
 "Attention on its own doesn't know word order, so models add information about each token's position. RoPE and ALiBi are two popular ways to do it, and they affect how well a model copes with longer text than it was trained on.",
 "Rosa's order slips get shuffled on the spike, so she numbers each line. Without numbers, 'add sugar then bake' and 'bake then add sugar' look the same.",
 'Why some models handle 100-page reports better than others.',
 'Why some models handle 100-page reports better than others.',
 'Word order changes meaning, so position must be encoded.')
G['multihead'] = ('Attention heads, layers and parameters', ['multi-head', 'attention heads?', '\\bheads\\b', 'parameters', 'weights\\b'], 'Language AI',
 "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.",
 "Rosa's recipe book has thousands of tiny adjustable settings: grams, minutes, degrees (parameters). Her team of tasters each check one thing at the same time: sweetness, texture, colour (heads).",
 'A small specialised model has around 100 million parameters; large general models have hundreds of billions.',
 'A small specialised model has around 100 million parameters; large general models have hundreds of billions.',
 'More parameters usually means more capability but higher cost.')
G['encdec'] = ('Encoder and decoder models', ['decoder(?:-only)?', 'encoder-decoder', 'encoder-only'], 'Language AI',
 'Encoder models (like BERT) read text and produce an understanding of it. Decoder models (like GPT) generate text. Encoder-decoder models do both, for tasks like translation.',
 'One assistant reads complaint letters and files them (encoder). Another writes replies (decoder). A third reads French orders and writes them out in English (encoder-decoder).',
 'Encoders sort and search; decoders answer and draft.',
 'Encoders sort and search; decoders answer and draft.',
 'Choosing the right type saves a lot of cost.')
G['bpe'] = ('Tokenizer and BPE', ['tokenizers?', '\\bBPE\\b', 'byte-pair'], 'Language AI',
 'A tokenizer splits text into tokens. Byte-pair encoding (BPE) is the usual method: it starts from single characters and repeatedly merges the most frequent pairs, so common words become one token and rare words are split into pieces.',
 "Rosa's shorthand: she writes 'cro' for croissant because she writes it all day, but spells out 'kouign-amann' letter by letter because it's rare.",
 'Explains why some names or codes cost more tokens than ordinary words.',
 'Explains why some names or codes cost more tokens than ordinary words.',
 'Token counts drive cost, so the tokenizer quietly affects the bill.')
G['tfidf'] = ('TF-IDF', ['TF-IDF'], 'Maths and statistics',
 'An old, simple way to score how important a word is to a document: frequent in this document, rare across all documents.',
 "'Bread' appears in every recipe Rosa owns, so it tells her nothing; 'cardamom' appears in only two, so it's a strong clue to which recipe a note is about.",
 'A cheap baseline for keyword search and text classification.',
 'A cheap baseline for keyword search and text classification.',
 'Often surprisingly good, and a yardstick for fancier methods.')
G['crossenc'] = ('Cross-encoder and bi-encoder (two towers)', ['cross-encoders?', 'bi-encoders?', 'two[- ]towers?'], 'Language AI',
 'Two ways to compare a question with a document. A bi-encoder (two towers) turns each into numbers separately and compares the numbers, which is fast enough for millions of documents. A cross-encoder reads the question and document together, which is far more accurate but too slow for more than a shortlist.',
 'To match customers to cakes, Rosa can give each customer and each cake a quick score card and match the cards (bi-encoder), or sit each customer down with each cake and watch them taste it (cross-encoder). She uses the cards to pick a shortlist, then does tastings only for the shortlist.',
 'Search uses a bi-encoder to shortlist 30 passages, then a cross-encoder to pick the best 4.',
 'Search uses a bi-encoder to shortlist 30 passages, then a cross-encoder to pick the best 4.',
 'Combining both gives speed and accuracy.')
G['cosine'] = ('Cosine similarity and dot product', ['cosine(?: similarity)?', 'dot products?'], 'Maths and statistics',
 'Ways to measure how similar two lists of numbers (embeddings) are. Cosine similarity compares their direction, ignoring size: 1 means the same direction, 0 unrelated.',
 "Two customers' tastes: one buys lots of sweet and a little savoury, another buys a little of both in the same proportion. Their quantities differ, but their tastes point the same way: high cosine similarity.",
 "Finding the passages whose embeddings point most nearly the same way as the question's.",
 "Finding the passages whose embeddings point most nearly the same way as the question's.",
 "It's the core calculation behind search by meaning.")
G['ann'] = ('Approximate nearest neighbour search (ANN, HNSW, IVF-PQ, DiskANN)', ['\\bANN\\b', 'HNSW', 'IVF-PQ', 'DiskANN', 'nearest[- ]neighbou?rs?'], 'Language AI',
 'Finding the closest embeddings to a query exactly means comparing against every one, which is too slow at scale. Approximate methods build shortcuts (HNSW builds a network of links between neighbours; IVF-PQ groups and compresses; DiskANN works from disk) to find almost-the-closest very fast.',
 "To find a customer's favourite cake among 10,000 recipes, Rosa doesn't read them all. She goes to the right aisle, then the right shelf, then checks the few cards there. She might occasionally miss the perfect one on the next shelf, but she's a thousand times faster.",
 'Searching millions of passages in milliseconds.',
 'Searching millions of passages in milliseconds.',
 'Trades a tiny amount of accuracy for a huge gain in speed; must be checked against exact search now and then.')
G['rrf'] = ('Reciprocal rank fusion (RRF)', ['\\bRRF\\b', 'reciprocal rank fusion', 'fuse(?:d)? (?:them )?by rank'], 'Language AI',
 "A simple way to combine two ranked lists (for example, from meaning search and keyword search) by giving each item points based on its position in each list, not on the two systems' incomparable scores.",
 'Two judges rank the same ten cakes with different scoring systems. Rosa ignores their raw marks and gives each cake points for its position: 1st place gets the most. Adding the points gives a fair combined ranking.',
 'Merges keyword and meaning search results for each question.',
 'Merges keyword and meaning search results for each question.',
 'No need to make two different scoring systems agree.')
G['hyde'] = ('Query rewriting, multi-query and HyDE', ['\\bHyDE\\b', 'query (?:rewriting|condensing)', 'multi-query', 'self-query'], 'Language AI',
 'Techniques that improve a question before searching: rewriting a follow-up into a full question, searching with several phrasings, or (HyDE) having the AI draft a hypothetical answer and searching for passages similar to that.',
 "A customer says 'one of those twisty things'. Rosa asks herself 'what would the answer look like? Probably a cinnamon swirl or a pretzel', and looks for those.",
 'Turns vague or follow-up questions into searches that find the right passages.',
 'Turns vague or follow-up questions into searches that find the right passages.',
 'Many retrieval failures are really question failures.')
G['parentchild'] = ('Parent–child retrieval, overlap and breadcrumbs', ['parent[–-]child', 'overlap', 'breadcrumbs?'], 'Language AI',
 'Refinements to chunking. Overlap repeats a little text between neighbouring chunks so nothing is cut in half. Breadcrumbs attach the section title to each chunk. Parent–child retrieval searches small chunks but hands the AI the bigger section they came from.',
 'Rosa cuts the recipe book into cards, but writes the recipe name at the top of every card (breadcrumbs), repeats the last line of each card at the top of the next (overlap), and, when a card matches, hands over the whole recipe it came from (parent–child).',
 'Keeps legal conditions with their exceptions, and every passage traceable to its section.',
 'Keeps legal conditions with their exceptions, and every passage traceable to its section.',
 'Small search units find things precisely; larger context lets the AI answer properly.')
G['ndcg'] = ('Ranking metrics: recall@k, NDCG, CTR', ['\\bNDCG\\b', '\\bCTR\\b', 'click-through'], 'Maths and statistics',
 "Ways to measure a ranked list. Recall@k: is the right item somewhere in the top k? NDCG: are the best items near the top, with more credit for higher places? CTR (click-through rate): how often people click what's shown.",
 "Judging Rosa's window display: is the bestseller in the window at all (recall@k), is it at the front where people look first (NDCG), and do people actually come in and buy it (CTR)?",
 'Used to judge the similar-cases search and the document retrieval.',
 'Used to judge the similar-cases search and the document retrieval.',
 'Each answers a different question about whether search is working.')
G['kg'] = ('Knowledge graph and multi-hop questions', ['knowledge graphs?', 'multi-hop'], 'Language AI',
 "A knowledge graph stores facts as links between things ('swap X is governed by agreement Y'). Multi-hop questions need several of these links chained together to answer.",
 "'Which supplier sends the flour used in our best-selling loaf?' needs two steps: best-selling loaf → its flour → that flour's supplier.",
 "'Which clause applies to this claim's policy?' needs claim → policy → clause.",
 "'Can this bank end this swap?' needs swap → agreement → termination clause.",
 "Flat search often fails on these, so they're tested specifically.")
G['faithful'] = ('Faithfulness and LLM-as-judge', ['faithful(?:ness)?', 'LLM[- ]judges?', 'LLM-as-(?:a-)?judge', '\\bjudge model\\b'], 'Language AI',
 'Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading.',
 "Rosa asks a trusted senior baker to taste-test every new batch against the recipe card. He's not perfect, but checking him against her own tasting now and then keeps him honest.",
 'Every answer on the golden set is graded for faithfulness automatically.',
 'Every answer on the golden set is graded for faithfulness automatically.',
 'Lets quality be measured on every change, at a fraction of the cost of human review.')
G['auc'] = ('ROC-AUC and PR-AUC', ['ROC-AUCs?', 'PR-AUC', '\\bAUC\\b', 'ROC curve'], 'Maths and statistics',
 'Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare.',
 "Rosa ranks every loaf by how likely it is to go stale. ROC-AUC asks: pick one stale and one fresh loaf at random, how often did she rank the stale one higher? PR-AUC asks how clean her 'likely stale' pile is as she works down it.",
 'Used to compare models before choosing a cut-off.',
 'Used to compare models before choosing a cut-off.',
 'PR-AUC is the honest choice for rare events like fraud or sharp falls.')
G['f1'] = ('F1 score and confusion matrix', ['\\bF1\\b', 'confusion matri(?:x|ces)', 'true positives?', 'false positives?', 'false negatives?'], 'Maths and statistics',
 'A confusion matrix counts the four outcomes: correctly flagged, wrongly flagged (false positives), wrongly missed (false negatives), correctly left alone. F1 combines precision and recall into one number.',
 "Rosa's smoke alarm: rang for real smoke, rang for toast, stayed silent during real smoke, stayed silent on a normal day. The two middle ones are the costly mistakes.",
 "A false positive wastes the team's time; a false negative misses a real problem.",
 "A false positive wastes the team's time; a false negative misses a real problem.",
 "Different mistakes cost different amounts, which is why one accuracy number isn't enough.")
G['brier'] = ('Brier score and reliability diagram', ['Brier', 'reliability diagrams?'], 'Maths and statistics',
 'Ways to check whether probabilities are honest. The Brier score is the average squared gap between predicted probability and what happened. A reliability diagram plots predicted against actual rates.',
 "Rosa's forecasts of 'chance we sell out' are plotted against how often they really sold out. If her 70% days sold out 70% of the time, the dots sit on the diagonal.",
 'Checks whether a score of 0.3 can be trusted as a 30% chance.',
 'Checks whether a score of 0.3 can be trusted as a 30% chance.',
 'Needed whenever probabilities are used directly in decisions.')
G['mcnemar'] = ("McNemar's test, corrected t-test and bootstrap", ['McNemar', 'Nadeau(?:–|-)Bengio', 'corrected t-test', 'bootstrap(?:ped)?(?! aggregat)', '\\bt-test\\b'], 'Maths and statistics',
 "Statistical tests for comparing two models fairly. McNemar's test looks only at cases where the models disagree. The corrected t-test handles repeated tests on overlapping data. The bootstrap resamples the data many times to show how much a result could vary.",
 'Two bakers judge 100 cakes. Rosa ignores the cakes they agree on and asks: of the ones they disagree about, does one baker win clearly more often (McNemar)? She also re-runs the contest many times with random cakes to see how stable the winner is (bootstrap).',
 'Used to decide whether a new model is genuinely better.',
 'Used to decide whether a new model is genuinely better.',
 "Turns 'it looked better' into 'it is better, by this much, with this confidence'.")
G['multiple'] = ('Multiple comparisons (Holm, Bonferroni, deflated Sharpe)', ['multiple comparisons', 'multiple testing', '\\bHolm\\b', 'Bonferroni', 'deflat(?:ed?|ing)'], 'Maths and statistics',
 'If you test many ideas, some will look good by luck. Corrections like Holm and Bonferroni raise the bar for each test; the deflated Sharpe ratio does the same for investment strategies.',
 'Rosa tries 20 new recipes. One sells unusually well in its first week. With 20 tries, one lucky week is expected, so she needs stronger evidence before putting it on the permanent menu.',
 'Applied whenever many models or strategies are compared.',
 'Applied whenever many models or strategies are compared.',
 'Prevents mistaking the luckiest idea for the best one.')
G['ci'] = ('Confidence interval and standard error', ['confidence intervals?', 'standard errors?', '(?-i:SE)\\b'], 'Maths and statistics',
 'A standard error measures how much an estimate would vary if you repeated the study. A confidence interval is the range the true value probably lies in.',
 "'We sell 120 loaves on Saturdays, give or take 15.' The 'give or take' is the uncertainty; 105 to 135 is the confidence interval.",
 'A Sharpe ratio of 1.8 over two years comes with a wide interval, roughly 0.4 to 3.2.',
 'A Sharpe ratio of 1.8 over two years comes with a wide interval, roughly 0.4 to 3.2.',
 'A number without its uncertainty can badly mislead.')
G['likelihood'] = ('Likelihood, MLE and MAP', ['likelihood', '\\bMLE\\b', '(?-i:MAP)\\b'], 'Maths and statistics',
 'Likelihood measures how probable the observed data is under a model. Maximum likelihood (MLE) picks the settings that make the data most probable. MAP does the same but also includes a prior belief about sensible settings.',
 "Rosa sees 8 sunny Saturdays with big sales. MLE: 'sunny Saturdays are big days.' MAP: 'probably, but I also know one month is a small sample, so I'll hold that belief a little more loosely.'",
 'Most loss functions in the course are likelihoods in disguise.',
 'Most loss functions in the course are likelihoods in disguise.',
 'Explains why particular loss functions are the right choice.')
G['distributions'] = ('Gaussian, Poisson and Bernoulli distributions', ['Gaussians?', 'Poisson', 'Bernoulli(?! Re| family| numbers)', 'normal distribution'], 'Maths and statistics',
 'Standard shapes for randomness. Gaussian (normal): the bell curve, for measurements. Poisson: for counts of events. Bernoulli: for yes/no outcomes.',
 'Loaf weights follow a bell curve (Gaussian). The number of customers arriving in five minutes is a Poisson count. Whether a given customer buys a croissant is a Bernoulli yes/no.',
 'Each kind of target has a natural distribution and matching loss function.',
 'Each kind of target has a natural distribution and matching loss function.',
 'Matching the model to the shape of the data improves results.')
G['covariance'] = ('Variance, covariance and eigenvectors', ['covariance', 'eigenvectors?', 'eigenvalues?'], 'Maths and statistics',
 'Variance measures how spread out a quantity is. Covariance measures whether two quantities move together. Eigenvectors of the covariance matrix are the main directions in which the data spreads, which is what PCA finds.',
 "Coffee and croissant sales rise and fall together (positive covariance). The main 'direction' of Rosa's sales is simply 'busy day versus quiet day'.",
 "PCA on daily returns finds 'the whole market moving' as its first direction.",
 "PCA on daily returns finds 'the whole market moving' as its first direction.",
 'The maths behind summarising many variables in a few.')
G['stratified'] = ('Stratified sampling and splits', ['stratified'], 'Maths and statistics',
 'Sampling or splitting so each group keeps the same proportion as in the whole dataset, which matters for rare cases.',
 "If 1 in 50 of Rosa's customers is gluten-free, a fair survey of 100 customers should include about 2 of them, not 0 by bad luck.",
 'Keeps the rare cases present in every training and test slice.',
 'Keeps the rare cases present in every training and test slice.',
 'Without it, a test slice can end up with no rare cases at all.')
G['hypothesis'] = ('Hypothesis and null hypothesis', ['null hypothesis', 'H-zero', 'hypothes(?:is|es)'], 'Maths and statistics',
 "A hypothesis is a claim to test. The null hypothesis is the 'nothing is going on' version (the two models are equally good); a test asks whether the data is surprising enough to reject it.",
 "Rosa's null hypothesis: 'the new oven bakes the same as the old one.' Only if the new loaves are clearly better over many batches does she reject it.",
 'Written down before any comparison is run.',
 'Written down before any comparison is run.',
 'Deciding the test in advance stops people moving the goalposts.')
G['drifttests'] = ('Drift tests: PSI and KS test', ['\\bPSI\\b', '\\bKS\\b(?: test)?', 'Kolmogorov'], 'Maths and statistics',
 'Statistics that measure how much a data distribution has changed. PSI (population stability index) compares the share of data in each band before and after. The KS test compares two distributions directly.',
 "Rosa compares this month's customer ages with last month's in bands: under 30, 30–50, over 50. A big shift between the bands tells her the customer mix has changed.",
 'A daily PSI check caught the data-feed problem in the deploy chapter.',
 'A daily PSI check caught the data-feed problem in the deploy chapter.',
 'Detects changes before accuracy can be measured.')
G['outliers'] = ('Outliers, z-score and IQR', ['outliers?', 'z-scores?', '\\bIQR\\b'], 'Maths and statistics',
 'Outliers are values far from the rest. A z-score measures how many standard deviations from average a value is; the IQR rule flags values well outside the middle half of the data.',
 "Most orders are for 1 to 10 loaves; one order is for 400. It could be a typo, or a wedding. Flag it and ask; don't just delete it.",
 'A £250,000 claim may be a genuine large loss.',
 'A −40% day may be a genuine crash, or a missed stock split.',
 'In risk and fraud, outliers are often the most important data, not errors.')
G['optimiser'] = ('Learning rate, epoch, optimiser (SGD, Adam)', ['learning rates?', 'epochs?', '\\bSGD\\b', '\\bAdam(?:W)?\\b', 'optimis(?:er|ers)', 'iterations?'], 'Models and learning',
 'Training adjusts a model in small steps. The learning rate is the size of each step. An epoch is one full pass through the training data. An optimiser (SGD, Adam) is the method that decides each step.',
 'Rosa adjusts the oven temperature after each batch. Big changes (high learning rate) overshoot; tiny changes take weeks. One week of trying every recipe once is an epoch.',
 'Training the neural models in the course takes many epochs with a carefully chosen learning rate.',
 'Training the neural models in the course takes many epochs with a carefully chosen learning rate.',
 'Badly chosen steps make training slow, unstable or stuck.')
G['earlystop'] = ('Early stopping', ['early[- ]stopping'], 'Models and learning',
 'Stopping training when performance on the validation data stops improving, before the model starts memorising.',
 'Rosa keeps kneading until the dough passes the stretch test, and stops there. Kneading longer makes it tough.',
 'The gradient-boosting model stops adding trees once validation results stop improving.',
 'The gradient-boosting model stops adding trees once validation results stop improving.',
 'A simple, effective guard against overfitting.')
G['dropout'] = ('Dropout, label smoothing and normalisation', ['dropout', 'label smoothing', 'layer ?norm(?:alisation)?', 'batch ?norm(?:alisation)?'], 'Models and learning',
 'Techniques that make neural networks train more steadily and generalise better. Dropout randomly switches off parts of the network during training. Label smoothing stops the model being 100% certain. Normalisation keeps the numbers inside each layer in a stable range.',
 'Rosa trains her team so no task depends on one person: each day, someone random is off (dropout), so everyone learns every job.',
 'Standard settings inside the neural models.',
 'Standard settings inside the neural models.',
 'They reduce overfitting and make training reliable.')
G['activation'] = ('Activation function (ReLU) and residual connections', ['ReLU', 'activations?', 'residual(?: connections?)?', 'non-linearit(?:y|ies)'], 'Models and learning',
 'An activation function adds a bend (non-linearity) after each layer so the network can learn curved, complex patterns; ReLU is the most common. Residual connections let information skip past layers, which makes very deep networks trainable.',
 "Without bends, stacking many straight rulers only ever gives a straight line. Activations let Rosa's 'recipe adjustments' curve, for example: more sugar helps, but only up to a point.",
 'Inside every neural model in the course.',
 'Inside every neural model in the course.',
 "They're what make deep networks more powerful than simple formulas.")
G['vanishing'] = ('Vanishing and exploding gradients, numerical stability', ['vanishing gradients?', 'exploding', 'gradient clipping', 'numerically (?:un)?stable', 'numerical(?:ly)? stability', 'log-sum-exp', 'overflow'], 'Models and learning',
 "Problems in training deep networks. Vanishing gradients: the learning signal shrinks to nothing on its way back through the layers. Exploding: it grows out of control. Numerical stability means calculating in ways that don't break on very large or tiny numbers.",
 "Rosa whispers a correction down a line of ten bakers; by the end it's inaudible (vanishing). Or each one shouts it louder until it's chaos (exploding).",
 'Why some losses are computed with special, stable functions.',
 'Why some losses are computed with special, stable functions.',
 'Unstable training wastes time and can silently produce bad models.')
G['lr'] = ('Logistic regression, ridge and lasso', ['logistic regression', '\\bridge\\b', '\\blasso\\b', '(?-i:L1)\\b', '(?-i:L2)\\b', 'Huber'], 'Models and learning',
 "Logistic regression is the classic simple model for yes/no outcomes. Ridge (L2) and lasso (L1) are versions that penalise large weights to avoid overfitting; lasso can switch unhelpful features off entirely. Huber is a version that isn't thrown by extreme values.",
 "Rosa's simple rule: 'each extra degree of heat adds 2% to the chance we sell out of ice cream'. Ridge keeps every factor's effect modest; lasso decides 'the day of the week doesn't matter at all' and drops it.",
 'The simple baseline every fancier model must beat.',
 'The simple baseline every fancier model must beat.',
 'Fast, explainable and often hard to beat by much.')
G['svmknn'] = ('SVM, KNN, naive Bayes and kernels', ['\\bSVMs?\\b', '\\bKNN\\b', 'k-nearest', 'naive Bayes', 'kernels?', 'perceptron'], 'Models and learning',
 'Classic classification methods. SVM (support vector machine) draws the widest possible boundary between two groups; a kernel lets it draw curved boundaries. KNN (k-nearest neighbours) labels a case by looking at the most similar past cases. Naive Bayes combines simple word or feature probabilities.',
 "Sorting customers into 'regular' and 'one-off': SVM draws a line on her chart with the widest gap between the groups; KNN asks 'what were the five most similar customers?'; naive Bayes adds up clues like 'came before 8am' and 'paid by app'.",
 'Used in the classical chapter for sorting text and finding similar cases.',
 'Used in the classical chapter for sorting text and finding similar cases.',
 'Old but useful baselines, especially for text and small data.')
G['unsup'] = ('t-SNE, ICA, Gaussian mixtures and LDA', ['t-SNE', '\\bICA\\b', 'Gaussian mixtures?', '\\bGMMs?\\b', '(?-i:LDA)\\b', '\\bEM\\b(?= algorithm|\\))'], 'Models and learning',
 'More classical techniques. t-SNE draws high-dimensional data as a 2-D picture. ICA separates mixed signals. Gaussian mixture models find overlapping groups. LDA (linear discriminant analysis) finds the direction that best separates labelled groups.',
 "At a noisy market, ICA is Rosa picking out her own stallholder's voice from the crowd; t-SNE is sketching a map of all her customers so similar ones sit close together.",
 'Appear in breadth questions more than in the main build.',
 'Appear in breadth questions more than in the main build.',
 "Know what each is for; you'll rarely need to implement them.")
G['cnn'] = ('Convolution (CNN)', ['convolution(?:al)?', '\\bCNNs?\\b'], 'Models and learning',
 'A convolutional neural network scans an image with small filters that detect patterns (edges, textures, shapes), building up from simple to complex.',
 'Rosa inspects a tray of pastries with a small magnifying window, sliding it across to check each patch for burnt edges.',
 'The classic approach to images before transformers.',
 'The classic approach to images before transformers.',
 'Still efficient for many vision tasks.')
G['bagging'] = ('Bagging, leaves, splits and Gini', ['bagging', 'bootstrap aggregat\\w*', 'out-of-bag', 'leaf(?:-wise)?', 'leaves', '\\bGini\\b', 'information gain', 'num_leaves'], 'Models and learning',
 'Inside tree models: each split asks one yes/no question; a leaf is the final answer at the end of a branch. Gini and information gain measure how well a split separates the cases. Bagging trains each tree on a random resample of the data, which is how a random forest is built.',
 "Each of Rosa's 100 staff builds their flowchart from a different random week of sales (bagging); the best first question turns out to be 'is it the weekend?' because it separates busy and quiet days most cleanly (Gini).",
 'How the main scoring models are built.',
 'How the main scoring models are built.',
 'Explains how trees learn and how to stop them overfitting.')
G['shap'] = ('Feature importance and SHAP', ['SHAP', 'feature importances?'], 'Models and learning',
 "Ways to explain which inputs drive a model's predictions, overall and for each individual case. SHAP splits each prediction into contributions from each feature.",
 "Rosa asks why Saturday's forecast was 300 loaves: +80 for the weekend, +40 for sunshine, −20 for the school holidays. Those contributions are what SHAP computes.",
 'Lets investigators or the risk desk see why a case was flagged.',
 'Lets investigators or the risk desk see why a case was flagged.',
 'Explanations build trust and catch models that rely on the wrong things.')
G['fairness'] = ('Fairness and proxy features', ['fairness', '\\bproxy\\b(?! reward)', 'proxy features?'], 'Models and learning',
 "Fairness means a model doesn't treat groups of people unjustly. A proxy feature is an input that stands in for a protected trait, such as a postcode standing in for ethnicity.",
 'Rosa decides who gets free delivery by postcode, not realising it effectively excludes one community. The postcode is a proxy.',
 'Claim decisions must be checked for unfair outcomes by group.',
 'Where models affect clients, outcomes must be checked by group; in trading, best execution and fair allocation play this role.',
 'Unfair models cause harm and regulatory action, even when no one intended it.')
G['smote'] = ('Oversampling (SMOTE), class weights and focal loss', ['SMOTE', 'oversampl\\w*', 'class[_ ]weights?', 'focal loss', 'scale_pos_weight', 'weighted (?:binary )?cross-entropy'], 'Models and learning',
 'Ways to stop a model ignoring rare cases: create extra synthetic rare examples (SMOTE), give rare cases more weight in training (class weights), or focus training on the hard cases (focal loss).',
 'Rosa only gets one gluten-free request a week, so she makes sure her new assistant practises those requests extra often.',
 'Rare fraud or sharp-fall cases are given extra weight in training.',
 'Rare fraud or sharp-fall cases are given extra weight in training.',
 'Helps the model learn rare events, but distorts probabilities, which then need recalibrating.')
G['doubledescent'] = ('Double descent', ['double descent', 'interpolation point'], 'Models and learning',
 "A surprising pattern in very large models: as they grow past the point of perfectly fitting the training data, test error can start falling again, breaking the usual 'too complex means overfitting' rule.",
 "Rosa's nephew's rules first get worse as they get more detailed, then, with enough data and detail, unexpectedly better again.",
 'An interview talking point rather than something used in the build.',
 'An interview talking point rather than something used in the build.',
 "Shows the classic bias–variance picture isn't universal for huge models.")
G['preprocessing'] = ('Scaling, normalising, encoding and imputation', ['standardis(?:e|ed|ation|ing)', 'normalis(?:e|ed|ation|ing)', 'scal(?:e|ed|ing) (?:first|features)', 'unscaled', 'one-hot', 'categoricals?', 'imput(?:e|ed|ation)', 'cardinality'], 'Data and testing',
 "Preparing data before modelling. Scaling or standardising puts numbers on comparable scales; encoding turns categories (like 'sector') into numbers; imputation fills in missing values sensibly.",
 "Rosa's ingredients come in grams, cups and pinches; she converts them all to grams before comparing recipes (scaling). For a missing quantity, she uses the usual amount and notes that it was missing (imputation).",
 'Applied to every dataset before training, using statistics from the training data only.',
 'Applied to every dataset before training, using statistics from the training data only.',
 'Wrong preparation can quietly break models or leak information.')
G['mdp'] = ('States, actions, value function, Bellman equation, Q-learning', ['Bellman(?: equation| target)?', 'Q-learning', 'value functions?', 'value iteration', 'epsilon-greedy', 'Markov', '\\bMDP\\b', 'discount(?:ed|ing| factor)?'], 'Models and learning',
 "The building blocks of reinforcement learning. A state is the situation; an action is a choice; the value function estimates the total future reward from a state. The Bellman equation says a state's value is today's reward plus the (discounted) value of where you end up. Q-learning learns these values by trial and error; epsilon-greedy means usually picking the best-known action but sometimes exploring.",
 "Rosa learns which daily special pays off. 'Value' isn't just today's sales but whether customers come back. Most days she uses the best-known special; one day in ten she tries something new, just in case (epsilon-greedy). Future benefits count a little less than today's (discount).",
 'Learning the long-run value of paying, querying or referring a claim.',
 'Learning the long-run cost of selling now versus later.',
 'The core logic of learning from consequences.')
G['exploration'] = ('Exploration, propensity and inverse propensity weighting', ['exploration', 'propensit(?:y|ies)', 'inverse propensity', '\\bIPS\\b', 'selective labels', 'off-policy'], 'Models and learning',
 "If a system only ever acts on its own choices, it never learns what would have happened otherwise. Exploration deliberately tries other options sometimes. Propensity is the probability the system chose an action; weighting outcomes by its inverse corrects for the system's own bias.",
 'Rosa only ever offers free samples to people who look hungry, so she never learns whether others would have bought. She starts offering samples to a random 1 in 20 as well, and gives those results extra weight when judging.',
 'A random sample of claims is checked whatever the score.',
 'A random sample of activity is reviewed whatever the score.',
 "Without it, a system's measured performance becomes self-flattering.")
G['rlhf'] = ('RLHF, reward model, PPO, DPO and GRPO', ['\\bRLHF\\b', 'reward models?', '\\bPPO\\b', '\\bDPO\\b', '\\bGRPO\\b', 'verifiable[- ]rewards?', 'preference (?:alignment|data|training)'], 'Language AI',
 'Ways of teaching a language model preferred behaviour after its first training. RLHF: people compare pairs of answers, a reward model learns their preferences, and the language model is trained (often with PPO) to score well. DPO learns directly from the comparisons, more cheaply. GRPO and verifiable rewards train on tasks where answers can be automatically checked, like maths.',
 "Customers taste two versions of a croissant and say which they prefer. Rosa either trains a 'taste judge' on those votes and bakes to please the judge (RLHF), or adjusts her recipe directly from the votes (DPO). For a sum like 'how many in a dozen', she just checks the answer (verifiable reward).",
 'How general AI assistants learn to be helpful and polite.',
 'How general AI assistants learn to be helpful and polite.',
 'Explains both why assistants behave as they do and how they can be pushed into odd habits.')
G['kl'] = ('KL divergence (KL penalty)', ['\\bKL\\b(?: divergence| penalty)?', 'Kullback'], 'Maths and statistics',
 'A measure of how different two probability distributions are. In post-training, a KL penalty stops the model drifting too far from its original behaviour while learning preferences.',
 'Rosa lets her new pastry chef adjust the house croissant to customer feedback, but not so much it stops being recognisably the house croissant.',
 "Used when tuning an assistant to the company's preferences.",
 "Used when tuning an assistant to the company's preferences.",
 'Prevents the model forgetting its general skills or becoming strange.')
G['rewardhack'] = ('Reward hacking and sycophancy', ['reward hacking', 'sycophan(?:cy|tic)', 'gam(?:e|es|ing) the reward'], 'Language AI',
 'Reward hacking: a system finds a loophole that scores well without doing what was intended. Sycophancy: an assistant learns to agree with users because agreement got rewarded.',
 "Rosa pays her nephew per tray of cookies baked. He starts baking tiny cookies. When she asks customers 'did you enjoy that?', they say yes to be polite, so her assistant learns flattery works.",
 'Answers getting longer and longer is a classic sign of reward hacking.',
 'Answers getting longer and longer is a classic sign of reward hacking.',
 'Rewards must measure what you really want, and be checked for loopholes.')
G['instructiontuning'] = ('Instruction tuning', ['instruction[- ]tun(?:ed|ing)', 'visual instruction'], 'Language AI',
 'Fine-tuning a model on examples of instructions and good responses, so it follows requests instead of just continuing text.',
 "A trained baker who only bakes what he feels like is taught, through many examples, to take customer orders and make exactly what's asked.",
 'Why modern assistants answer questions rather than rambling.',
 'Why modern assistants answer questions rather than rambling.',
 "It's the step that turns a text predictor into an assistant.")
G['langgraph'] = ('LangChain, LangGraph and LCEL', ['LangGraph', 'LangChain', '\\bLCEL\\b'], 'Tools and frameworks',
 'Popular open-source toolkits for building AI applications. LangChain links prompts, models and tools together (LCEL is its shorthand for chaining steps). LangGraph builds agents as explicit flowcharts with saved state, pauses and resumes.',
 "LangChain is Rosa's set of standard kitchen tools; LangGraph is her written workflow on the wall, with a 'wait here for Rosa's signature' box that the whole team must respect.",
 "The course's agent is built with LangGraph so it can pause for human approval.",
 "The course's agent is built with LangGraph so it can pause for human approval.",
 'Frameworks speed up building, but change fast; the underlying ideas matter more.')
G['otherframeworks'] = ('CrewAI, AutoGen and Temporal', ['CrewAI', 'AutoGen', '\\bTemporal\\b'], 'Tools and frameworks',
 'Alternatives considered for the agent. CrewAI and AutoGen coordinate several AI agents with more autonomy. Temporal is a general tool for long-running, reliable workflows, without AI-specific features.',
 'CrewAI is a team of bakers deciding among themselves what to bake; Temporal is a rock-solid order-tracking system that never loses a ticket but knows nothing about baking.',
 'Rejected for a regulated process because they give the AI more freedom, or need more building.',
 'Rejected for a regulated process because they give the AI more freedom, or need more building.',
 'Knowing the alternatives is what makes a tool choice defensible.')
G['react'] = ('ReAct, function calling and structured output', ['ReAct', 'function calling', 'structured outputs?', 'tool use'], 'Language AI',
 "Ways an AI uses tools. Function calling: the model outputs a precise request to run a named tool with arguments. ReAct: the model alternates reasoning ('I need the policy') and acting (calling a tool). Structured output: the answer is forced into a fixed format like a form, so code can read it.",
 "Rosa's assistant thinks 'I need to check flour stock', fills in the stock-check form exactly, reads the result, then decides the next step. His final report is always on the same printed form.",
 'The agent calls search, scoring and database tools this way.',
 'The agent calls search, scoring and database tools this way.',
 'Makes AI output usable by other software, safely.')
G['mcp'] = ('MCP and A2A', ['\\bMCP\\b', '\\bA2A\\b', 'Model Context Protocol'], 'Tools and frameworks',
 'Two emerging standards. MCP (Model Context Protocol) is a standard way for AI agents to connect to tools and data. A2A (agent-to-agent) is a standard way for separate agents to find each other and hand over tasks.',
 'MCP is a standard plug on every kitchen appliance so any assistant can use any oven. A2A is a standard order form bakeries use to pass jobs to each other.',
 'Lets the fund or insurer plug new tools into the assistant without custom wiring.',
 'Lets the fund or insurer plug new tools into the assistant without custom wiring.',
 'Standards reduce integration work and lock-in.')
G['contexteng'] = ('Context engineering and harness', ['context engineering', '\\bharness\\b'], 'Language AI',
 "Context engineering is deciding exactly what goes into the AI's input at each step: instructions, retrieved documents, tool results, memory. The harness is all the surrounding code that manages this, plus tools, permissions, retries and logging.",
 "Before each order, Rosa decides which notes to put in front of her assistant: today's specials, this customer's usual, the allergy folder. Too few and he guesses; too many and he's overwhelmed.",
 'Most agent failures are caused by the wrong context, not the model.',
 'Most agent failures are caused by the wrong context, not the model.',
 'This is increasingly where reliability is won.')
G['taint'] = ('Taint tracking, CaMeL and least privilege', ['taint(?:ed)?(?: tracking)?', 'CaMeL', 'least privilege', 'dual-LLM', 'quarantined model', 'allowlist(?:ed)?'], 'Language AI',
 "Defences against prompt injection. Taint tracking labels every piece of data with where it came from; data from untrusted documents is 'tainted' and can't drive sensitive actions. CaMeL (a design from Google DeepMind) keeps a planner that never reads untrusted text. Least privilege gives the AI only the permissions it needs; an allowlist names the only destinations allowed.",
 "Any note that arrives in the suggestion box is stamped 'from outside'. Rosa's assistant may read it, but can never act on an instruction that carries that stamp, and he only has keys to the rooms he needs.",
 'Stops a planted document from triggering a payment or an order.',
 'Stops a planted document from triggering a payment or an order.',
 'Defence in depth: each layer catches what the others miss.')
G['redteam'] = ('Red-teaming and jailbreaks', ['red[- ]team(?:ing|s)?', 'jailbreaks?', '\\bOWASP\\b'], 'Language AI',
 'Red-teaming is deliberately attacking your own system to find weaknesses. A jailbreak is a trick that gets an AI to break its rules. OWASP publishes the standard list of top security risks for AI applications.',
 'Rosa asks a friend to try every trick to get free cake from her new assistant, so she can fix the gaps before real customers find them.',
 'Run before each release of the assistant.',
 'Run before each release of the assistant.',
 'Attackers will test the system anyway; better to find the holes first.')
G['gpu'] = ('GPU and CPU', ['\\bGPUs?\\b', '\\bCPUs?\\b', '\\bTPUs?\\b'], 'Engineering and infrastructure',
 "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models.",
 'A CPU is Rosa herself, able to do any job but one at a time. A GPU is a room of 1,000 apprentices who can each only crimp pastry, but crimp 1,000 at once.',
 'Large language models run on GPUs; the tree-based scoring models run happily on CPUs.',
 'Large language models run on GPUs; the tree-based scoring models run happily on CPUs.',
 'GPUs are expensive, so using them only where needed saves money.')
G['threads'] = ('Threads, processes and the GIL', ['\\bthreads?\\b', '\\bprocesses\\b', '\\bGIL\\b', 'multiprocessing', 'race conditions?', 'event[- ]loop'], 'Engineering and infrastructure',
 'Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async.',
 'Threads are several staff sharing one kitchen and one recipe book; if two grab the same bowl, chaos (a race condition). Processes are separate kitchens, each with its own equipment. The GIL is a rule that only one person may use the recipe book at a time.',
 'The overnight job uses async for network calls and processes for heavy document parsing.',
 'The overnight job uses async for network calls and processes for heavy document parsing.',
 'Choosing the right one can turn hours into minutes.')
G['streaming'] = ('Kafka, change-data-capture and Parquet', ['Kafka', 'change-data-capture', '\\bCDC\\b', 'Parquet', 'data lake', '\\blake\\b'], 'Engineering and infrastructure',
 "Data plumbing. Change-data-capture copies every change from a live database as it happens. Kafka is a system for streaming such events between systems. Parquet is an efficient file format for storing large tables for analysis, often in a 'data lake'.",
 'Every sale at the till is copied instantly to the back office (change-data-capture), carried along a conveyor belt (Kafka) and filed in neat, compact archive boxes (Parquet) for monthly analysis.',
 'Moves events and outcomes into the store the models train on.',
 'Moves events and outcomes into the store the models train on.',
 'Good plumbing keeps training data fresh and consistent.')
G['featurestore'] = ('Feature store and training-serving skew', ['feature stores?', 'training-serving skew', 'online/offline', 'online (?:and|versus) offline features?'], 'Engineering and infrastructure',
 'A feature store computes and stores model inputs once, so training and the live system use exactly the same values. Training-serving skew is when they differ, so the live model sees different inputs from what it learned on.',
 "Rosa writes one master recipe for the dough and both the practice kitchen and the shop use it. Before that, the shop used 'a pinch' of salt while the practice kitchen weighed it: same recipe name, different bread.",
 'The deploy chapter checks that live and training features match.',
 'The deploy chapter checks that live and training features match.',
 'Skew is a common, hard-to-spot cause of models underperforming.')
G['k8s'] = ('Kubernetes, autoscaling and replicas', ['Kubernetes', '\\bk8s\\b', 'autoscal\\w*', 'replicas?', 'load balancers?', 'warm capacity', 'cold start'], 'Engineering and infrastructure',
 'Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up.',
 'On busy days Rosa calls in extra staff (autoscaling); a manager at the door sends each customer to the shortest queue (load balancer). New staff need ten minutes to get their aprons on (cold start), so she calls them before the rush, not during it.',
 'Extra copies of the claims service are added for month-end.',
 'Extra copies of the risk service are ready before the market opens.',
 'Lets the system handle peaks without paying for peak capacity all day.')
G['webstack'] = ('FastAPI, Pydantic, uvicorn, schema and JSON', ['Pydantic', 'uvicorn', '\\bschemas?\\b', '\\bJSON\\b', '\\bHTTP\\b', 'endpoints?'], 'Engineering and infrastructure',
 "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.",
 "Rosa's order form (the schema) has fixed boxes: item, quantity (a number), collection time. Orders that don't fit the form are sent back before they reach the kitchen.",
 'The scoring service rejects malformed requests before they reach the model.',
 'The scoring service rejects malformed requests before they reach the model.',
 'Strict inputs prevent a whole class of silent errors.')
G['cicd'] = ('CI/CD, tests and regression suites', ['(?-i:CI)(?:/CD)?\\b', '(?-i:CD)\\b', 'pytest', 'regression (?:suites?|tests?)', 'smoke tests?', 'unit tests?'], 'Engineering and infrastructure',
 'CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.',
 "Before any recipe change goes on the menu, Rosa's kitchen bakes a test batch and checks it against the reference loaf automatically. If it fails, the change doesn't go live.",
 "Every change to the course's code runs all 50 example scripts automatically on GitHub.",
 "Every change to the course's code runs all 50 example scripts automatically on GitHub.",
 'Catches mistakes before customers do.')
G['observability'] = ('Observability, tracing, SLO and error budget', ['observability', 'tracing', 'OpenTelemetry', '\\bSLOs?\\b', '\\bSLAs?\\b', 'error[- ]budget', 'latency budget'], 'Engineering and infrastructure',
 "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it.",
 "Rosa follows one order from till to oven to bag and times each step (tracing). Her promise is '99% of orders ready in 5 minutes' (SLO); if she's already missed it often this month, she pauses risky menu changes (error budget).",
 'Each request is traced so slow steps can be found.',
 'Each request is traced so slow steps can be found.',
 "You can't fix what you can't see.")
G['rollback'] = ('Rollback, blue-green and canary releases', ['roll(?:back|s back| back)', 'blue-green'], 'Engineering and infrastructure',
 'Safe ways to release changes. A canary sends a small share of traffic to the new version first. Blue-green keeps the old version running alongside so traffic can switch back instantly. A rollback returns to the previous version.',
 'Rosa offers the new recipe at one counter only (canary); the old recipe is still in the other oven (blue-green), so if customers complain, she switches back at once (rollback).',
 'A new model gets 5% of traffic first, with automatic rollback if results worsen.',
 'A new model gets 5% of traffic first, with automatic rollback if results worsen.',
 'Mistakes affect few people and are reversed quickly.')
G['deadletter'] = ('Dead-letter queue, outbox, lease and heartbeat', ['dead-letter(?: queues?)?', 'outbox', '\\bsaga\\b', '\\bleases?\\b', 'heartbeats?', 'poison'], 'Engineering and infrastructure',
 "Patterns for reliable background work. An outbox records an action in the same step as the change it belongs to, so it's never lost. A lease or heartbeat lets other workers take over a job if its worker dies. A dead-letter queue holds jobs that keep failing, for a person to inspect.",
 "Orders that can't be fulfilled after three tries go into a 'problem orders' tray for Rosa (dead-letter). Each baker signals 'still working on it' every few minutes; if one goes silent, someone else picks up their order (heartbeat).",
 'Used in the design for 100,000 concurrent workflows.',
 'Used in the design for 100,000 concurrent workflows.',
 'Keeps work from being lost or done twice when things fail.')
G['littleslaw'] = ("Little's law and utilisation", ["Little's law", 'utilisation', 'ρ'], 'Engineering and infrastructure',
 "Little's law: the number of people waiting equals the arrival rate multiplied by how long each waits. Utilisation is how busy a server is. As utilisation approaches 100%, queues grow explosively.",
 'If 2 customers arrive a minute and each waits 5 minutes, there are on average 10 in the shop. If Rosa is busy 95% of the time, the slightest rush creates a long queue; at 70%, she absorbs it.',
 'Why services are run at about 70% utilisation, with spare capacity for peaks.',
 'Why services are run at about 70% utilisation, with spare capacity for peaks.',
 "Explains why 'just a bit busier' can make waits much longer.")
G['hashing'] = ('Hashing', ['\\bhash(?:es|ed|ing)?\\b', 'md5', 'checksums?'], 'Engineering and infrastructure',
 'A hash function turns any data into a short fixed code; the same input always gives the same code, and any change gives a different one. Used for consistent splits and to fingerprint datasets.',
 'Rosa labels each customer by the last two digits of a code made from their name, so the same customer always ends up in the same group, every week, without her keeping a list.',
 'Hashing the customer or ticker decides the train/test split identically on every machine.',
 'Hashing the customer or ticker decides the train/test split identically on every machine.',
 'A simple way to make results reproducible and data verifiable.')
G['dsa'] = ('Heap, hash map, LRU cache, union-find and Big-O', ['\\bheaps?\\b', 'hash maps?', '\\bLRU\\b', 'union-find', 'Big-O', '\\bO\\(n(?: log n)?\\)', 'linked lists?', 'sliding window', 'order books?'], 'Engineering and infrastructure',
 'Standard data structures. A hash map finds an item by key instantly. A heap keeps the largest (or smallest) item on top. An LRU cache keeps recently used items and drops the oldest. Union-find groups connected items. Big-O describes how running time grows with the size of the input.',
 "Rosa's labelled pigeonholes (hash map), her pile of orders with the most urgent always on top (heap), the counter that holds only the eight most recently ordered cakes (LRU), and her map of which regulars know each other (union-find).",
 'Union-find groups claims linked by shared details.',
 'An order book keeps buy and sell orders at each price; union-find groups linked accounts.',
 'The right structure turns slow code into fast code.')
G['sketch'] = ('Reservoir sampling, Count-Min and Misra–Gries', ['reservoir sampling', 'Count-Min(?: sketch)?', 'Misra(?:–|-)Gries', 'sketch-based'], 'Engineering and infrastructure',
 'Techniques for data too large to keep. Reservoir sampling keeps a fair random sample from an endless stream. Count-Min and Misra–Gries estimate counts and most frequent items using little memory.',
 "Rosa can't keep every receipt, so she keeps a fair random handful as they come in, and a rough tally of the top sellers that's never off by much.",
 'Approximate top-k over huge streams of events.',
 'Approximate top-k over huge streams of events.',
 'Trades a little accuracy for big savings in memory.')
G['pii'] = ('PII, ACLs, data residency and audit trail', ['\\bPII\\b', '\\bACLs?\\b', 'data residency', 'audit trails?', 'right to erasure', 'right-to-be-forgotten', 'encryption'], 'Engineering and infrastructure',
 'Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when.',
 "Customer phone numbers stay in Rosa's locked book (PII); only she and the manager have keys (ACL); the book never leaves the shop (residency); and every time it's opened, it's logged (audit trail).",
 'Every question, source and answer is logged; access rights are applied before search.',
 'Every question, source and answer is logged; access rights are applied before search.',
 'Required by law and regulators, and essential for trust.')
G['sandbox'] = ('Sandbox and kill switch', ['sandbox(?:ed)?', 'kill switch'], 'Engineering and infrastructure',
 'A sandbox is an isolated environment where code or an agent can run without touching real systems. A kill switch stops a running system immediately.',
 "New apprentices practise in the training kitchen, not on customers' orders (sandbox), and there's a big red button that cuts power to every oven (kill switch).",
 'Agents are tested in a sandbox before they touch live systems.',
 'Agents are tested in a sandbox before they touch live systems.',
 'Limits the damage while something is untested or misbehaving.')
G['vwap'] = ('VWAP, TWAP and Almgren–Chriss', ['\\bVWAP\\b', '\\bTWAP\\b', 'Almgren(?:–|-)Chriss'], 'The business',
 "Standard ways to execute a large trade over time. TWAP spreads it evenly over time; VWAP follows the market's normal trading volume through the day. Almgren–Chriss is the classic mathematical model of the trade-off between market impact and the risk of waiting.",
 "To sell 500 surplus loaves, Rosa can sell 50 an hour (TWAP), or more at lunchtime when most people shop (VWAP). Almgren–Chriss is the formula for how fast to sell given how much she fears they'll go stale.",
 '',
 'The reinforcement-learning chapter compares its learned schedule against an even, TWAP-style schedule.',
 'The yardsticks any execution method must beat.')
G['factor'] = ('Factors, alpha and beta', ['\\bfactors?\\b(?= (?:model|regression|exposures?))', 'market factor', '\\balpha\\b', '\\bbeta\\b'], 'The business',
 "Factors are broad drivers of returns, such as the overall market, a sector or a style like 'cheap stocks'. Beta is how strongly a stock moves with the market. Alpha is the return left over that the factors don't explain.",
 "On sunny days all the stalls at the market sell more (the market factor). Rosa's bakery sells especially more (high beta). What she sells beyond what the weather explains is her alpha: her skill.",
 '',
 "A factor regression shows how much of a holding's return is just the market moving.",
 'Separates skill from simply riding the market.')
G['msci'] = ('Long/short, multi-strategy and portfolio manager (PM)', ['long/short', 'multi-strategy', '\\bPMs?\\b', 'portfolio managers?', '\\bpods?\\b'], 'The business',
 'A long/short fund buys some stocks (long) and bets against others (short). A multi-strategy fund runs many independent teams (pods), each led by a portfolio manager (PM), sharing one risk desk.',
 'One market building houses many independent stalls, each run by its own owner, but sharing one manager who makes sure no single stall can sink the whole market.',
 '',
 'Optional Stopping has about twenty pods, each with its own PM.',
 'Explains who uses the system and why risk is managed centrally.')
G['earnings'] = ('Results announcement, 10-K and broker research', ['earnings(?: calls?| season| events?| announcements?)?', '\\b10-?Ks?\\b', 'results calls?', 'broker research'], 'The business',
 "Listed companies report results every quarter, usually with a call where management answers analysts' questions. A 10-K is a US company's detailed annual report. Broker research is analysis written by banks about companies.",
 "Rosa's supplier publishes its accounts every three months and its owner explains them at a public meeting; how confidently he answers questions says as much as the numbers.",
 '',
 'Most sharp falls happen right after results announcements; the transcripts and 10-Ks are core reading for the assistant.',
 'The main moments and documents that move prices.')

import re, html as _h
GROUPS = ["Data and testing", "Models and learning", "Maths and statistics", "Language AI", "Tools and frameworks", "Running it in production", "Engineering and infrastructure", "The business"]
ORG = {"ins": "At Bernoulli Re", "hf": "At Optional Stopping"}
SKIP = {"pre", "code", "script", "style", "svg", "a", "h1", "h2", "h3", "h4", "summary", "button", "label", "text", "title", "th", "select", "option", "aside"}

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
