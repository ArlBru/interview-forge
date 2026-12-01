# Interview Forge · The Trade-off Course

**One system, every question they'll ask.** An AI/ML engineering interview course told as a single story: you join *Bernoulli Re*, a fictional specialty reinsurer, as its first AI engineer, and build one system end to end. Every interview question shows up at the moment it would in the real build.

> 🌐 **Read the interactive course:** [arlbru.github.io/interview-forge](https://arlbru.github.io/interview-forge/) (served from [`docs/index.html`](docs/index.html))
> 📖 **Read it here on GitHub:** start at the [Prelude](chapters/00-prelude.md)
> 📈 **Same course, different business:** the [hedge-fund edition](https://github.com/ArlBru/interview-forge-hedge-fund) retells it inside a fictional multi-strategy hedge fund
> 📖 **New to the vocabulary?** Start with [the words, explained](chapters/glossary.md)
> 🗺️ **Find your question:** [question map](questions/README.md) (124 interview questions → chapters)

From [A(rl)I-math](#credits), taught by **Arli Bru**: the mathematics of ML through history, philosophy, art and code.

---

## What's inside

Each chapter follows the same shape:

| Part | What it gives you |
|---|---|
| 📖 **The glossary** | Every technical term and named technique in the course (latency, token, embedding, drift, Flamingo-style fusion, KV cache, SHAP and well over a hundred more) in plain English, each with a story from Rosa's corner bakery (a story within the story), an example from the course's business, and links to every chapter where it appears ([`chapters/glossary.md`](chapters/glossary.md)). In the chapters, each term links to its entry |
| 🏛️ **The muse** | A story from myth, philosophy, literature or art history, with an original chalk drawing ([`art/`](art)), so the idea has something to hang on to |
| 💡 **In plain words** | Before every technical section, a step-by-step explanation for someone with no technical background: what the section is saying, each formula read aloud in words, and an everyday example. The technical text follows, for the interview |
| ∑ **The maths** | The equations that matter, explained in plain words |
| 🐍 **The code** | Python that runs, with its real output ([`code/`](code)) |
| ⚖️ **The trade-off card** | *Why this · Where it breaks · How you'd know it's getting worse*, the three things strong candidates always explain |
| 🎤 **Say it in the room** | A 60–90 second spoken answer: definition → how and why → trade-off |
| ❓ **Follow-ups** | The questions interviewers ask next |

The [interactive site](docs/index.html) adds 9 live figures (bias–variance, loss gradients, precision–recall, McNemar, attention with tied weights, PCA, Top-K, value iteration, batching), a searchable design casebook, a flashcard deck with quiz mode, and "I can teach this back" progress tracking.

## The claims problem, and where each chapter fits

Bernoulli Re receives about forty thousand claims a year. Roughly one in seventy involves overpayment, a mistake or fraud, and its investigations team can only review 200 claims a month. The course builds a system that picks the right claims for that team, reads the policy documents and reports for them, and keeps a person in charge of the big decisions. Every chapter opens with a **📁 case file** in plain English: the business problem, what the chapter builds, what goes in and comes out, why it matters to Bernoulli Re, and the update an AI engineer would give their tech lead, in plain language.

| Stage | What happens, in plain English | Chapters |
|---|---|---|
| **Notify** | A claim is reported | [Prelude](chapters/00-prelude.md) choose the right technique<br>[Ch. 1](chapters/01-pipeline.md) trusted, repeatable data |
| **Triage** | Decide which claims need a closer look | [Ch. 2](chapters/02-bias.md) works on new claims<br>[Ch. 3](chapters/03-loss.md) learn from costly mistakes<br>[Ch. 4](chapters/04-classical.md) cost estimates and lookalikes<br>[Ch. 5](chapters/05-trees.md) the claim-scoring model<br>[Ch. 6](chapters/06-imbalance.md) flag what the team can review<br>[Ch. 7](chapters/07-experiments.md) prove it before switching<br>[Ch. 8](chapters/08-fraud.md) keep up with organised fraud |
| **Read** | Understand the policy, the reports and the photos | [Ch. 9](chapters/09-transformers.md) read the adjusters' notes<br>[Ch. 10](chapters/10-bert.md) right tool for each text job<br>[Ch. 11](chapters/11-llm.md) predictable cost and answers<br>[Ch. 12](chapters/12-rag.md) Answers with references<br>[Ch. 13](chapters/13-pdfs.md) read pdfs correctly<br>[Ch. 14](chapters/14-multimodal.md) check the damage photos<br>[Ch. 15](chapters/15-chunking.md) searchable policy clauses<br>[Ch. 16](chapters/16-embeddings.md) secure document search<br>[Ch. 17](chapters/17-topk.md) right amount of evidence |
| **Investigate** | Gather evidence on the suspicious claims | [Ch. 18](chapters/18-search.md) similar past claims<br>[Ch. 19](chapters/19-docintel.md) facts traceable to source<br>[Ch. 20](chapters/20-guardrails.md) block tampered documents<br>[Ch. 21](chapters/21-degradation.md) keep answers accurate |
| **Decide & act** | Pay, ask for more information or refer, with a person approving the big decisions | [Ch. 22](chapters/22-rl.md) pay, query or refer<br>[Ch. 23](chapters/23-posttraining.md) follow company procedure<br>[Ch. 24](chapters/24-agents.md) Assistant with human approval<br>[Ch. 25](chapters/25-memory.md) remember the conversation |
| **Run & improve** | Keep the system reliable, secure and affordable once it is live | [Ch. 26](chapters/26-production.md) fast and affordable at peak<br>[Ch. 27](chapters/27-deploy.md) launch and monitor<br>[Ch. 28](chapters/28-resilience.md) survive provider outages<br>[Ch. 29](chapters/29-concurrency.md) overnight work done on time |

Part V (Chapters 30–33) and the finale turn the finished system into interview practice and your project story.

## Interview loops covered

AI engineering (general) · a core-18 list of common questions (Python, statistics, ML, deep learning, GenAI, MLOps) · PwC AI Engineer · Wipro AI Engineer · Accenture GenAI Engineer · Accenture AI/ML Engineer · Bain AI/ML Engineer · Apple Senior AI/ML Engineer · the Stripe Transaction Risk MLE role (implied questions) · the [AIMLInterviews](https://github.com/alirezadir/AIMLInterviews) and [Agentic-AI-Systems](https://github.com/alirezadir/Agentic-AI-Systems) study guides · a 19-topic AI engineering study map.

## Chapters

| # | Chapter | Questions tagged | Code |
|---|---|---|---|
| | **Prelude** | | |
| Prelude | [Before the first model: the map of machine learning](chapters/00-prelude.md) | 4 | [`code/00-prelude`](code/00-prelude) |
| | **I · The triage model** | | |
| 1 | [Same notebook, two analysts, two different answers](chapters/01-pipeline.md) | 1 | [`code/01-pipeline`](code/01-pipeline) |
| 2 | [The model that aced the past and failed the future](chapters/02-bias.md) | 2 | [`code/02-bias`](code/02-bias) |
| 3 | [Why the confidently wrong model stopped learning](chapters/03-loss.md) | 1 | [`code/03-loss`](code/03-loss) |
| 4 | [The classical toolkit: regression, SVM, KNN and PCA](chapters/04-classical.md) | 3 | [`code/04-classical`](code/04-classical) |
| 5 | [Three forests walk into a claims table](chapters/05-trees.md) | 2 | [`code/05-trees`](code/05-trees) |
| 6 | [98.5% accurate, and it caught nobody](chapters/06-imbalance.md) | 4 | [`code/06-imbalance`](code/06-imbalance) |
| 7 | [Is the new model better, or just luckier?](chapters/07-experiments.md) | 1 | [`code/07-experiments`](code/07-experiments) |
| 8 | [Fraud that fights back: adversaries, late labels and graphs](chapters/08-fraud.md) | 3 | [`code/08-fraud`](code/08-fraud) |
| | **II · The documents** | | |
| 9 | [Reading the adjusters' notes: attention, and the matrices that must not match](chapters/09-transformers.md) | 4 | [`code/09-transformers`](code/09-transformers) |
| 10 | [BERT, GPT and the three ways to teach a model something](chapters/10-bert.md) | 4 | [`code/10-bert`](code/10-bert) |
| 11 | [Inside a modern LLM: tokens, caches, experts and the temperature dial](chapters/11-llm.md) | 1 | [`code/11-llm`](code/11-llm) |
| 12 | [RAG end to end: the open-book exam](chapters/12-rag.md) | 5 | [`code/12-rag`](code/12-rag) |
| 13 | [Messy PDFs: tables that cross pages and headers that lie](chapters/13-pdfs.md) | 1 | [`code/13-pdfs`](code/13-pdfs) |
| 14 | [Seeing the damage: multimodal models](chapters/14-multimodal.md) | 1 | [`code/14-multimodal`](code/14-multimodal) |
| 15 | [Chunking and embedding: where most RAG quality is won](chapters/15-chunking.md) | 7 | [`code/15-chunking`](code/15-chunking) |
| 16 | [Choosing the embedding model and the vector database](chapters/16-embeddings.md) | 2 | – |
| 17 | [Top-K: the dial between missing it and drowning in it](chapters/17-topk.md) | 2 | [`code/17-topk`](code/17-topk) |
| 18 | ["Show me claims like this one": search and recommendation at scale](chapters/18-search.md) | 1 | [`code/18-search`](code/18-search) |
| 19 | [A document intelligence system that cites its sources](chapters/19-docintel.md) | 5 | [`code/19-docintel`](code/19-docintel) |
| 20 | [The PDF that told the AI to approve the claim](chapters/20-guardrails.md) | 5 | [`code/20-guardrails`](code/20-guardrails) |
| 21 | [It worked last month: evaluating and debugging a RAG system](chapters/21-degradation.md) | 6 | [`code/21-degradation`](code/21-degradation) |
| | **III · Decisions and agents** | | |
| 22 | [Learning which claims to investigate: reinforcement learning](chapters/22-rl.md) | 1 | [`code/22-rl`](code/22-rl) |
| 23 | [Post-training: from a text predictor to a helpful assistant](chapters/23-posttraining.md) | 1 | [`code/23-posttraining`](code/23-posttraining) |
| 24 | [An agent that knows when to stop and ask](chapters/24-agents.md) | 5 | [`code/24-agents`](code/24-agents) |
| 25 | [Conversational memory: an assistant that remembers what matters](chapters/25-memory.md) | 2 | [`code/25-memory`](code/25-memory) |
| | **IV · Shipping** | | |
| 26 | [Fast, small and ready for month-end](chapters/26-production.md) | 4 | [`code/26-production`](code/26-production) |
| 27 | [Deploy it, watch it, and the Monday the accuracy fell](chapters/27-deploy.md) | 4 | [`code/27-deploy`](code/27-deploy) |
| 28 | [When the API says 429: retries, latency and token limits](chapters/28-resilience.md) | 1 | [`code/28-resilience`](code/28-resilience) |
| 29 | [Threads, processes or async: what are you waiting for?](chapters/29-concurrency.md) | 1 | [`code/29-concurrency`](code/29-concurrency) |
| 30 | [The whiteboard round: think out loud, then code](chapters/30-dsa.md) | 4 | [`code/30-dsa`](code/30-dsa) |
| | **V · The sprint** | | |
| 31 | [The coding gym: write it cold, test it, explain it](chapters/31-gym.md) | 2 | [`code/31-gym`](code/31-gym) |
| 32 | [The system design casebook: 46 designs, one method](chapters/32-casebook.md) | 3 | – |
| 33 | [The breadth sprint: 48 quick answers](chapters/33-breadth.md) | 3 | – |
| | **Finale** | | |
| Finale | ["Walk me through a project": tell this one](chapters/99-finale.md) | 7 | [`code/99-finale`](code/99-finale) |

## Run the code

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/02-bias/c02_bias_variance.py      # any chapter script runs on its own
pytest -q                                     # runs every script and checks it exits cleanly
```

Every script uses synthetic or generated data, so nothing needs downloading. `code/13-pdfs/c13_pdf.py` takes a PDF path; generate the sample with `python code/_sample/make_pdf.py bordereaux.pdf`.

## Repository layout

```
docs/index.html        the interactive course (GitHub Pages)
chapters/              the course in Markdown, one file per chapter
code/NN-chapter/       runnable Python for each chapter
art/                   the 35 chalk-on-glass muse illustrations (SVG)
questions/             question map: Markdown table + CSV
build/                 sources to regenerate docs/index.html (python build/build.py)
tests/                 pytest smoke tests for every script
```

## Publish the site

Settings → Pages → *Deploy from a branch* → `main` / `docs`. Or use the included workflow in `.github/workflows/pages.yml`. The live site is https://arlbru.github.io/interview-forge/ once Pages is on.

## Credits

- Course, story, illustrations and code: **Arli Bruma**, [A(rl)I-math](https://arlbru.github.io/math-for-ml-course/).
- Interview questions are as reported by candidates in public posts; the companies are not affiliated with this project and the questions may not reflect their current process.
- Topic and problem lists in Part V draw on [AIMLInterviews](https://github.com/alirezadir/AIMLInterviews) and [Agentic-AI-Systems](https://github.com/alirezadir/Agentic-AI-Systems) by Alireza Dirafzoon (MIT licence). Highly recommended.
- Bernoulli Re, its policies, people and data are fictional.

## Licence

Code (`code/`, `tests/`, `build/`): [MIT](LICENSE). Course text and illustrations (`chapters/`, `docs/`, `art/`): [CC BY-NC-SA 4.0](LICENSE-CONTENT.md).
