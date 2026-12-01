[← Chapter 26](26-production.md) · [Contents](../README.md#chapters) · [Chapter 28 →](28-resilience.md)

# Chapter 27 · Deploy it, watch it, and the Monday the accuracy fell

*Asked in: Wipro · Round 1 · Q7 · Wipro · Round 2 · Q4 · Apple · R1 · Q5 · round · Core-18 · Q15 · Core-18 · Q16 · Core-18 · Q17*

> How do you deploy a model with FastAPI and Docker, and [monitor](glossary.md#g-monitoring "Continuously measuring a live system, its inputs and its results, with alerts when something moves outside the normal range.") it in production?

> Your deployed model's [accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") suddenly drops. How do you investigate and fix it?

> How have you containerised an ML project? How would you deploy with Docker and [Kubernetes](glossary.md#g-k8s "Kubernetes runs many copies (replicas) of a service across machines and restarts them if they fail. Autoscaling adds or removes copies as traffic changes. A load balancer shares requests between copies. A cold start is the delay while a new copy starts up.") and handle production inference? (And Apple: a model performs well in training but poorly in production. How do you debug it?)

> How would you deploy a trained model as an [API](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429).")? What is model [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable."), and how would you monitor it?

> **📁 The case file · Chapter 27** · claims stage: **Run & improve**
>
> **The business problem:** Six weeks after launch the model's accuracy fell from 89% to 69%, though nobody had changed it.
>
> **What this chapter builds:** A reliable way to launch the model as a service, with monitoring of the system, the incoming data, the model's results and the business outcomes, and a five-step investigation that traced the fall to an upstream system sending hours instead of days.
>
> **Goes in → comes out:** A trained model → a monitored live service; a sudden accuracy drop → its root cause
>
> **Why it matters to Bernoulli Re:** Problems are spotted and explained quickly, before they turn into bad decisions.
>
> **Next:** Chapter 28: coping with outages of outside services.
>
> **My update for the tech lead, in plain language:** *Accuracy dropped sharply six weeks after launch with no change to the model. Monitoring showed that an upstream system started sending hours instead of days for claims from the online portal, and the drop was limited to the online portal. I fixed the data feed rather than [retraining](glossary.md#g-retrain "Training a model again on more recent data so it keeps up with a changing world."), and added an automatic check on that figure. This is why I want monitoring on the data coming in, not just on the model.*

New words in this chapter, explained in the glossary:[Deployment, container and Docker](glossary.md#g-deploy)[Monitoring and alerts](glossary.md#g-monitoring)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Kubernetes, autoscaling and replicas](glossary.md#g-k8s)[API, service and rate limit](glossary.md#g-api)[Drift](glossary.md#g-drift)[Retraining](glossary.md#g-retrain)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Label (outcome)](glossary.md#g-label)[Queue](glossary.md#g-queue)[GPU and CPU](glossary.md#g-gpu)[Rollback, blue-green and canary releases](glossary.md#g-rollback)[Batching](glossary.md#g-batching)[Throughput](glossary.md#g-throughput)[Attention heads, layers and parameters](glossary.md#g-multihead)[Large language model (LLM)](glossary.md#g-llm)[CI/CD, tests and regression suites](glossary.md#g-cicd)[Fairness and proxy features](glossary.md#g-fairness)[Training, validation and test data](glossary.md#g-split)[Golden set (evaluation set)](glossary.md#g-golden)[Prompt and prompt engineering](glossary.md#g-prompt)[Observability, tracing, SLO and error budget](glossary.md#g-observability)[Latency](glossary.md#g-latency)[A/B test and shadow mode](glossary.md#g-abtest)[Dataset and snapshot](glossary.md#g-dataset)[Chunking](glossary.md#g-chunk)[Token](glossary.md#g-token)[p99 (the slowest 1%)](glossary.md#g-p99)[Feature](glossary.md#g-feature)[Drift tests: PSI and KS test](glossary.md#g-drifttests)[Feature store and training-serving skew](glossary.md#g-featurestore)[Calibration](glossary.md#g-calibration)[ROC-AUC and PR-AUC](glossary.md#g-auc)[Fallback](glossary.md#g-fallback)[Feature importance and SHAP](glossary.md#g-shap)[Threads, processes and the GIL](glossary.md#g-threads)

We shipped the triage model as a FastAPI service in a Docker image. Six weeks later, on a Monday, the weekly accuracy check went from 0.89 to 0.69. Nobody had touched the model. Something upstream had touched the data. The model was innocent, and the monitoring was what proved it.

![The canary in the coal mine](../art/deploy.svg)

> **The muse: The canary in the coal mine.** British coal miners carried canaries underground until 1986. A canary breathes fast and is sensitive to carbon monoxide, so it shows distress long before the gas reaches dangerous levels for people. When the bird stopped singing, the miners walked out.
>
> **The bridge.** Monitoring is your canary: drift tests, flag-rate bands and latency alerts are birds that react before customers do. A canary *deploy* sends 5% of traffic down the shaft first. If the canary falters, you roll back while the other 95% never noticed. The Monday the accuracy fell, the canary was the PSI alert on one feature.

### Deploying: the service

> **💡 In plain words**
>
> How the model becomes a service other systems can call.
>
> **FastAPI** builds the web service and checks every request against a fixed form, so bad input gets a clear error instead of a crash. The model is loaded **once** when the service starts, not for every request. It answers at three addresses: **/predict** for scores, **/health** so the platform knows it's alive and ready, and **/metrics** for monitoring. Every answer includes the model version, and every request is logged with its inputs and output; that log later shows whether data is drifting and lets you match predictions with real outcomes.
>
> **Docker** packages it all into a container: a minimal base, fixed software versions, no administrator rights, a health check, and the model fetched by version number. Then it runs on a platform that adds copies automatically and releases new versions gradually.

- **FastAPI** gives typed request and response [schemas](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.") (Pydantic, so bad input becomes a 422, not a crash), automatic OpenAPI docs, and [async](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") support. Load the model *once* at startup in the lifespan hook, never per request.
- **Endpoints:** `/predict`, `/health` for readiness and liveness probes, `/metrics` for Prometheus. Return the model version with every prediction.
- **Log every prediction** with request ID, inputs, output and model version. That log is the raw material for drift detection and for joining [labels](glossary.md#g-label "The answer we want the model to predict, recorded for past cases: what actually happened.") later.
- **Docker:** a slim base image, pinned dependencies, a non-root user, a healthcheck, and the model pulled from the registry by version. Run behind uvicorn with a few workers, then on Kubernetes, ECS or Azure Container Apps with autoscaling, a load balancer and rolling or canary deploys.

### The code: the service

```python
# A production-shaped model service: typed I/O, load once, health, version, metrics, logs
import logging, time, uuid
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

log = logging.getLogger("triage")
MODEL_VERSION = "triage-lgbm-2026-11-01"
STATE, METRICS = {}, {"requests": 0, "errors": 0, "latency_ms": []}

class Claim(BaseModel):
    amount: float = Field(gt=0)
    days_to_report: float = Field(ge=0)
    prior_claims: int = Field(ge=0)

class Score(BaseModel):
    risk: float
    model_version: str
    request_id: str

@asynccontextmanager
async def lifespan(app):
    # Load ONCE at startup, never per request (joblib.load / lgb.Booster(model_file=...))
    STATE["model"] = lambda X: 1 / (1 + np.exp(-(-5 + 0.0004 * X[:, 1] ** 2 + 0.5 * X[:, 2])))
    yield
    STATE.clear()

app = FastAPI(title="Claims triage", lifespan=lifespan)

@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    METRICS["requests"] += 1
    METRICS["errors"] += response.status_code >= 500
    METRICS["latency_ms"].append((time.perf_counter() - t) * 1000)
    return response

@app.get("/health")
def health():                                    # liveness/readiness probe for Docker/K8s
    return {"status": "ok" if "model" in STATE else "loading", "model_version": MODEL_VERSION}

@app.post("/predict", response_model=Score)
def predict(claim: Claim):                       # sync def: FastAPI runs it in a thread pool
    X = np.array([[claim.amount, claim.days_to_report, claim.prior_claims]])
    risk = float(STATE["model"](X)[0])
    rid = str(uuid.uuid4())
    log.info({"request_id": rid, "features": claim.model_dump(), "risk": risk,
              "model_version": MODEL_VERSION})   # inputs + outputs logged -> drift monitoring
    return Score(risk=round(risk, 4), model_version=MODEL_VERSION, request_id=rid)

@app.get("/metrics")
def metrics():                                   # in production: prometheus_client
    lat = np.array(METRICS["latency_ms"] or [0])
    return {"requests": METRICS["requests"], "errors": METRICS["errors"],
            "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99))}

if __name__ == "__main__":                       # run: uvicorn c23_fastapi_app:app --port 8000
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        print(client.get("/health").json())
        print(client.post("/predict", json={"amount": 12000, "days_to_report": 90, "prior_claims": 2}).json()["risk"])
        print("bad input ->", client.post("/predict", json={"amount": -5, "days_to_report": 1, "prior_claims": 0}).status_code)
        print({k: v for k, v in client.get("/metrics").json().items() if k in ("requests", "errors")})
```

📄 [`code/27-deploy/c23_fastapi_app.py`](../code/27-deploy/c23_fastapi_app.py). Output when run:

    {'status': 'ok', 'model_version': 'triage-lgbm-2026-11-01'}
    0.3186
    bad input -> 422
    {'requests': 3, 'errors': 0}

    # Dockerfile: small, reproducible, non-root
    FROM python:3.12-slim AS base
    ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    WORKDIR /app
    COPY requirements.lock .
    RUN pip install --no-cache-dir -r requirements.lock      # pinned versions only
    COPY app/ app/
    COPY models/triage-lgbm-2026-11-01.txt models/            # or pull from the model registry at start
    RUN useradd --create-home appuser
    USER appuser
    EXPOSE 8000
    HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
    CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

    # docker build -t triage:2026-11-01 .
    # docker run -p 8000:8000 triage:2026-11-01

The Dockerfile is shown for completeness and wasn't built in this environment. The FastAPI service above was run through its test client.

### Kubernetes and production inference

> **💡 In plain words**
>
> Kubernetes is the platform that runs the service at scale. In plain terms: it keeps N identical copies running; routes traffic to them; adds copies when traffic or [queues](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.") grow; only sends traffic to a copy once its model has loaded, and restarts copies that freeze; reserves the right amount of memory, processor and [GPU](glossary.md#g-gpu "A CPU is a computer's general-purpose processor, good at varied tasks one after another. A GPU has thousands of small processors working in parallel, which suits the repetitive maths in AI models."); fetches the model file separately rather than baking it into the container; keeps settings and secret keys apart from the code; and releases new versions gradually, with instant [rollback](glossary.md#g-rollback "Safe ways to release changes. A canary sends a small share of traffic to the new version first. Blue-green keeps the old version running alongside so traffic can switch back instantly. A rollback returns to the previous version.").
>
> Specialised serving tools add [batching](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently.") and scaling for AI models. Finally, the choice between **live** scoring (an answer within the request, for decisions made on the spot) and **batch** scoring (score everything overnight, which is cheaper and easier to monitor).

- **Deployment** runs N replicas of the image. **Service** and **Ingress** route traffic to them. **HorizontalPodAutoscaler** scales on CPU, [requests per second](glossary.md#g-throughput "How many requests a system can handle in a given time.") or queue depth.
- **Probes:** readiness (don't send traffic until the model has loaded) and liveness (restart if hung).
- **Resources:** CPU and memory requests and limits, GPU nodes via node selectors and tolerations. Model [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") come from the registry or a mounted volume, not baked into a 10 GB image.
- **Config and secrets:** ConfigMaps for settings, Secrets (or a vault) for keys.
- **Releases:** rolling updates, canaries (Argo Rollouts or a service mesh), instant rollback.
- **Serving stacks:** KServe, Seldon, BentoML or Ray Serve wrap models with autoscaling and batching. Triton or vLLM serve GPU models and [LLMs](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.").
- **Online versus batch inference:** real-time APIs for decisions in the request path, and batch jobs (Spark, scheduled jobs) for nightly scoring that's cheaper and easier to monitor.

    # k8s/triage.yaml: the triage API on Kubernetes (illustrative, not applied here)
    apiVersion: apps/v1
    kind: Deployment
    metadata: {name: triage}
    spec:
      replicas: 3
      selector: {matchLabels: {app: triage}}
      strategy: {rollingUpdate: {maxUnavailable: 0, maxSurge: 1}}
      template:
        metadata: {labels: {app: triage}}
        spec:
          containers:
          - name: api
            image: registry.example.com/triage:2026-11-01
            ports: [{containerPort: 8000}]
            resources:
              requests: {cpu: "500m", memory: "1Gi"}
              limits:   {cpu: "2",    memory: "2Gi"}
            readinessProbe: {httpGet: {path: /health, port: 8000}, initialDelaySeconds: 10}
            livenessProbe:  {httpGet: {path: /health, port: 8000}, periodSeconds: 15}
            envFrom: [{configMapRef: {name: triage-config}}, {secretRef: {name: triage-secrets}}]
    ---
    apiVersion: autoscaling/v2
    kind: HorizontalPodAutoscaler
    metadata: {name: triage}
    spec:
      scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: triage}
      minReplicas: 3
      maxReplicas: 30
      metrics: [{type: Resource, resource: {name: cpu, target: {type: Utilization, averageUtilization: 65}}}]

### MLOps: CI/CD, versioning and lifecycle

> **💡 In plain words**
>
> MLOps is applying good software habits to models. **[CI](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.")**: on every change, automatically test the code, the data (format, ranges, missing values), the model (it must still meet its quality, [fairness](glossary.md#g-fairness "Fairness means a model doesn't treat groups of people unjustly. A proxy feature is an input that stands in for a protected trait, such as a postcode standing in for ethnicity.") and speed targets on the locked [test set](glossary.md#g-split "Past data is divided into three parts: one to learn from (training), one to tune settings on (validation), and one kept locked away to give an honest final score (test).")) and, for AI assistants, the [fixed set of test questions](glossary.md#g-golden "A fixed collection of test questions with known correct answers, used to measure an AI system every time something changes."). **CD**: automatically package it, try it in a test environment, then release it silently or to a small share of traffic, rolling back automatically if it misbehaves. **CT (continuous training)**: retrain on a schedule or when the data shifts, and make the retrained model pass the same checks. **Version everything**: code, data, models, [prompts](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples.") and search settings, and record which went with which. **[Observability](glossary.md#g-observability "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it.")**: a record of every request, with dashboards that have named owners.

- **CI:** on every change, run unit tests for code, data tests (schema, ranges, null rates, for example with Great Expectations), model tests (metric gates on the frozen evaluation set, fairness and [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") checks) and, for GenAI, the golden-set evaluation of prompts and retrieval.
- **CD:** build the image, deploy to staging, run smoke tests, then [shadow](glossary.md#g-abtest "An A/B test runs the old and new versions side by side on real traffic and compares outcomes. Shadow mode runs the new version silently alongside the old one, without acting on its answers.") or canary to production with automatic rollback.
- **CT (continuous training):** retraining pipelines triggered by schedule or drift, passing the same gates as a human-made model.
- **Versioning everything:** code (git), data ([snapshots](glossary.md#g-dataset "A dataset is a table of past records the computer learns from. A snapshot is a copy of that table frozen at one moment, saved with its date, so it can never change afterwards."), Chapter 1), models (registry with stage tags), prompts and retrieval configs (versioned like code), and the lineage that links them.
- **Observability:** metrics, logs and traces per request (OpenTelemetry), LLM traces with prompts, retrieved [chunks](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.") and [token](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.") counts, and dashboards with owners.

### Monitoring: four layers

> **💡 In plain words**
>
> Watch four layers, from the machine up to the business. **System:** is it up, fast and error-free? **Data:** do incoming inputs still look like the training data, in format, ranges and distribution? **Model:** are its scores and flag rates stable, and once real outcomes arrive, is it still accurate? **Business:** is it still saving money or catching what matters?
>
> Problems usually show up first in the lower layers. Real outcomes often arrive weeks later, so data and score monitoring are your early warning.

| Layer    | Watch                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Tooling                                |
|----------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------|
| System   | Latency p50/[p99](glossary.md#g-p99 "The time within which 99% of requests finish. It shows the experience of the unluckiest customers, which an average hides."), error rate, throughput, CPU, memory, restarts                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Prometheus + Grafana, cloud monitoring |
| Data     | Schema, nulls, ranges; [feature](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") drift ([PSI](glossary.md#g-drifttests "Statistics that measure how much a data distribution has changed. PSI (population stability index) compares the share of data in each band before and after. The KS test compares two distributions directly."), KS) against training; [training-serving skew](glossary.md#g-featurestore "A feature store computes and stores model inputs once, so training and the live system use exactly the same values. Training-serving skew is when they differ, so the live model sees different inputs from what it learned on.") | Evidently, WhyLabs, custom jobs        |
| Model    | Prediction distribution, flag rate, [calibration](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?"); accuracy and [PR-AUC](glossary.md#g-auc "Single-number summaries of how well a model ranks cases, across every possible cut-off. ROC-AUC: the chance a random real case scores above a random non-case. PR-AUC: summarises precision and recall together and is more informative when the cases are rare.") once labels arrive                                                                                                                                                                                                                                       | Scheduled evaluation jobs              |
| Business | Leakage recovered, investigator hit rate                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Dashboards with owners                 |

### The maths of "what changed?"

> **💡 In plain words**
>
> The formula splits "the world the model sees" into two parts: **what the inputs look like**, P(x), and **what those inputs mean for the outcome**, P(y \| x).
>
> **Data drift:** the inputs change, for example a new type of customer appears. **Concept drift:** the same inputs now lead to different outcomes, for example fraudsters learn to look like normal customers. **Pipeline bugs** look like data drift but are self-inflicted: the world didn't change, your own data feed did.
>
> Rosa's version: data drift is new office workers arriving on Mondays; concept drift is regulars suddenly preferring rye; a pipeline bug is the till quietly recording loaves in dozens.

    P_t(x, y) = P_t(y | x) · P_t(x)

*Data drift: P(x) moved, the inputs look different. Concept drift: P(y \| x) moved, the same inputs now mean something else. Pipeline bugs look like data drift but are self-inflicted.*

### The accuracy drop: a five-step investigation

> **💡 In plain words**
>
> A checklist for when a live model's accuracy suddenly falls.
>
> 1\. **Is it real?** Same scoring method, enough outcomes, outcomes old enough to be final, no change in what counts as a "yes". 2. **What changed, and when?** Line up the drop against every release, model change and data-source change. 3. **Which inputs moved?** Compare each input's recent values with the training data. 4. **Where?** Break the errors down by segment, such as by channel or exchange; drops are rarely uniform. 5. **Which kind of problem?** Compare the same input as the live system sees it and as training saw it. A mismatch means a pipeline bug; stable inputs with more errors suggests the world itself changed.
>
> Then **fix by cause**: repair a bug and add a test so it can't recur; retrain for drift; collect new outcomes for concept change. Meanwhile, if the impact is serious, switch back to the last good model or to simple rules.

- **Is it real?** Same metric code, enough labels, labels matured (fraud labels lag by weeks), no change in the label definition.
- **What changed, and when?** Line up the drop against deploys, model versions, feature-pipeline releases, upstream schema changes and new data sources.
- **Which inputs moved?** Run per-feature drift tests (KS, PSI) between the training reference and recent traffic.
- **Where?** Slice errors by segment: channel, region, product. Drops are rarely uniform.
- **Data, concept or bug?** Compare the same feature online and offline for the same records (training-serving skew). If the inputs are stable but the errors rose, suspect concept drift.

**Fix by cause.** A pipeline bug: roll back or hotfix the transform, backfill, and add a schema or range test so it can't recur. Data drift: retrain on recent data and check it holds. Concept drift: new labels, possibly new features, and a retraining cadence. Meanwhile, roll back to the last good model or [fall back](glossary.md#g-fallback "A backup option the system switches to when the main one fails: another model, another provider or a saved answer.") to rules if the business impact is high.

```python
# Accuracy dropped. Is it the data (P(x)), the world (P(y|x)), or our own pipeline?
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
rng = np.random.default_rng(24)

def batch(n, broken_channel=False):
    df = pd.DataFrame({"channel": rng.choice(["broker", "portal", "email"], n),
                       "amount": rng.lognormal(8, 1, n), "days_to_report": rng.exponential(20, n)})
    df["label"] = rng.random(n) < 1 / (1 + np.exp(-(-4 + 0.08 * df.days_to_report)))
    if broken_channel:   # an upstream release started sending HOURS for portal claims
        m = df.channel == "portal"
        df.loc[m, "days_to_report"] *= 24
    return df

predict = lambda d: (1 / (1 + np.exp(-(-4 + 0.08 * d.days_to_report)))) > 0.5
ref, cur = batch(20_000), batch(20_000, broken_channel=True)

# 1. Is the drop real? Same metric code, enough labels, labels already matured?
for name, d in [("last month", ref), ("this week", cur)]:
    print(f"{name:>10}: accuracy {np.mean(predict(d) == d.label):.3f}  n={len(d):,}")

# 2. Which inputs moved? KS test per numeric feature
for col in ["amount", "days_to_report"]:
    stat, p = ks_2samp(ref[col], cur[col])
    print(f"KS {col:>15}: D={stat:.3f}  {'DRIFT' if stat > 0.1 else 'stable'}")

# 3. Where? Slice the error by segment
seg = cur.assign(ok=predict(cur) == cur.label).groupby("channel").ok.mean()
print("accuracy by channel:", seg.round(3).to_dict())

# 4. Same feature, online vs offline: a training-serving skew check
print("median days_to_report by channel:",
      cur.groupby("channel").days_to_report.median().round(1).to_dict())
```

📄 [`code/27-deploy/c24_accuracy_drop.py`](../code/27-deploy/c24_accuracy_drop.py). Output when run:

    last month: accuracy 0.894  n=20,000
     this week: accuracy 0.686  n=20,000
    KS          amount: D=0.006  stable
    KS  days_to_report: D=0.273  DRIFT
    accuracy by channel: {'broker': 0.9, 'email': 0.901, 'portal': 0.238}
    median days_to_report by channel: {'broker': 13.5, 'email': 13.5, 'portal': 335.8}

The culprit in this simulation: an upstream release started sending *hours* instead of days for portal claims. One feature drifted, in one channel. The fix belongs in the pipeline, not in retraining.

### ⚖️ The trade-off card

**Why this**

Packaging the model as a standard service makes it portable and reproducible, and monitoring four layers (system, data, model, business) shows in minutes whether the model or the data feeding it is at fault.

**Where it breaks**

- True outcomes arrive late, so accuracy alerts lag; watch changes in the incoming data in the meantime.
- Alerts on hundreds of inputs cause alert fatigue; focus on the ones that matter most.
- Retraining on broken data builds the fault into the model.

**How you'd know it's getting worse**

- Daily checks for shifts in the most important inputs.
- The share of claims flagged moving outside its usual range.
- Whether the model's probabilities still match reality once outcomes are known.
- Accuracy by segment, such as the online portal.

#### ⚙️ The technical version, for the interview

**Why this**

FastAPI and Docker give a typed, reproducible and portable service. Four-layer monitoring lets you tell a sick model from a sick pipeline in minutes rather than weeks.

**Where it breaks**

- Labels arrive late, so accuracy alerts lag: lean on drift and prediction-distribution proxies.
- Drift alerts on hundreds of features cause alert fatigue: rank by [feature importance](glossary.md#g-shap "Ways to explain which inputs drive a model's predictions, overall and for each individual case. SHAP splits each prediction into contributions from each feature.").
- Retraining on corrupted data bakes the bug in.

**How you'd know it's getting worse**

- PSI or KS per top feature, daily.
- Flag-rate deviation from its usual band.
- Calibration on matured labels.
- Segment-level accuracy.
- Online/offline feature parity checks.

### 🎤 Say it in the room

> "Deploy: I wrap the model in FastAPI with Pydantic schemas, load it once at startup, and expose predict, health and metrics, returning the model version and logging every input and output with a request ID. Docker gives a slim, pinned, non-root image pulled by model version, deployed with rolling or canary releases and autoscaling. Monitoring has four layers: system, data, model and business. For a sudden accuracy drop, I first confirm it's real: metric code, label maturity, sample size. Then I line up the timing against deploys and upstream changes, run per-feature drift tests, slice errors by segment, and compare online and offline features to separate a pipeline bug from data drift or concept drift. Meanwhile I roll back if impact is high. The fix depends on cause: repair the pipeline and add a test, retrain on recent data, or relabel and re-feature for concept drift."

### Follow-ups they'll ask

async def or def for the predict endpoint?  
For CPU-bound model calls, plain `def`: FastAPI runs it in a [thread](glossary.md#g-threads "Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async.") pool, so it won't block the event loop. Use `async def` when you await I/O, like a remote feature store. Heavy CPU work belongs in separate workers or processes (Chapter 29).

How often should you retrain?  
Let monitoring decide. Retrain on drift or performance triggers, with a scheduled floor, and always through the same evaluation gate as the first model.

---
[← Chapter 26](26-production.md) · [Contents](../README.md#chapters) · [Chapter 28 →](28-resilience.md)
