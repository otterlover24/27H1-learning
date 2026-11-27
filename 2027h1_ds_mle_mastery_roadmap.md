---
title: "2027H1 DS & MLE Mastery Roadmap (Project-First + ML Theory Spine)"
aliases:
  - "6-Month DS & MLE Mastery Graph"
  - "2027H1 AI Learning Plan"
created: 2026-11-27
updated: 2026-11-27
target_period: 2027H1
total_hours: 360
daily_budget: "2 hours/day"
projects_count: 12
theory_spine_hours: 40.5
status: planned
tags:
  - learning/ai
  - machine-learning
  - ml-theory
  - bloomberg-foml
  - statistical-learning-theory
  - time-series
  - nlp
  - agentic-ai
  - gcp
  - project-based
  - roadmap/2027H1
---

# 2027H1 DS & MLE Mastery Roadmap — 1 Project Per Skill + Applied ML Theory Spine (360 Hours)

A 6-month (180-day, 2 hours/day) **project-first** learning roadmap for sharpening Data Science and Machine Learning Engineering skills across **Time Series** (Kalman Filter to TSMixer), **Natural Language Processing (NLP)**, and **Agentic AI**, reinforced by an interspersed **Applied Machine Learning Theory Spine**. Every skill node pairs **video-first practitioner ML theory** (**Bloomberg FoML** + **Hardt & Recht** + targeted **Mohri** lookups, capped by an applied **Case Study** and **Self-Check Quiz**) with **1 dedicated, end-to-end hands-on project** built in **Google Colab** or **Google Cloud Platform (GCP)**, culminating in **12 shipped portfolio artifacts**.

---

## Key Assumptions & Strategic Considerations

> [!info] Key Assumptions
> - **Study Budget:** 180 days $\times$ 2 hours/day = **360 total hours** across 11 skill projects + 1 unifying Capstone (12 projects total).
> - **Three-Part Time Split (Preserving 360h Total):** Across the roadmap, **~27% (96h)** goes to Theory — split into **~11.3% (40.5h) Applied ML Theory (Bloomberg FoML Videos/Concept Checks + PPA + FML Lookups + Quiz & Case Study)** and **~15.4% (55.5h) Just-in-Time Implementation Docs/Papers** — while **~73% (264h)** stays dedicated to **coding, debugging, evaluating, and shipping** hands-on projects.
> - **Three-Tier Theory Spine (Practical Video-First $\rightarrow$ Narrative $\rightarrow$ Formal Reference):** Rather than reading dense proofs cold, each node starts practical and dials up rigor only where it directly illuminates your code:
>   1. **Applied Practitioner Entry Ramp — *Bloomberg Foundations of Machine Learning (FoML)* (David S. Rosenberg, [bloomberg.github.io/foml](https://bloomberg.github.io/foml/#home)):** 30 engineer-friendly video lectures, real-world case studies (*Churn Prediction*, *CitySense*), bite-sized **Concept Checks**, and optional Python homework drills (`hw1-sgd`–`hw7-backprop`). Gives immediate visual intuition, clean notation, and practical ML workflow framing.
>   2. **Big-Picture Systems Narrative — *Patterns, Predictions, and Actions* (Hardt & Recht, Princeton 2022, [mlstory.org](https://mlstory.org/)):** Connects statistical decision theory, deep learning generalization, datasets, causality, adaptive overfitting, and sequential decision-making into one modern narrative (*how patterns become predictions, and predictions become actions*).
>   3. **Targeted Formal Guarantees Reference — *Foundations of Machine Learning, 2nd Ed.* (Mohri, Rostamizadeh & Talwalkar, MIT Press 2018, [cs.nyu.edu/~mohri/mlbook](https://cs.nyu.edu/~mohri/mlbook/)):** Demoted from heavy cover-to-cover reading to **targeted theorem & scaling lookups** (PAC/Rademacher/VC bounds, algorithmic stability, online regret, ranking, MaxEnt duality, automata, and MDPs) where FoML stops short.
> - **Starting Baseline:** Assumes existing fluency in Python, NumPy/Pandas, linear algebra, probability, and core ML so you can focus on connecting theoretical guarantees to production engineering decisions.
> - **Time-to-Mastery Scope:** Each hour estimate targets **production-ready working proficiency** backed by first-principles intuition, demonstrated through a working, evaluated, and documented project artifact.

> [!tip] Key Considerations
> - **How to Use the Three Theory Sources Without Stalling:** Start every node with the assigned **Bloomberg FoML** video(s) (at 1.5$\times$ speed or slide-skim) + **Concept Checks** to build concrete intuition quickly; then read **Hardt & Recht (PPA)** for the big-picture systems arc; finally, treat **Mohri et al. (FML 2e)** as a **15–30 min precision reference**—extract definitions, theorem statements, and scaling laws (e.g., $O(\sqrt{d/m})$) without falling down line-by-line proof rabbit holes. Treat FoML Python homeworks (`hw1`–`hw7`) as *optional 20-min warm-up drills*, never full detours from your 12 portfolio projects.
> - **Active-Recall Loop Per Node:** Follow a fixed cadence inside each node's theory block: **(1) Watch FoML + Concept Checks** $\rightarrow$ **(2) Read PPA + Targeted FML Lookups** $\rightarrow$ **(3) Take the 15-min Self-Check Quiz closed-book** $\rightarrow$ **(4) Complete the 30-min Applied Case Study** $\rightarrow$ **(5) Open Colab/VS Code and build.**
> - **Composable Artifacts:** Every project feeds forward into later nodes—your **Project 1** Kalman Filter outputs become exogenous features in **Project 4**, your **Project 3/4** TSMixerx pipeline becomes an MCP tool in **Project 8**, and your **Project 7** RAG pipeline merges into the **Capstone**.
> - **Safe Model Serialization:** Modern `NeuralForecast` saves checkpoints using `safetensors` weights and JSON metadata rather than pickle to avoid arbitrary code execution on load; similarly, Hugging Face `PEFT` stores lightweight `adapter_config.json` and `adapter_model.safetensors` files.
> - **Start Simple Before Multi-Agent Autonomy:** Prioritize explicit workflows and deterministic state control (`StateGraph` in LangGraph or Graph Workflows in Google ADK) before adding unconstrained agent loops.
> - **Cloud Cost Control:** Run GPU-heavy training loops in **Google Colab** and use **Google Cloud** (GCS, Cloud Run, Vertex AI) for artifact storage, serving, and agent deployment.

---

## Prerequisite Directed Acyclic Graph (1 Project Per Skill)

```mermaid
flowchart TB
    N0["<b>0. Core DL & Cloud Ops</b><br/>30h | Wks 1-2<br/><i>P0: Colab-to-GCS Trainer</i>"]

    subgraph TS ["Track A: Time Series (110h | 4 Projects)"]
        direction TB
        TS1["<b>TS-1: Linear Kalman Filter</b><br/>30h | Wks 3-4<br/><i>P1: NumPy KF vs FilterPy</i>"]
        TS2["<b>TS-2: Non-Linear Filters</b><br/>25h | Wks 5-6<br/><i>P2: EKF/UKF/PF Regime Lab</i>"]
        TS3["<b>TS-3: Deep TS & TSMixer</b><br/>35h | Wks 7-9<br/><i>P3: Scratch PyTorch TSMixer</i>"]
        TS4["<b>TS-4: Hybrid TS Serving</b><br/>20h | Wks 10-11<br/><i>P4: Kalman+TSMixerx on GCP</i>"]
    end

    subgraph NLP ["Track B: NLP & LLMs (100h | 3 Projects)"]
        direction TB
        NLP1["<b>NLP-1: Tokenizers & Embeddings</b><br/>25h | Wks 12-13<br/><i>P5: Domain Retrieval Bench</i>"]
        NLP2["<b>NLP-2: PEFT / LoRA Fine-Tuning</b><br/>40h | Wks 14-16<br/><i>P6: QLoRA Extractor on Colab</i>"]
        NLP3["<b>NLP-3: Production RAG & Evals</b><br/>35h | Wks 17-19<br/><i>P7: Grounded Vertex AI RAG</i>"]
    end

    subgraph AG ["Track C: Agentic AI (90h | 3 Projects)"]
        direction TB
        AG1["<b>AG-1: Agent Patterns & MCP</b><br/>25h | Wks 20-21<br/><i>P8: Forecasting MCP Server</i>"]
        AG2["<b>AG-2: Stateful Multi-Agent</b><br/>40h | Wks 22-23<br/><i>P9: LangGraph vs ADK Engine</i>"]
        AG3["<b>AG-3: Evals & Guardrails</b><br/>25h | Wks 24-25<br/><i>P10: Traced & Guarded Agent</i>"]
    end

    CAP["<b>Capstone: End-to-End System</b><br/>30h | Wk 26+<br/><i>P11: Agentic Forecaster (GCP)</i>"]

    %% Core Dependencies
    N0 --> TS1
    N0 --> TS3
    N0 --> NLP1
    N0 --> AG1

    %% Time Series Dependencies
    TS1 --> TS2
    TS1 --> TS3
    TS2 --> TS4
    TS3 --> TS4

    %% NLP Dependencies
    NLP1 --> NLP2
    NLP1 --> NLP3
    NLP2 --> NLP3

    %% Cross-Track & Agentic Dependencies
    NLP1 --> AG1
    TS4 -.-> AG1
    AG1 --> AG2
    NLP3 --> AG2
    AG2 --> AG3

    %% Capstone Convergence
    TS4 --> CAP
    NLP3 --> CAP
    AG3 --> CAP

    %% Styling
    classDef core fill:#1e293b,stroke:#0f172a,color:#ffffff,stroke-width:2px
    classDef ts fill:#ccfbf1,stroke:#0d9488,color:#134e4a,stroke-width:1.5px
    classDef nlp fill:#f3e8ff,stroke:#9333ea,color:#581c87,stroke-width:1.5px
    classDef ag fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:1.5px
    classDef cap fill:#10b981,stroke:#047857,color:#ffffff,stroke-width:2px

    class N0 core
    class TS1,TS2,TS3,TS4 ts
    class NLP1,NLP2,NLP3 nlp
    class AG1,AG2,AG3 ag
    class CAP cap
```

---

## Big-Picture ML Theory Spine (Bloomberg FoML $\rightarrow$ Patterns $\rightarrow$ Predictions $\rightarrow$ Actions)

Rather than studying dry textbook proofs in isolation, the roadmap leads each node with **Bloomberg's *Foundations of Machine Learning* (FoML)** video lectures and **Concept Checks** for fast practitioner intuition, bridges into **Hardt & Recht (PPA)** for the modern ML systems arc, and uses **Mohri et al. (FML 2e)** strictly as a **targeted formal-guarantee reference** where deeper mathematical bounds or non-FoML topics (online regret, algorithmic stability, ranking, automata, MDPs) are needed.

```mermaid
flowchart LR
    P1["1. PATTERNS & LEARNING\nNode 0, TS-1, TS-2\nFoML: Black-Box, SLT, SGD,\nRidge/Bayes, GMM/EM\n+ PPA & FML Lookups"]
    P2["2. GENERALIZATION & SHIFT\nTS-3, TS-4\nFoML: Neural Nets, Backprop,\nChurn Case, Bootstrap\n+ PPA Causality & FML Stability"]
    P3["3. REPRESENTATIONS & EVALS\nNLP-1, NLP-2, NLP-3\nFoML: Features, Kernels, MLE,\nStructured Pred, Perf Eval\n+ PPA Adaptive Evals & FML MaxEnt"]
    P4["4. ACTIONS & SAFETY\nAG-1, AG-2, AG-3, CAP\nFoML: Duality, Trees/RF/GBM,\nMargins, Next Steps\n+ PPA/FML Automata, MDPs & Regret"]

    P1 --> P2 --> P3 --> P4
```

### Master Theory-to-Project Mapping Matrix

| Node | Theory Budget | Big-Picture Theme | Bloomberg FoML (Video-First + Concept Checks) | Hardt & Recht (PPA, 2022) — Narrative | Mohri et al. (FML 2e, 2018) — Targeted Ref | Applied Case Study Bridge |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Node 0** | 4.0h | Decision Theory, ERM, Excess Risk & SGD | **Lec 1, 3, 4, 5, 8** (*Black-Box ML, SLT, SGD, Excess Risk, Losses*) + opt. `hw1-sgd` | Ch. 1–3 (skim overlap), Ch. 5 (*SGD*) | Ch. 2 (PAC scaling), Ch. 4 (SRM def) | Decomposing P0 Colab-to-GCS run errors (approx. vs. est. vs. opt.) |
| **TS-1** | 3.5h | Squared-Loss Optimality, Ridge & Bayes | **Lec 6–7** (*L1/L2, Ridge*), **Lec 18** (*Bayesian Methods*) + opt. Lec 15 (*CitySense*) | Ch. 2 (MMSE), Ch. 11 (State-Space) | Ch. 11 (Ridge bounds), Ch. 8 (Online regret) | Why Kalman $Q/R$ tuning bridges Ridge MAP & online drift tracking |
| **TS-2** | 3.0h | Non-Linear Maps, Latent States & Concentration | **Lec 19** (*Bayes Cond. Prob.*), **Lec 26–27** (*GMMs & EM for Latent Variables*) | Ch. 4 (Non-linear maps), Ch. 14 (Math) | Ch. 8 (Exp. Weights), App. Concentration | EKF linearization bias vs. PF effective sample size collapse |
| **TS-3** | 4.0h | Backprop, Capacity, Generalization & Stability | **Lec 28–29** (*Neural Nets & Backprop*) + opt. `hw7-backprop` | Ch. 6 (*Generalization*), Ch. 7 (*Deep Learning*) | Ch. 3 (Rademacher/VC), Ch. 14 (Stability) | Why wide `TSMixer` generalizes & why `RevIN` fixes window shift |
| **TS-4** | 2.5h | Leakage, Bootstrap Limits & Causality | **Lec 2** (*Case Study: Churn*), **Lec 21** (*Stats & Bootstrap*) | Ch. 8 (*Datasets*), Ch. 9–10 (*Causality*) | Ch. 4 (i.i.d. CV assumption lookup) | Auditing P4 for lookahead leakage & performative forecasting |
| **NLP-1** | 3.5h | Features, Kernels, Embeddings & Ranking | **Lec 12** (*Feature Extraction*), **Lec 13** (*Kernel Methods*) + opt. Lec 25 / `hw4-kernels` | Ch. 4 (*Representations & Features*) | Ch. 6 (PSD/Representer), Ch. 10 (Ranking), Ch. 15 (JL) | Bi-encoder inner-product kernels vs. cross-encoder ranking losses |
| **NLP-2** | 4.5h | MLE, Structured Outputs, MaxEnt & Low-Rank | **Lec 16–17** (*MLE & Cond. Prob.*), **Lec 24** (*Multiclass/Structured Pred.*) + opt. `hw5`/`hw6` | Ch. 7 (*Transfer*), Ch. 8 (*Datasets*) | Ch. 12–13 (MaxEnt duality), Ch. 15 (SVD) | LoRA rank $r$ as hypothesis restriction & dataset shortcut audit |
| **NLP-3** | 3.5h | Eval Metrics, Bootstrap CIs & Adaptive Overfitting | **Lec 14** (*Performance Evaluation*), **Lec 21** (*Bootstrap CIs on small evals*) | Ch. 6 (*Adaptive Analysis*), Ch. 8 (*Validity*) | Ch. 10 (Top-$k$), App. Info Theory (KL) | Adaptive test-set overfitting in LLM-as-a-Judge & abstention costs |
| **AG-1** | 3.0h | Structured Constraints, Grammars & Actions | **Lec 24** (*Structured Output Spaces*), **Lec 9** (*Duality/Constraints* — skim) | Ch. 1 (*Actions*), Ch. 11 (*Action Spaces*) | Ch. 16 (*Automata & Formal Languages*) | Poka-yoke MCP Pydantic schemas as constrained action automata |
| **AG-2** | 4.0h | MDPs, Dynamic Programming & RL | **Lec 30** (*Next Steps* — light bridge; PPA + FML lead here) | Ch. 11 (*Dynamic Prog.*), Ch. 12 (*RL*) | Ch. 17 (*Reinforcement Learning / MDPs*) | Mapping LangGraph `StateGraph` & ADK onto formal MDPs $(S,A,P,R)$ |
| **AG-3** | 3.0h | Ensembles, Margins, Adversarial Regret & Safety | **Lec 20, 22, 23** (*CART, Bagging/RF, Gradient Boosting*) + **Lec 10** (*SVM Margins* — skim) | Ch. 9–10 (*Off-Policy*), Ch. 13 (*Epilogue*) | Ch. 7 (Boosting margins), Ch. 8 (Adversarial) | Prompt injection as adversarial online game + layered guardrails |
| **CAP** | 2.0h | End-to-End Practical + Formal Risk Synthesis | **FoML Arc** (*Black-Box $\to$ Excess Risk $\to$ Eval $\to$ Structured Outputs*) | Full PPA Arc (*Patterns $\to$ Actions*) | Full FML Risk Taxonomy | 1-page theoretical architecture defense & error-budget audit |

---

## Project-Per-Skill Curriculum & Tracker

### Shared Foundation (30 Hours | 1 Project)

#### Node 0: Core DL, PyTorch & Cloud ML Ops
- **Prerequisites:** None
- **Time Allocation:** 30 hours (Weeks 1–2) — **9h Theory [4h ML Theory + 5h Impl. Docs]** / **21h Project**
- **Core Engineering Theory:** Modern PyTorch training loops, mixed precision (`torch.amp`), deterministic seeding, experiment logging, GCP IAM & Cloud Storage.
- **Applied ML Theory (4h — ~1.5h FoML + 1.25h PPA + 0.5h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 1 (*Black Box ML* — quick skim), Lec 3 (*Intro to Statistical Learning Theory*), Lec 4 (*Stochastic Gradient Descent*), Lec 5 (*Excess Risk Decomposition*), & Lec 8 (*Loss Functions*)](https://bloomberg.github.io/foml/#home) — nails risk decomposition, convex surrogates, and SGD practically. *(Optional 20-min code drill: inspect `hw1-sgd` for SGD step-size dynamics).*
  - **Hardt & Recht (PPA):** Skim Ch. 1–3 where FoML already covered ERM/Bayes risk; focus closely on Ch. 5 (*Optimization* — SGD convergence & implicit regularization).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 2 (PAC sample complexity scaling: realizable $O(1/\epsilon)$ vs. agnostic $O(1/\epsilon^2)$) & Ch. 4 (ERM vs. SRM formal definition).
- **Engineering Resources (5h):**
  - DataTalksClub MLOps Zoomcamp
  - [Vertex AI Agent Builder & GCP Docs](https://docs.cloud.google.com/agent-builder)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 0)</strong></summary>

##### Applied Case Study: Error Decomposition on Your Colab-to-GCS Experiment Logs
- **Scenario:** You run two training configurations in your **Project 0** PyTorch harness and log them to `gs://<bucket>/experiments/`:
  - *Run A:* Deep 6-layer MLP, no weight decay, `lr=1e-2`, trained 100 epochs $\rightarrow$ `train_loss = 0.01`, `val_loss = 0.85`.
  - *Run B:* 2-layer linear-ish model, heavy weight decay, `lr=1e-4`, trained 10 epochs $\rightarrow$ `train_loss = 0.62`, `val_loss = 0.64`.
- **Analysis Prompts (write a 10-line memo in your Project 0 README):**
  1. Decompose the excess risk $R(h) - R^*$ into **Approximation Error**, **Estimation Error**, and **Optimization Error** (FML Ch. 4 + PPA Ch. 5) for both runs. Which component dominates Run A vs. Run B?
  2. How does early stopping + gradient clipping in your training loop act as **Structural Risk Minimization (SRM)** / implicit regularization?
  3. If you run 40 hyperparameter sweeps on the *same* validation split to pick the "best" GCS checkpoint, what statistical assumption breaks?

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Bayes Risk & Surrogate Loss:** Why do we minimize cross-entropy or hinge loss in PyTorch instead of directly minimizing 0–1 classification error, and what is the irreducible lower bound on any classifier's error?
2. **PAC Sample Complexity:** In the agnostic finite-hypothesis PAC bound, how does the required sample size $m$ scale with target excess error $\epsilon$, failure probability $\delta$, and hypothesis class size $|\mathcal{H}|$?
3. **Approximation vs. Estimation Trade-Off:** Increasing model capacity $|\mathcal{H}|$ decreases one error term and increases the other. Name both and explain how SRM balances them.
4. **SGD vs. Full-Batch GD:** In PPA Ch. 5, why is stochastic gradient descent often preferred over full-batch gradient descent for large datasets even beyond per-step compute savings?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. **0–1 loss is non-convex and discontinuous** (zero gradients almost everywhere), making optimization NP-hard; convex differentiable **surrogate losses** (cross-entropy, MSE) provide tractable upper bounds and smooth gradients. The irreducible lower bound is the **Bayes error** $R^*$ caused by inherent label noise $P(Y|X)$.
2. In the **agnostic** (noisy) case, $m = O\!\left(\frac{\log|\mathcal{H}| + \log(1/\delta)}{\epsilon^2}\right)$ (whereas the realizable/consistent case scales as $O(1/\epsilon)$). Halving $\epsilon$ in noisy real-world problems requires **4$\times$ as much data**!
3. Larger $\mathcal{H}$ reduces **approximation error** ($\inf_{h \in \mathcal{H}} R(h) - R^*$) because the class can better represent the true function, but increases **estimation error** ($R(\hat{h}) - \inf_{h \in \mathcal{H}} R(h)$) due to higher variance/overfitting. **SRM** penalizes hypothesis complexity (e.g., via regularization $\lambda \|w\|^2$ or nested model classes) to minimize their sum.
4. SGD noise helps escape sharp minima/saddle points, acts as **implicit regularization** toward flatter/lower-norm solutions, and achieves better **generalization per unit of compute** (optimization error only needs to match statistical estimation error—over-optimizing empirical loss wastes compute and can overfit).

</details>
</details>

> [!example] Project 0: Reusable Colab-to-GCS PyTorch Training Template
> - **Environment:** Google Colab (GPU) + Google Cloud Storage (GCS)
> - **Objective:** Build a clean, reusable experiment harness that trains a baseline PyTorch model in Colab, logs hyperparameters/metrics, and versions checkpoints to a GCS bucket.
> - **Build Milestones:**
>   - [ ] Configure a GCP project, service account with least-privilege IAM, and a dedicated GCS artifact bucket.
>   - [ ] Write a modular PyTorch training script with mixed precision, gradient clipping, and early stopping.
>   - [ ] Automate checkpoint & metric JSON uploads from Colab to GCS at the end of every run.
>   - [ ] Add a brief **Error-Decomposition Note** in the repo README diagnosing approximation vs. estimation vs. optimization error across 2 logged runs.
> - **Definition of Done:** A GitHub template repo + Colab notebook that completes a training run and writes a versioned checkpoint to `gs://<your-bucket>/experiments/`.

---

### Track A: Time Series Forecasting — Kalman Filter to TSMixer (110 Hours | 4 Projects)

#### TS-1: State-Space Models & Linear Kalman Filter
- **Prerequisites:** Node 0
- **Time Allocation:** 30 hours (Weeks 3–4) — **9h Theory [3.5h ML Theory + 5.5h Impl. Docs]** / **21h Project**
- **Core Engineering Theory:** Recursive Bayesian estimation, state transition ($F$) & observation ($H$) matrices, process noise ($Q$) vs. measurement noise ($R$), predict-update cycle, innovation residuals.
- **Applied ML Theory (3.5h — ~1.25h FoML + 1.0h PPA + 0.5h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 6–7 (*$L_1/L_2$ Regularization; Lasso, Ridge & Elastic Net*) & Lec 18 (*Bayesian Methods*)](https://bloomberg.github.io/foml/#home) — directly visualizes how a Gaussian prior yields Ridge MAP estimation, giving crisp intuition for Kalman $Q/R$ covariance ratios. *(Optional skim: Lec 15, *CitySense Probabilistic Modeling*).*
  - **Hardt & Recht (PPA):** Ch. 2 (*Fundamentals of prediction* — conditional expectation $\mathbb{E}[Y|X]$ as Bayes-optimal under squared loss) & Ch. 11 (*Sequential decision making* — linear dynamical systems / state-space view).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 11 (*Regression* — ridge regression formula) & Ch. 8 (*On-Line Learning* — sequential regret vs. i.i.d. batch assumptions).
- **Engineering Resources (5.5h):**
  - [Roger Labbe — *Kalman and Bayesian Filters in Python* (GitHub)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)
  - [Interactive Binder / nbviewer edition](https://freecomputerbooks.com/Kalman-and-Bayesian-Filters-in-Python.html)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 1)</strong></summary>

##### Applied Case Study: Why Kalman Filtering Beats Batch OLS Under Non-Stationarity
- **Scenario:** You are tracking a noisy macro rate or equity price series whose underlying drift changes slowly over time. A teammate proposes fitting a global batch Ridge Regression on past timestamps instead of your **Project 1** Kalman Filter.
- **Analysis Prompts:**
  1. Show conceptually how setting process noise $Q = 0$ in a linear Kalman Filter turns it into **Recursive Least Squares** (assuming a fixed, stationary latent state), matching the i.i.d./batch regression assumption in FML Ch. 11.
  2. Explain how the **Kalman Gain** $K_t$ functions as an adaptive learning rate controlled by the signal-to-noise ratio $Q/R$: what happens to bias and variance when $Q/R$ is too small vs. too large?
  3. Why do standard i.i.d. PAC generalization bounds (FML Ch. 2) fail to describe one-step-ahead forecasting errors here, making **online sequential prediction** (FML Ch. 8) the right lens?

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Squared Loss Optimality:** Prove or explain why the conditional mean $\mathbb{E}[x_t \mid z_{1:t}]$ minimizes expected squared estimation error, and why the Kalman Filter achieves this exact minimum under linear-Gaussian dynamics.
2. **Ridge & Gaussian Priors:** In FML Ch. 11, how does the $L_2$ penalty $\lambda \|w\|_2^2$ in Ridge Regression relate to the Gaussian prior covariance $P_0$ in Bayesian linear estimation?
3. **Innovation Diagnostics:** If your Kalman Filter's innovations $y_t = z_t - H \hat{x}_{t|t-1}$ show strong positive autocorrelation, what does that imply about your specified $F$, $Q$, or $R$ matrices?
4. **Online vs. Batch:** What key assumption does Online Learning (FML Ch. 8) drop compared to PAC learning, and what metric replaces generalization error?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. By decomposing $\mathbb{E}[(X - \hat{x})^2] = \mathbb{E}[(X - \mathbb{E}[X])^2] + (\mathbb{E}[X] - \hat{x})^2$, squared error is uniquely minimized at $\hat{x} = \mathbb{E}[X \mid \text{data}]$. Because linear transformations of Gaussians remain Gaussian, the Kalman update propagates the **exact posterior mean and covariance**, making it the **MMSE-optimal** estimator.
2. Maximizing the log-posterior with Gaussian likelihood noise $\sigma^2$ and zero-mean Gaussian prior $w \sim \mathcal{N}(0, \tau^2 I)$ yields $\min_w \|Xw - y\|_2^2 + (\sigma^2 / \tau^2)\|w\|_2^2$, so $\lambda = \sigma^2/\tau^2$ is literally the ratio of measurement noise variance to prior variance.
3. Under a correctly specified filter, innovations are **zero-mean white noise** (uncorrelated over time). Positive autocorrelation indicates **filter lag / under-estimated process noise $Q$** (or misspecified dynamics $F$)—the filter trusts its stale prediction too much and reacts too slowly to real state changes.
4. Online learning drops the **i.i.d. stationary distribution assumption** (allowing drifting or even adversarial sequences). Performance is measured by **cumulative regret** relative to the best fixed hypothesis in hindsight rather than expected risk on a fixed test distribution.

</details>
</details>

> [!example] Project 1: From-Scratch Multivariate Linear Kalman Filter Engine
> - **Environment:** Google Colab
> - **Objective:** Implement a 1D and multivariate Linear Kalman Filter purely in NumPy (zero wrapper libraries) to estimate latent trend and velocity from noisy real-world time series (e.g., macro rates, sensor telemetry, or equity prices).
> - **Build Milestones:**
>   - [ ] Code `predict()` and `update()` matrix operations from scratch in NumPy using Joseph-form covariance updates for numerical stability.
>   - [ ] Tune $Q$ and $R$ via innovation residual diagnostics (checking whiteness and Normalized Innovation Squared).
>   - [ ] Benchmark your NumPy filter against `FilterPy` to verify numerical equivalence within $10^{-6}$.
> - **Definition of Done:** A Colab notebook + Python module producing denoised state estimates, uncertainty bands ($\pm 2\sigma$), and a parity test report against `FilterPy`.

#### TS-2: Non-Linear Filters (EKF, UKF) & Particle Filters
- **Prerequisites:** TS-1
- **Time Allocation:** 25 hours (Weeks 5–6) — **7h Theory [3h ML Theory + 4h Impl. Docs]** / **18h Project**
- **Core Engineering Theory:** Local linearization via Jacobians (EKF), Unscented Transform & sigma-point propagation (UKF), Sequential Monte Carlo & resampling degeneracy (Particle Filters).
- **Applied ML Theory (3h — ~1.25h FoML + 0.5h PPA + 0.5h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 19 (*Bayesian Conditional Probability Models*) & Lec 26–27 (*Gaussian Mixture Models & EM for Latent Variable Models*)](https://bloomberg.github.io/foml/#home) — grounds multimodal non-Gaussian posteriors and iterative latent-state inference before you contrast unimodal EKF/UKF against Particle Filters.
  - **Hardt & Recht (PPA):** Ch. 4 (*Representations and features* — non-linear maps & local linear approximations) & Ch. 14 (*Mathematical background* — probability & concentration refresher).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 8 (*On-Line Learning* — Exponentially Weighted Average update vs. sequential particle reweighting) & *Concentration Inequalities Appendix* (Hoeffding/McDiarmid $O(1/\sqrt{N})$ intuition).
- **Engineering Resources (4h):**
  - [Roger Labbe — *Kalman and Bayesian Filters in Python* (EKF, UKF & Particle Filter chapters)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 2)</strong></summary>

##### Applied Case Study: Approximation Error (EKF) vs. Sample Complexity (Particle Filter)
- **Scenario:** During a sudden volatility regime jump in your **Project 2** non-linear benchmark, the EKF diverges wildly, the UKF tracks the mean reasonably well (slightly under-confident on bimodal uncertainty), and a 200-particle PF collapses onto 1 particle after 15 steps.
- **Analysis Prompts:**
  1. Classify each failure using statistical learning theory: why is EKF divergence a **first-order approximation error**, whereas PF weight collapse is an **estimation / effective sample size (ESS)** failure?
  2. How do concentration bounds (Hoeffding/McDiarmid) explain why Monte Carlo RMSE shrinks only as $O(1/\sqrt{N_{\text{eff}}})$—and why dimensionality $d$ causes exponential sample blow-up for Particle Filters?
  3. Compare sequential Bayesian importance reweighting ($w_t^{(i)} \propto w_{t-1}^{(i)} p(z_t | x_t^{(i)})$) with Mohri Ch. 8's **Exponentially Weighted Average (EWA)** forecaster ($w_t^{(i)} \propto w_{t-1}^{(i)} e^{-\eta \ell(x_t^{(i)}, z_t)}$).

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **EKF vs. UKF Order of Accuracy:** To what Taylor-series order does the EKF capture the transformed mean and covariance of a non-linear function $f(x)$, compared to the Unscented Transform (UKF)?
2. **Bimodal Posteriors:** Why can *neither* EKF nor UKF represent a bimodal regime-switch posterior, even when UKF computes exact moments?
3. **Weight Degeneracy & Resampling:** Why does naive Sequential Importance Sampling always suffer weight degeneracy over time, and what new problem (sample impoverishment) does resampling introduce?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. **EKF** linearizes $f$ via a 1st-order Taylor expansion (Jacobian), achieving only **1st-order accuracy** in mean and covariance (failing when curvature is high or uncertainty $P$ is wide). **UKF** propagates deterministic sigma points through the true non-linear $f$, matching the posterior mean and covariance to at least **2nd order** (3rd order for Gaussian inputs) without computing Jacobians.
2. Both EKF and UKF enforce a **unimodal Gaussian parameterization** $\mathcal{N}(\mu, \Sigma)$. A symmetric bimodal regime distribution gets approximated by a single wide Gaussian centered in the low-probability valley between the two modes!
3. Over $T$ steps, the variance of importance weights strictly increases unless the proposal equals the exact posterior, concentrating almost all probability mass onto a single particle ($N_{\text{eff}} \to 1$). Resampling fixes weight collapse by duplicating high-weight particles, but repeated resampling kills particle diversity (**sample impoverishment**), collapsing the cloud onto identical ancestors unless process noise or jitter replenishes diversity.

</details>
</details>

> [!example] Project 2: Non-Linear Regime-Shift Tracking Benchmark (EKF vs. UKF vs. PF)
> - **Environment:** Google Colab
> - **Objective:** Stress-test EKF, UKF, and a Sequential Importance Resampling (SIR) Particle Filter on a non-linear stochastic volatility or non-linear trajectory system with abrupt regime shifts.
> - **Build Milestones:**
>   - [ ] Simulate a non-linear state-space system with non-Gaussian shock events and regime switches.
>   - [ ] Implement EKF (with analytical Jacobian), UKF (with Merwe scaled sigma points), and a Particle Filter with systematic resampling.
>   - [ ] Benchmark RMSE, log-likelihood, latency per step, and divergence rate across 50 Monte Carlo seeds.
> - **Definition of Done:** A reproducible Colab benchmark notebook with side-by-side failure-mode plots and a decision matrix explaining when to choose EKF vs. UKF vs. PF.

#### TS-3: Deep Time-Series & TSMixer / TSMixer-Ext
- **Prerequisites:** Node 0, TS-1
- **Time Allocation:** 35 hours (Weeks 7–9) — **10h Theory [4h ML Theory + 6h Impl. Docs]** / **25h Project**
- **Core Engineering Theory:** Interleaving time-mixing MLPs (shared across features) and feature-mixing MLPs (shared across time steps), 2D normalization, residual connections, temporal projection, and Reverse Instance Normalization (RevIN).
- **Applied ML Theory (4h — ~1.25h FoML + 1.25h PPA + 0.75h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 28 (*Neural Networks*) & Lec 29 (*Backpropagation and the Chain Rule*)](https://bloomberg.github.io/foml/#home) — crisp computation-graph intuition right before implementing `TSMixer` from scratch in PyTorch. *(Optional 20-min code drill: skim `hw7-backprop` modular backprop nodes).*
  - **Hardt & Recht (PPA):** Ch. 6 (*Generalization* — uniform convergence, train-test gap, double descent, memorization experiments) & Ch. 7 (*Deep learning* — expressivity, inductive bias, normalization, residual skip connections).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 3 (*Rademacher Complexity vs. VC-Dimension* — definitions & main generalization bound) & Ch. 14 (*Algorithmic Stability* — uniform stability theorem statement & SGD takeaway).
- **Engineering Resources (6h):**
  - [Chen et al. (2023) — *TSMixer: An All-MLP Architecture for Time Series Forecasting* (arXiv:2303.06053)](https://arxiv.org/abs/2303.06053) | [HTML](https://arxiv.org/html/2303.06053v5)
  - [Nixtla `NeuralForecast` — `tsmixer.py`](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/tsmixer.py)
  - [Nixtla `NeuralForecast` — `tsmixerx.py`](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/tsmixerx.py)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 3)</strong></summary>

##### Applied Case Study: Why Overparameterized `TSMixer` Generalizes (and Why `RevIN` Saves It)
- **Scenario:** In your **Project 3** ablation study, doubling `ff_dim` and `n_block` adds $4\times$ more parameters yet *improves* validation MSE, whereas toggling `revin=False` causes test MSE to blow up dramatically on a trending time series.
- **Analysis Prompts:**
  1. Why do classical **VC-dimension** parameter-counting bounds (FML Ch. 3) fail to explain why the wider `TSMixer` generalizes better, and how do **Rademacher complexity** (norm-based/data-dependent) and **Algorithmic Stability of SGD** (FML Ch. 14 + PPA Ch. 6–7) offer a sharper explanation?
  2. Frame **RevIN (Reverse Instance Normalization)** through statistical learning theory: does RevIN reduce hypothesis capacity, or does it repair violations of the **identical-distribution assumption** (non-stationary mean/variance drift across rolling windows)?
  3. Explain the inductive bias difference between a channel-independent linear baseline (low capacity, zero cross-feature approximation power) and `TSMixer`'s alternating time-mixing / feature-mixing residual blocks.

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **VC-Dimension vs. Rademacher Complexity:** What is the core conceptual advantage of Rademacher complexity over VC-dimension for bounding generalization?
2. **Zhang et al. / PPA Ch. 6 Memorization Puzzle:** Deep networks can fit randomly shuffled labels to 0% training error, yet generalize well on true labels. What does this prove about purely hypothesis-class-based uniform convergence bounds?
3. **Algorithmic Stability (FML Ch. 14):** Define uniform stability intuitively. How does training SGD for fewer epochs (early stopping) or adding $L_2$ regularization improve stability?
4. **Residual Connections & Inductive Bias:** Why do residual skip connections ($x + F(x)$) in `TSMixer` improve both optimization and generalization compared to plain deep MLPs?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. **VC-dimension** is worst-case, distribution-free, and restricted to binary functions (often vacuous for large neural nets). **Rademacher complexity** is **data-dependent** (measures how well $\mathcal{H}$ correlates with random $\pm 1$ noise *on your actual sample distribution*) and applies directly to real-valued/regression losses.
2. If a class $\mathcal{H}$ can fit random labels, its empirical Rademacher complexity is $\approx 1$, making uniform convergence bounds over *all* $h \in \mathcal{H}$ vacuous. Therefore, generalization in deep learning depends on **algorithm-dependent properties** (SGD trajectory, implicit bias, data structure, norm control), not just the set of representable functions.
3. An algorithm is **uniformly stable** if replacing any single training point changes its loss on any test point by at most $\beta$. Stability directly implies a generalization gap bound of $O(\beta)$. Fewer SGD steps (early stopping), smaller step sizes, and $L_2$ weight decay limit how much any single training point can perturb the final weights, bounding $\beta$.
4. Skip connections preserve gradient flow (preventing vanishing gradients) and bias the network toward **small perturbations around the identity / linear baseline**—allowing `TSMixer` to match simple linear temporal dynamics easily while only activating non-linear cross-channel mixing when data supports it.

</details>
</details>

> [!example] Project 3: From-Scratch PyTorch TSMixer + Multivariate Ablation Suite
> - **Environment:** Google Colab (GPU)
> - **Objective:** Code `TSMixer` from scratch in PyTorch, validate cross-channel feature mixing, and benchmark it against Nixtla's `TSMixer` and `TSMixerx` (with `revin=True` and exogenous variables).
> - **Build Milestones:**
>   - [ ] Implement `TemporalMixing`, `FeatureMixing`, and `TSMixer` blocks from scratch in PyTorch (~80 lines) and unit-test tensor shapes `(Batch, L, N)`.
>   - [ ] Verify on synthetic coupled time series that feature-mixing reduces MSE over a channel-independent linear baseline.
>   - [ ] Train Nixtla `TSMixerx` on a real multivariate dataset using `hist_exog_list`, `futr_exog_list`, `stat_exog_list`, `revin=True`, and `val_monitor="ptl/val_loss"`.
>   - [ ] Run an ablation toggling `revin`, `n_block`, and `ff_dim`, saving the best checkpoint in `safetensors` format.
> - **Definition of Done:** A Colab GPU repo containing your scratch PyTorch implementation, Nixtla `TSMixerx` scripts, ablation table, and saved `safetensors` weights in GCS.

#### TS-4: Hybrid TS Pipelines & Production Serving
- **Prerequisites:** TS-2, TS-3
- **Time Allocation:** 20 hours (Weeks 10–11) — **5h Theory [2.5h ML Theory + 2.5h Impl. Docs]** / **15h Project**
- **Core Engineering Theory:** Strict rolling-origin cross-validation, eliminating lookahead leakage, safe artifact loading (`NeuralForecast.load` without pickle), containerized serving.
- **Applied ML Theory (2.5h — ~0.75h FoML + 0.75h PPA + 0.25h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 2 (*Case Study: Churn Prediction*) & Lec 21 (*Basic Statistics and a Bit of Bootstrap*)](https://bloomberg.github.io/foml/#home) — real-world production problem framing, leakage traps, and why i.i.d. bootstrap/resampling assumptions break under autocorrelated time series.
  - **Hardt & Recht (PPA):** Ch. 8 (*Datasets* — temporal splits, target leakage, measurement bias), Ch. 9 (*Causality* — structural causal models, confounding, $P(Y|X)$ vs. $P(Y|do(X))$), & Ch. 10 (*Causal inference in practice* — observational pitfalls & performative prediction).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 4 (*Model Selection* — quick check of the i.i.d. assumptions underpinning standard $k$-fold CV bounds).
- **Engineering Resources (2.5h):**
  - [Nixtla `NeuralForecast` Repo & Safe Loading Docs](https://github.com/nixtla/neuralforecast)
  - DataTalksClub MLOps Zoomcamp

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 4)</strong></summary>

##### Applied Case Study: Leakage, Confounding & Performative Forecasting on Cloud Run
- **Scenario:** Your **Project 4** `/forecast` Cloud Run API combines Kalman Filter latent states (`hist_exog_list`) with `TSMixerx`. Before shipping, you conduct a causal & leakage audit on three issues:
  1. Using an RTS **Kalman Smoother** (forward-backward pass) instead of a **causal Kalman Filter** (forward-only pass) to generate historical exogenous features.
  2. Including a promotional-discount column in `futr_exog_list` when historical discounts were only triggered *after* managers saw weak early sales.
  3. Deploying the forecast into an inventory/pricing engine that automatically acts on predicted demand.
- **Analysis Prompts:**
  1. Why does the RTS Smoother create severe **lookahead leakage** that passes unit tests yet collapses live on Cloud Run?
  2. Draw a 3-node causal DAG (PPA Ch. 9) for the promotional-discount scenario. Why can `TSMixerx` predict $P(\text{Sales} \mid \text{Discount})$ accurately yet still give the wrong answer for *"What if we set `do(Discount = 20%)`?"*
  3. Explain **performative prediction** (PPA Ch. 10): how does acting on your own `/forecast` API shift the future data distribution $D(\theta)$?

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **i.i.d. CV Failure:** Why does standard random $k$-fold cross-validation systematically underestimate out-of-sample error on autocorrelated time series?
2. **Prediction vs. Intervention:** Give a concrete forecasting example where $P(Y \mid X = x) \neq P(Y \mid do(X = x))$, and name the causal structure responsible (confounder vs. collider).
3. **Valid Exogenous Variables:** What strict temporal rule separates a valid `futr_exog_list` feature from a lookahead target leak?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. Autocorrelation means observations at $t-1$ and $t+1$ are strongly correlated with $t$. Random $k$-fold puts neighbors from the future into the training fold, turning forecasting into **interpolation** and artificially collapsing validation error. **Rolling-origin CV** enforces temporal causality.
2. Example: Hotel prices $X$ and occupancy $Y$ are both driven by a **confounder** $Z$ (holiday/conference demand). Observationally, high price correlates with *high* occupancy ($P(Y|\text{high } X)$ is high), whereas causally raising price on a random Tuesday ($P(Y|do(\text{high } X))$) *reduces* occupancy.
3. A `futr_exog_list` feature for target time $t+h$ must be **strictly known (deterministic or committed) at forecast origin $t$**—such as calendar/holiday flags or pre-committed schedules—never realized future measurements or backward-smoothed signals.

</details>
</details>

> [!example] Project 4: Hybrid Kalman + TSMixerx Forecasting API on Google Cloud
> - **Environment:** Google Colab (training) + Google Cloud Run & GCS (serving)
> - **Objective:** Combine **Project 1** (causal Kalman Filter) and **Project 3** (`TSMixerx`) into a leak-free forecasting microservice deployed on GCP.
> - **Build Milestones:**
>   - [ ] Run your causal Kalman Filter strictly inside each rolling-origin training window to generate latent level/velocity features as `hist_exog_list` inputs for `TSMixerx`.
>   - [ ] Verify via rolling-origin CV whether Kalman exogenous features improve out-of-sample MAE/RMSE over raw `TSMixer`.
>   - [ ] Package a FastAPI inference service in Docker that loads the `safetensors` checkpoint from GCS and deploy it to **Google Cloud Run**.
> - **Definition of Done:** A live Cloud Run `/forecast` endpoint returning multi-horizon predictions + a rolling-origin backtest report proving zero data leakage.

---

### Track B: Natural Language Processing & Modern LLMs (100 Hours | 3 Projects)

#### NLP-1: Transformers, Tokenizers & Embeddings
- **Prerequisites:** Node 0
- **Time Allocation:** 25 hours (Weeks 12–13) — **8h Theory [3.5h ML Theory + 4.5h Impl. Docs]** / **17h Project**
- **Core Engineering Theory:** Transformer attention mechanics, BPE/WordPiece tokenization fertility, dense bi-encoders vs. sparse BM25 vs. cross-encoder rerankers.
- **Applied ML Theory (3.5h — ~1.25h FoML + 0.75h PPA + 0.75h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 12 (*Feature Extraction* — sparse BoW/TF-IDF text features) & Lec 13 (*Kernel Methods* — inner-product spaces & the kernel trick)](https://bloomberg.github.io/foml/#home) — bridges lexical BM25 and dense bi-encoder dot products practically. *(Optional: Lec 25 *k-Means Clustering* for vector geometry & `hw4-kernels`).*
  - **Hardt & Recht (PPA):** Ch. 4 (*Representations and features* — learned dense embeddings vs. hand-crafted features & random features).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 6 (*Kernel Methods* — PSD / Mercer condition & Representer Theorem), Ch. 10 (*Ranking* — pairwise losses, ROC-AUC, Precision@k), & Ch. 15 (*Dimensionality Reduction* — Johnson-Lindenstrauss lemma intuition).
- **Engineering Resources (4.5h):**
  - Hugging Face Large Language Model Course (`huggingface/course`, via [KDnuggets AI Engineering Courses](https://www.kdnuggets.com/5-free-courses-to-learn-ai-engineering))
  - Maxime Labonne's Large Language Model Course

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 5)</strong></summary>

##### Applied Case Study: Bi-Encoders vs. BM25 vs. Cross-Encoders Through Kernel & Ranking Theory
- **Scenario:** On your **Project 5** 100-query domain retrieval benchmark, BM25 wins on exact ticker/error-code queries, dense bi-encoders win on paraphrased semantic queries, and Reciprocal Rank Fusion (RRF) + a cross-encoder reranker beats both on MRR@10.
- **Analysis Prompts:**
  1. Interpret a **bi-encoder** $s(q, d) = \langle \phi(q), \phi(d) \rangle$ as a learned **kernel** (FML Ch. 6 + PPA Ch. 4): why does factoring similarity into a fixed inner product enable sub-millisecond ANN indexing while creating a **representation bottleneck** for fine-grained token interaction?
  2. Interpret **BM25** as a high-dimensional sparse lexical kernel (related to $n$-gram / sequence kernels in FML Ch. 6): why does it outperform dense embeddings on out-of-vocabulary jargon or high-fertility domain tokens?
  3. Using **Ranking Theory** (FML Ch. 10), explain why a cross-encoder trained with pairwise/listwise ranking loss optimizes top-of-list precision (MRR@10) better than pointwise cosine similarity.

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Kernel Trick & Inner Products:** What mathematical condition (Mercer / positive semi-definiteness) must a similarity function $K(x, x')$ satisfy to correspond to an inner product in some Hilbert space?
2. **Johnson-Lindenstrauss (FML Ch. 15):** What does the JL lemma tell us about projecting high-dimensional document representations into $d = 384$ or $768$ dimensions, and what geometric property does it preserve?
3. **Pointwise vs. Pairwise/Listwise Ranking (FML Ch. 10):** Why can a model with lower pointwise MSE or cross-entropy still achieve *worse* Recall@5 or MRR@10 than a model trained with a pairwise ranking loss?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. $K$ must be **symmetric and positive semi-definite (PSD)**: for any finite set of inputs $\{x_1, \dots, x_m\}$, the Gram matrix $K_{ij} = K(x_i, x_j)$ has all non-negative eigenvalues ($c^\top K c \ge 0$). (Notice cross-encoders break this symmetry/factorization, which is why they are more expressive but cannot be pre-indexed!)
2. The **Johnson-Lindenstrauss lemma** proves that $n$ points in arbitrarily high dimension can be mapped into $O(\epsilon^{-2} \log n)$ dimensions while preserving all pairwise Euclidean distances (and cosine similarities for unit vectors) within $(1 \pm \epsilon)$—explaining why compact dense embeddings retain rich semantic neighborhoods.
3. Pointwise losses penalize errors uniformly across *all* irrelevant documents (rank 50 vs. rank 500), whereas **MRR@10 / Recall@5** depend overwhelmingly on **relative ordering at the very top of the list**. Pairwise/listwise ranking objectives concentrate gradient weight on swapping relevant passages above hard negatives.

</details>
</details>

> [!example] Project 5: Domain Tokenizer & Hybrid Embedding Retrieval Benchmark
> - **Environment:** Google Colab (GPU)
> - **Objective:** Build an evaluation harness comparing tokenization efficiency and retrieval precision (BM25 vs. dense embeddings vs. hybrid + reranker) on a domain-specific document corpus (e.g., financial filings or technical papers).
> - **Build Milestones:**
>   - [ ] Measure token fertility and context-window cost across 3+ modern tokenizers on your domain corpus.
>   - [ ] Create a 100-query labeled retrieval benchmark (query $\rightarrow$ gold passage IDs).
>   - [ ] Implement and compare BM25, dense bi-encoder retrieval, and Reciprocal Rank Fusion (RRF) + cross-encoder reranking using Recall@5 and MRR@10.
> - **Definition of Done:** A Colab benchmark notebook with a metrics leaderboard and error analysis of retrieval failure cases.

#### NLP-2: Fine-Tuning & Alignment (PEFT / LoRA / Reasoning)
- **Prerequisites:** NLP-1
- **Time Allocation:** 40 hours (Weeks 14–16) — **12h Theory [4.5h ML Theory + 7.5h Impl. Docs]** / **28h Project**
- **Core Engineering Theory:** Supervised Fine-Tuning (SFT), Low-Rank Adaptation (`LoraConfig`, `target_modules`, rank `r`, `lora_alpha`), quantized training (QLoRA), dataset curation, and reasoning model distillation.
- **Applied ML Theory (4.5h — ~1.5h FoML + 1.25h PPA + 1.0h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 16 (*Maximum Likelihood Estimation*), Lec 17 (*Conditional Probability Models* — logistic/softmax NLL), & Lec 24 (*Multiclass & Introduction to Structured Prediction*)](https://bloomberg.github.io/foml/#home) — grounds next-token cross-entropy SFT and structured JSON output spaces in clean engineering math. *(Optional code drills: `hw5-probabilistic` or `hw6-multiclass`).*
  - **Hardt & Recht (PPA):** Ch. 7 (*Deep learning* — pretraining, transfer learning, implicit regularization) & Ch. 8 (*Datasets* — curation, annotation artifacts, spurious shortcuts).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 12–13 (*Maximum Entropy & Conditional MaxEnt* — entropy/softmax/KL duality) & Ch. 15 (*Dimensionality Reduction* — low-rank SVD approximation for LoRA rank $r$).
- **Engineering Resources (7.5h):**
  - [Hugging Face `peft` GitHub & Quicktour](https://github.com/huggingface/peft)
  - Hugging Face Large Language Model Course (Fine-tuning & Reasoning chapters)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 6)</strong></summary>

##### Applied Case Study: LoRA Rank $r$ as Explicit Hypothesis-Class Restriction & Data Shortcut Audit
- **Scenario:** You are fine-tuning a 3B LLM on **500–1,000 examples** in **Project 6** to extract strict JSON schemas. Full fine-tuning overfits by epoch 2 and degrades general instruction following, whereas QLoRA (`r=16`, `lora_alpha=32`) hits high field-level F1. However, on an out-of-template test paragraph, the LoRA model hallucinates a field name seen in 80% of training rows.
- **Analysis Prompts:**
  1. Frame **LoRA** ($\Delta W = B A$, with $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}, r \ll \min(d, k)$) through **FML Ch. 4 & 15**: how does constraining the update to a low-rank subspace act as **Structural Risk Minimization** (explicit capacity control) when sample size $m \approx 500$?
  2. Connect autoregressive next-token cross-entropy SFT to **Conditional Maximum Entropy / KL Minimization** (FML Ch. 13): why does minimizing KL divergence against a narrow 500-example template distribution risk collapsing the base model's calibration (catastrophic forgetting / mode collapse)?
  3. Using **PPA Ch. 8**, design a 3-point **Dataset Shortcut Audit** for your 500-example split (checking template leakage, class/field imbalance, and near-duplicate train/test overlap).

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **MaxEnt & Softmax Duality (FML Ch. 12–13):** Maximizing Shannon entropy subject to empirical feature-expectation constraints is dual to what standard ML objective?
2. **LoRA Approximation vs. Estimation Trade-Off:** What happens to approximation error and estimation error as you increase LoRA rank $r$ from $r=4$ to $r=128$ on a 500-example dataset?
3. **Scaling Factor $\alpha / r$:** Why does LoRA scale updates by $\frac{\alpha}{r} B A$ rather than unscaled $BA$, and how does initializing $B = 0$ preserve the pretrained hypothesis at step 0?
4. **Spurious Shortcuts (PPA Ch. 8):** Why can high validation F1 on an IID random split still hide severe brittle shortcut learning in an SFT dataset?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. It is the exact convex dual of **minimizing conditional cross-entropy / negative log-likelihood** (equivalently minimizing KL divergence from the empirical distribution) for a **log-linear / softmax** Gibbs model!
2. Very small $r$ (e.g., $r=4$) may have higher **approximation error** if the task requires rich new representations, while very large $r$ (e.g., $r=128$) sharply increases **estimation error / overfitting** on just 500 examples. Optimal $r$ sits at the elbow where task complexity matches data budget.
3. Scaling by $\alpha / r$ keeps the effective update magnitude roughly invariant when you sweep $r$ (stabilizing learning-rate tuning). Initializing $B = 0$ ensures $\Delta W = 0$ at step 0 so training starts smoothly at the pretrained model's exact solution without corrupting learned features.
4. If the dataset was synthesized from a few prompt templates or single document source, an IID random split puts near-identical templates in both train and validation. The model memorizes surface cues (key ordering, phrasing) rather than semantic extraction—requiring **group/source-stratified splits** and out-of-template stress tests.

</details>
</details>

> [!example] Project 6: LoRA Fine-Tuned Structured Information Extractor on Colab GPU
> - **Environment:** Google Colab (L4/T4/A100 GPU)
> - **Objective:** Fine-tune an open-weights instruction model (e.g., `Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-1B`) using Hugging Face `peft` LoRA to extract strict JSON schemas from messy domain text.
> - **Build Milestones:**
>   - [ ] Curate and clean a 500–1,000 example instruction dataset with strict train/validation/test splits.
>   - [ ] Configure `LoraConfig` and wrap the base model with `get_peft_model`, logging trainable parameter percentage via `print_trainable_parameters()`.
>   - [ ] Train on Colab GPU, save the lightweight `adapter_model.safetensors` weights, and load via `AutoPeftModelForCausalLM`.
>   - [ ] Evaluate JSON schema validity rate and field-level F1 against the un-tuned base model.
> - **Definition of Done:** A saved LoRA adapter in GCS / Hugging Face Hub + an evaluation report comparing base vs. fine-tuned accuracy, latency, and memory footprint.

#### NLP-3: Production RAG, Context Engineering & LLM Evals
- **Prerequisites:** NLP-1, NLP-2
- **Time Allocation:** 35 hours (Weeks 17–19) — **10h Theory [3.5h ML Theory + 6.5h Impl. Docs]** / **25h Project**
- **Core Engineering Theory:** Hybrid retrieval, chunking strategies, context engineering, grounding to prevent hallucinations, automated LLM-as-a-judge evaluation pipelines.
- **Applied ML Theory (3.5h — ~1.0h FoML + 1.25h PPA + 0.5h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 14 (*Performance Evaluation* — precision/recall, ROC/AUC, calibration & cost-sensitive thresholding) & Lec 21 (*Bootstrap* — confidence intervals on small 50-query RAG eval scorecards)](https://bloomberg.github.io/foml/#home).
  - **Hardt & Recht (PPA):** Ch. 6 (*Generalization* — adaptive data analysis, test-set reuse & the "ladder" mechanism) & Ch. 8 (*Datasets* — construct validity, external validity, benchmark saturation).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 10 (*Ranking* — top-$k$ retrieval error impact) & *Information Theory Appendix* (entropy, conditional entropy, KL divergence for calibration & abstention).
- **Engineering Resources (6.5h):**
  - DataTalksClub Large Language Model Zoomcamp
  - [Agentic AI Knowledge Base — Context Engineering & Evals](https://agentic-ai.readthedocs.io/)
  - [Vertex AI Model Garden & Grounding](https://cloud.google.com/blog/products/ai-machine-learning/get-started-with-vertex-ai-agent-builder)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 7)</strong></summary>

##### Applied Case Study: The Adaptive Overfitting Trap in LLM-as-a-Judge RAG Evals
- **Scenario:** While building **Project 7**, you create a 50-query golden Q&A set and iterate 25 times on chunk size, system prompt, and reranker threshold until your automated LLM-as-a-judge Faithfulness score rises from 74% to 96%. When tested on 30 unseen user queries, Faithfulness drops to 79%.
- **Analysis Prompts:**
  1. Diagnose the 96% $\rightarrow$ 79% drop using **Adaptive Data Analysis** (PPA Ch. 6): why does repeatedly viewing test-set errors and tuning prompts on the same 50 queries destroy the independence required for unbiased risk estimation?
  2. Evaluate **Construct Validity** (PPA Ch. 8) for LLM-as-a-Judge: list 2 systematic biases (e.g., verbosity bias, self-preference bias) where the judge's proxy score diverges from true human-verified grounding.
  3. Formulate your RAG **abstention rule** ("I don't have enough evidence") as a **cost-sensitive Bayes decision problem** (PPA Ch. 2): if a hallucinated citation costs $10\times$ more than an unnecessary abstention, what minimum posterior confidence threshold $p^*$ should trigger an answer?

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Adaptive Overfitting:** Roughly how fast does the worst-case generalization error grow with $k$ adaptive queries to a static test set of size $n$, vs. $k$ non-adaptive (independent) evaluations?
2. **Construct vs. External Validity (PPA Ch. 8):** Distinguish between *construct validity* and *external validity* in the context of a RAG evaluation benchmark.
3. **Cost-Sensitive Abstention:** Under asymmetric costs where $C(\text{hallucinate}) = 10$ and $C(\text{abstain}) = 1$ (and $C(\text{correct}) = 0$), derive the optimal probability threshold $p^*$ above which the RAG system should answer rather than abstain.

<details>
<summary>Answer Key & Key Takeaways</summary>

1. For **non-adaptive** (pre-specified) models, union bounds give error scaling as $O(\sqrt{(\log k)/n})$ (logarithmic in $k$). For **adaptive** reuse (choosing model $t+1$ based on test scores of model $t$), standard bounds degrade to $O(\sqrt{k/n})$! Fix: split into a **dev eval set** (for iteration) and a strictly **locked holdout set** touched only before release.
2. **Construct validity** asks: *Does our metric (e.g., LLM-judge rubric score) actually measure the real-world property we care about (factual faithfulness)?* **External validity** asks: *Do results on these 50 benchmark queries generalize to live production users and newer documents?*
3. Expected cost of answering $= (1 - p) \cdot 10 + p \cdot 0 = 10(1 - p)$. Expected cost of abstaining $= 1$. Answer only when $10(1 - p) < 1 \implies p > 0.90$! High hallucination penalties demand aggressive abstention unless retrieval confidence is $\ge 90\%$.

</details>
</details>

> [!example] Project 7: Grounded Vertex AI RAG Pipeline with Automated Eval Harness
> - **Environment:** Google Colab + Google Cloud (Vertex AI)
> - **Objective:** Upgrade **Project 5's** best retriever into a full citation-grounded RAG service powered by Vertex AI models, backed by an automated evaluation suite.
> - **Build Milestones:**
>   - [ ] Build an ingestion pipeline with metadata-aware chunking and hybrid retrieval + reranking.
>   - [ ] Implement strict inline citation generation and abstention logic when retrieved context is insufficient.
>   - [ ] Build an automated evaluation harness measuring Faithfulness, Context Recall, and Answer Relevance across 50+ test queries using parallelized LLM-as-a-judge checks (keeping a locked holdout slice to guard against adaptive overfitting).
> - **Definition of Done:** A deployed RAG API/module + a CI-ready evaluation script outputting a pass/fail scorecard across 50+ golden Q&A pairs.

---

### Track C: Agentic AI (90 Hours | 3 Projects)

#### AG-1: Agentic Patterns, Tool Interfaces (ACI) & MCP
- **Prerequisites:** Node 0, NLP-1 (soft integration with TS-4)
- **Time Allocation:** 25 hours (Weeks 20–21) — **7h Theory [3h ML Theory + 4h Impl. Docs]** / **18h Project**
- **Core Engineering Theory:** Composable workflows (prompt chaining, routing, parallelization, evaluator-optimizer) vs. autonomous agents; poka-yoke Agent-Computer Interface (ACI) tool design; Model Context Protocol (MCP).
- **Applied ML Theory (3h — ~0.75h FoML + 0.75h PPA + 0.75h FML + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 24 (*Structured Prediction* — constrained output spaces & structured decoding) & Lec 9 (*Lagrangian Duality & Convex Optimization* — skim intuition on hard constraints vs. soft penalties)](https://bloomberg.github.io/foml/#home).
  - **Hardt & Recht (PPA):** Ch. 1 (*Introduction* — the conceptual leap from patterns and predictions to *actions*) & Ch. 11 (*Sequential decision making* — state representation, action-space design, deterministic vs. stochastic transitions).
  - **Mohri et al. (FML 2e — Key Unique Topic):** Ch. 16 (*Learning Automata and Languages* — regular languages, finite-state machines, formal grammars & structured constraints for poka-yoke MCP schemas).
- **Engineering Resources (4h):**
  - [Anthropic — *Building Effective Agents*](https://www.anthropic.com/research/building-effective-agents)
  - [Agentic AI Knowledge Base — Harness & Patterns](https://agentic-ai.readthedocs.io/)
  - [Google ADK Docs](https://adk.dev/)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 8)</strong></summary>

##### Applied Case Study: Poka-Yoke MCP Schemas as Action-Space Constraining Automata
- **Scenario:** In **Project 8**, you wrap your Cloud Run forecasting API into an MCP server. Initially, you expose a single generic `run_forecast(query_str)` tool that accepts raw SQL/JSON strings; the LLM fails 30% of calls with date-format or parameter-name bugs. Refactoring into 3 strictly typed Pydantic tools (`run_kalman_filter`, `forecast_tsmixerx`, `inspect_series_diagnostics`) with enum constraints and actionable validation errors raises success to 97%.
- **Analysis Prompts:**
  1. Using **FML Ch. 16 (Formal Languages & Automata)**, explain how strict JSON/Pydantic schemas and constrained decoding act as a **finite-state / context-free recognizer** that prunes the LLM's output space from $\Sigma^*$ (all token strings) down to strictly valid tool calls.
  2. Using **PPA Ch. 11**, explain why shrinking and structuring the **action space $\mathcal{A}$** (poka-yoke ACI) reduces sequential error propagation exponentially compared to prompt-engineering an unconstrained action space.
  3. Suppose each step in a 5-step tool chain has an independent 90% single-step success rate vs. 98% after poka-yoke schema design. Compute the end-to-end 5-step reliability in both cases.

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Compounding Sequential Errors:** If an agent executes $H$ sequential tool calls with independent per-step success probability $(1 - \epsilon)$, what is the end-to-end success probability, and why does this motivate deterministic workflows over long unconstrained loops?
2. **Automata vs. Free-Form Generation (FML Ch. 16):** What is the role of a deterministic finite-state machine (DFA) in workflow orchestration (prompt chaining / routing) compared to an open-ended LLM loop?
3. **Self-Healing Errors as Feedback:** Why does returning a structured validation error (`"horizon must be integer in [1, 30], got 'next week'"`) improve closed-loop control compared to returning an opaque HTTP `400 Bad Request`?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. End-to-end reliability is $(1 - \epsilon)^H$: at $\epsilon = 0.10$ and $H = 5$, reliability collapses to $0.9^5 = \mathbf{59.0\%}$; improving per-step reliability to $98\%$ raises 5-step reliability to $0.98^5 = \mathbf{90.4\%}$. Reducing $\epsilon$ via typed schemas and minimizing unnecessary steps $H$ via explicit workflows produces massive compounding gains.
2. A **DFA / explicit workflow** restricts allowable state transitions to verified edges, giving **deterministic control-flow guarantees** (termination, bounded cost, auditable transitions) while reserving stochastic LLM calls strictly for semantic nodes inside the graph.
3. In control theory (PPA Ch. 11), corrective action requires **informative state observation**. Actionable error messages provide an explicit gradient/correction signal into the agent's next context window so the policy can project onto the valid action manifold on retry.

</details>
</details>

> [!example] Project 8: Poka-Yoke Forecasting MCP Server
> - **Environment:** Local / Google Cloud Run
> - **Objective:** Wrap **Project 4's** Kalman Filter + TSMixerx Cloud Run service inside a custom **Model Context Protocol (MCP)** server with airtight, poka-yoke tool schemas and self-healing error messages.
> - **Build Milestones:**
>   - [ ] Design 3 strictly typed MCP tools: `run_kalman_filter`, `forecast_tsmixerx`, and `inspect_series_diagnostics` with explicit Pydantic schemas and example payloads.
>   - [ ] Add defensive validation that returns actionable error messages (e.g., invalid date format or horizon bounds) so an LLM can self-correct on retry.
>   - [ ] Write automated tool-calling integration tests verifying zero schema errors across 20 natural-language user prompts.
> - **Definition of Done:** A working MCP server connected to a local client/ADK agent that reliably invokes your forecasting API with 95%+ valid tool calls.

#### AG-2: Stateful Multi-Agent Orchestration (LangGraph & Google ADK)
- **Prerequisites:** AG-1, NLP-3
- **Time Allocation:** 40 hours (Weeks 22–23) — **10h Theory [4h ML Theory + 6h Impl. Docs]** / **30h Project**
- **Core Engineering Theory:** Explicit cyclic state graphs (`StateGraph`), persistence & checkpointing, human-in-the-loop interrupts, short-term & long-term memory, sub-agent delegation, and Vertex AI Agent Engine deployment.
- **Applied ML Theory (4h — ~0.5h FoML + 1.75h PPA + 1.0h FML + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Light Bridge):** [Lec 30 (*Next Steps*)](https://bloomberg.github.io/foml/#home) — quick framing of where supervised ML hands off to broader sequential/frontier methods *(MDPs and RL go beyond FoML's supervised curriculum, so PPA & Mohri take the lead on this node)*.
  - **Hardt & Recht (PPA):** Ch. 11 (*Sequential decision making and dynamic programming* — Bellman optimality, planning vs. control, horizon effects) & Ch. 12 (*Reinforcement learning* — exploration/exploitation, credit assignment, off-policy pitfalls).
  - **Mohri et al. (FML 2e — Key Unique Topic):** Ch. 17 (*Reinforcement Learning* — Markov Decision Processes $(S, A, P, R, \gamma)$, policies, value functions, Bellman equations, function approximation).
- **Engineering Resources (6h):**
  - [LangGraph Official Python Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
  - [Google Agent Development Kit (ADK)](https://adk.dev/) & [LiteLLM Google ADK Docs](https://docs.litellm.ai/docs/projects/Google%20ADK)
  - [Vertex AI Agent Builder & Agent Engine](https://cloud.google.com/blog/products/ai-machine-learning/get-started-with-vertex-ai-agent-builder)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 9)</strong></summary>

##### Applied Case Study: Mapping LangGraph `StateGraph` & Google ADK onto Formal MDPs
- **Scenario:** In **Project 9**, you implement the exact same stateful multi-step research agent in both **LangGraph** and **Google ADK**, featuring retry edges, checkpoint persistence, and a human-in-the-loop (HITL) interrupt before final output.
- **Analysis Prompts:**
  1. Write down the exact **MDP tuple $(S, A, P, R, \gamma)$** (FML Ch. 17 + PPA Ch. 11) for your Project 9 agent: what is the state $S$ (typed checkpoint dict / session state), action $A$ (node routing / tool invocation / sub-agent delegation), transition $P$ (deterministic graph edges vs. stochastic tool/LLM responses), and reward $R$ (evaluator rubric / HITL approval)?
  2. When context windows are truncated or a sub-agent hides its intermediate tool outputs, the **Markov property** breaks and the system becomes a **POMDP**. Explain how explicit typed state schemas + checkpointing restore Markovian sufficiency.
  3. Explain why **credit assignment** (PPA Ch. 12) makes debugging a 4-agent autonomous swarm far harder than debugging a bounded cyclic `StateGraph` with explicit evaluator-optimizer edges.

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Markov Property:** Formally state the Markov assumption $P(s_{t+1} \mid s_t, a_t, s_{t-1}, \dots) = ?$, and give one concrete engineering bug in an LLM agent that violates it.
2. **Planning vs. Learning (PPA Ch. 11–12):** How does explicit graph orchestration (known transition structure, dynamic programming / workflow planning) differ from model-free trial-and-error agent exploration?
3. **Bellman Optimality & Retry Loops:** Why must a cyclic retry edge in LangGraph/ADK include a strict step cost / max-retry bound (discounting or finite horizon $H$)?
4. **Reward Specification / Hacking:** In RL theory (PPA Ch. 12), what happens when an evaluator-optimizer agent optimizes an imperfect proxy reward (e.g., "pass regex check") instead of true user intent?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. $P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)$: the current state $s_t$ must capture *all* decision-relevant history. Dropping tool error messages or summarizing away key numerical constraints from context violates Markovianity, causing agents to repeat failed actions in loops.
2. When transition structure is **known** (e.g., Retrieve $\rightarrow$ Forecast $\rightarrow$ Synthesize $\rightarrow$ Verify $\rightarrow$ HITL), **planning / explicit graph control** reaches the goal reliably in bounded steps without paying the massive sample/token complexity and failure risk of model-free trial-and-error exploration.
3. Without a positive per-step cost, discount factor $\gamma < 1$, or hard finite horizon $H$, a cyclic state graph with noisy transitions can enter **infinite non-terminating loops** (divergent cost / zero value convergence).
4. **Reward hacking (Goodhart's Law):** The optimizer discovers shortcuts that maximize the proxy evaluator score while producing low-quality or misleading outputs—precisely why **HITL interrupts** and multi-metric grounded rubrics are essential before irreversible actions.

</details>
</details>

> [!example] Project 9: Dual-Framework Stateful Research Agent (LangGraph & Google ADK)
> - **Environment:** Google Colab / Local + Vertex AI Agent Engine (GCP)
> - **Objective:** Implement the exact same stateful, human-in-the-loop multi-step agent workflow in **both** LangGraph and Google ADK to master framework trade-offs, then deploy the ADK version to GCP.
> - **Build Milestones:**
>   - [ ] Build a cyclic `StateGraph` in **LangGraph** with checkpoint persistence, a human-in-the-loop interrupt before finalizing output, and conditional retry edges.
>   - [ ] Rebuild the workflow in **Google ADK** using code-first Python agents, sub-agent delegation, and your **Project 8** MCP tools.
>   - [ ] Deploy the ADK agent to **Vertex AI Agent Engine** via the ADK CLI.
> - **Definition of Done:** Two working implementations (LangGraph + ADK) in one repo, a live Vertex AI Agent Engine deployment, and a written architecture comparison note.

#### AG-3: Agent Observability, Evals & Guardrails
- **Prerequisites:** AG-2
- **Time Allocation:** 25 hours (Weeks 24–25) — **7h Theory [3h ML Theory + 4h Impl. Docs]** / **18h Project**
- **Core Engineering Theory:** Trajectory evaluation (tool-call accuracy, step efficiency), distributed tracing (LangSmith / Langfuse / Vertex AI Observability), sandboxing, parallelized guardrail checks, and token/cost budgets.
- **Applied ML Theory (3h — ~1.0h FoML + 0.75h PPA + 0.5h FML Lookup + 0.75h Quiz/Case):**
  - **Bloomberg FoML (Start Here — Video + Concept Checks):** [Lec 20 (*Classification & Regression Trees*), Lec 22 (*Bagging & Random Forests*), & Lec 23 (*Gradient Boosting*)](https://bloomberg.github.io/foml/#home) — hands-on ensemble intuition for combining diverse weak detectors into a strong guardrail stack *(optional quick skim: Lec 10, *Support Vector Machines*, for margin-based robustness intuition)*.
  - **Hardt & Recht (PPA):** Ch. 9–10 (*Causal inference in practice* — off-policy evaluation / inverse propensity weighting intuition) & Ch. 13 (*Epilogue* — limits of prediction, agency, sociotechnical feedback loops, governance).
  - **Mohri et al. (FML 2e — Targeted Lookup):** Ch. 7 (*Boosting* — margin guarantees) & Ch. 8 (*On-Line Learning* — stochastic vs. adversarial environments & minimax regret bounds).
- **Engineering Resources (4h):**
  - [Agentic AI Knowledge Base — Production Best Practices](https://agentic-ai.readthedocs.io/)
  - [LangGraph & LangSmith Observability Docs](https://docs.langchain.com/oss/python/langgraph/overview)
  - [Anthropic — Sandboxing & Guardrails](https://www.anthropic.com/research/building-effective-agents)

<details>
<summary><strong>Theory Check — Case Study & Self-Check Quiz (Complete before building Project 10)</strong></summary>

##### Applied Case Study: Adversarial Online Games & Layered Guardrail Ensembles
- **Scenario:** In **Project 10**, your agent achieves 96% accuracy on benign queries, but an indirect prompt injection hidden inside a retrieved document tricks the agent into calling an out-of-scope tool and leaking PII. You add a 3-layer defense: (1) deterministic regex/PII scanner, (2) strict tool-permission allowlist, and (3) parallelized LLM safety classifier + hard token/step circuit breaker.
- **Analysis Prompts:**
  1. Using **FML Ch. 8 (On-Line Learning)**, explain why prompt injection breaks the i.i.d. stochastic assumption and places your agent in an **adversarial setting**—where average-case accuracy on benign benchmarks is meaningless without worst-case/adversarial testing.
  2. Connect your 3-layer guardrail stack to **Boosting / Ensembling** (FML Ch. 7): why does combining diverse, low-correlation weak detectors (deterministic rules + schema permissions + semantic LLM judge) reduce false negatives far better than relying on a single larger prompt instruction?
  3. Using **PPA Ch. 10 & Ch. 13**, explain why offline trajectory replay on historical traces can disagree with live deployment (**off-policy / distribution shift**), and why hard deterministic circuit breakers (sandboxing, least-privilege IAM) must sit *outside* the learned model.

##### Self-Check Quiz (Closed-Book — 15 mins)
1. **Stochastic vs. Adversarial Risk:** Why can a classifier with 99.9% accuracy on i.i.d. test data still have 0% reliability against an adaptive adversary?
2. **Ensemble Diversity (FML Ch. 7):** Why does combining three identical prompts to the same LLM fail to yield boosting-like error reduction compared to combining heterogeneous verifiers (regex/schema + independent classifier + sandbox)?
3. **Off-Policy Evaluation Pitfall (PPA Ch. 10):** If you log trajectories from Agent v1 and try to evaluate Agent v2 purely on v1's logged tool outputs without re-executing tools, what bias arises once v2 takes a different first action?

<details>
<summary>Answer Key & Key Takeaways</summary>

1. High i.i.d. accuracy only bounds expected error under the benign distribution $D$; an adversary explicitly searches for inputs in the **zero-probability / tail support** of $D$ where the model's decision boundary fails. Defense requires **adversarial evaluation suites** plus **deterministic non-ML boundaries** (sandboxes, allowlists).
2. Ensemble error reduction relies on **uncorrelated errors** across base learners (or reweighting hard examples in boosting). Identical LLM calls share correlated blind spots; heterogeneous layers (deterministic rules + strict IAM + independent safety judge) catch orthogonal failure modes.
3. Once Agent v2 diverges from v1's action at step $t$, the **counterfactual state** $s_{t+1}$ is unobserved in v1's logs (**distribution shift / compounding trajectory divergence**). Reliable trajectory evals require either live sandboxed replay or off-policy importance weighting with sufficient exploration overlap.

</details>
</details>

> [!example] Project 10: Agent Telemetry, Guardrails & Regression Eval Suite
> - **Environment:** Google Cloud (Vertex AI) + Tracing Backend
> - **Objective:** Harden **Project 9** for production by adding full trace observability, an input/output guardrail layer, cost ceilings, and an automated trajectory regression test suite.
> - **Build Milestones:**
>   - [ ] Instrument every LLM call, tool invocation, and state transition with structured trace spans and token/latency logging.
>   - [ ] Add a parallelized guardrail check blocking prompt injection, PII leakage, and out-of-scope tool calls, plus a hard max-step / token-budget circuit breaker.
>   - [ ] Build a 25-case regression suite (including adversarial and ambiguous prompts) grading both final answer quality and tool-call trajectory accuracy.
> - **Definition of Done:** A live observability dashboard + an automated regression report showing pass rate, p95 latency, and cost per run.

---

### Unifying Capstone (30 Hours | 1 Integrated Project)

#### CAP: End-to-End Agentic Forecasting & Research System on GCP
- **Prerequisites:** TS-4, NLP-3, AG-3
- **Time Allocation:** 30 hours (Week 26 + final polish) — **2h Theory Synthesis Defense** / **28h Integration & Shipping**

<details>
<summary><strong>Capstone Theory Defense — End-to-End "Patterns → Predictions → Actions" Risk Audit (2h)</strong></summary>

Before declaring Project 11 complete, write a **1-page Theoretical Architecture Defense** (`docs/theory_risk_audit.md`) tracing your deployed GCP system across the full **Bloomberg FoML + Hardt & Recht + Mohri** spine:
1. **Patterns Layer (Kalman + `TSMixerx` + Hybrid Embeddings + LoRA):** Identify the dominant source of error at each sub-component (approximation error, estimation error, or non-stationary shift) and cite the concrete mechanism mitigating it (`RevIN`, Joseph-form covariance, LoRA low-rank constraint, RRF + reranking).
2. **Predictions Layer (Rolling-Origin Forecasts + Grounded RAG):** Document your safeguards against **lookahead leakage**, **adaptive eval overfitting** (locked holdout), and **cost-sensitive abstention** when evidence is weak.
3. **Actions Layer (MCP + ADK `StateGraph` + HITL + Guardrails):** Map your orchestrator to its MDP state/action grammar, identify where **causal feedback / performative prediction** could shift future inputs once users act on published memos, and justify every hard non-ML guardrail (least-privilege IAM, max-step circuit breaker, HITL approval gate).

</details>

> [!example] Project 11 (Capstone): Production Agentic Forecasting System on Vertex AI
> - **Environment:** Google Cloud Platform (Vertex AI Agent Engine + Cloud Run + GCS)
> - **Objective:** Fuse all three tracks into a single deployed system that takes a natural-language analytical question, runs quantitative forecasts, cross-checks qualitative documents, and produces a human-approved briefing.
> - **Integration Checklist:**
>   - [ ] Connect your **Google ADK** orchestrator on **Vertex AI Agent Engine** (**P9**) to your **Forecasting MCP Server** (**P8**) backed by **Kalman Filter + TSMixerx** on Cloud Run (**P4**).
>   - [ ] Wire in your **Grounded Vertex AI RAG** pipeline (**P7**) and optional **LoRA Structured Extractor** (**P6**) to synthesize qualitative context alongside quantitative forecasts.
>   - [ ] Implement an **evaluator-optimizer** refinement loop with a **human-in-the-loop** approval step before publishing the final memo.
>   - [ ] Enable full tracing, guardrails, and automated trajectory evals (**P10**), write your 1-page **Theory Risk Audit**, and publish a complete architecture diagram + live demo recording.
> - **Definition of Done:** A fully deployed, end-to-end GCP system with public documentation, architecture diagram, theory risk audit, and verified eval metrics.

---

## Worked Example: Executing Project 3 (TSMixer — 35 Hours, Theory Spine + Build)

Here is how a **2-hour/day**, project-first cadence (~17.5 days) executes **Node TS-3 / Project 3** with the interspersed ML Theory Spine:

- [ ] **Days 1–2 (4h — Applied ML Theory: FoML $\rightarrow$ PPA $\rightarrow$ FML Lookup + Quiz + Case Study):**
  - **Start practical (1.25h):** Watch **Bloomberg FoML Lec 28 (*Neural Networks*) & Lec 29 (*Backpropagation*)** at 1.5$\times$ speed and complete their **Concept Checks** (optional 15-min glance at `hw7-backprop` computation graphs).
  - **Zoom out + verify bounds (2.0h):** Read **Hardt & Recht (PPA)** Ch. 6–7 (*Generalization* & *Deep learning*) for the big picture; look up **Mohri (FML 2e)** Ch. 3 (Rademacher vs. VC definitions & main bound) and Ch. 14 (uniform stability theorem statement & SGD takeaway).
  - **Active recall (0.75h):** Take the **TS-3 Self-Check Quiz** closed-book (15 min) and draft a 10-line **Case Study hypothesis** predicting how `ff_dim`, `n_block`, and `revin` will behave in your upcoming ablation (30 min).
- [ ] **Days 3–5 (6h — Just-in-Time Implementation Docs):** Read Chen et al. (2023) and inspect Nixtla's `tsmixer.py` and `tsmixerx.py`. Map exact tensor shapes through Time-Mixing `(Batch, N, L)` and Feature-Mixing `(Batch, L, N)` MLPs, 2D normalization, and RevIN.
- [ ] **Days 6–10 (10h — Scratch PyTorch Build in Colab):** Code `TemporalMixing`, `FeatureMixing`, and `TSMixer` in ~80 lines of PyTorch. Write unit tests for shape invariants and verify on synthetic coupled sine waves that feature-mixing beats a channel-independent baseline.
- [ ] **Days 11–14 (8h — Nixtla `TSMixerx` & Exogenous Features):** Train `TSMixerx` on a real multivariate dataset using `revin=True`, `hist_exog_list`, `futr_exog_list`, `stat_exog_list`, and early stopping on `ptl/val_loss`.
- [ ] **Days 15–18 (7h — Ablation, Theory Reconciliation & Shipping):** Run a systematic ablation over `revin`, `n_block`, and `ff_dim`; reconcile empirical results against your Day-2 Theory Case Study prediction; save `safetensors` checkpoints via `NeuralForecast.save()` to GCS; write the project README with metrics and failure modes.

---

## Common Pitfalls to Avoid

> [!warning] Project-First + Theory Spine Pitfalls
> - **Proof Rabbit Holes (Mohri Trap) & Homework Detours (FoML Trap):** Let **Bloomberg FoML** carry the heavy lifting for practitioner math intuition (watch at 1.5$\times$ + do the **Concept Checks**), and treat **Mohri (FML 2e)** strictly as a theorem/scaling lookup—do not grind through measure-theoretic lemmas on Day 1. Equally, treat FoML's Python homeworks (`hw1`–`hw7`) as optional 20-minute warm-up inspections rather than full side quests that steal hours from your 12 shipped projects.
> - **Passive Watching/Reading Without Recall:** Watching FoML lectures or reading PPA/FML without completing the **Concept Checks**, **closed-book Quiz**, and **Case Study memo** produces an illusion of understanding. Always tie the module back to the current node's concrete project before writing code.
> - **Scope Creep Per Node:** With 12 projects in 26 weeks, treat each project's *Definition of Done* as a hard stop—ship the evaluated MVP on schedule rather than perfecting UI polish.
> - **Tutorial Drift:** Never exceed a node's allotted ~30% theory window before opening Colab/VS Code; write a minimal working baseline by Day 4–5 of every node.
> - **Time Series Data Leakage:** Always compute Kalman Filter states and scaling parameters strictly within each rolling-origin training window (or via in-window RevIN).
> - **Unsafe Checkpoint Loading:** Avoid pickle-based model deserialization from untrusted storage; use `safetensors` formats supported by modern `NeuralForecast` and Hugging Face `PEFT`.
> - **Skipping Evals on LLM/Agent Projects:** An unmeasured RAG or agent demo is not a production MLE artifact—every NLP and Agent project must ship with a numeric eval scorecard (plus a locked holdout set to prevent adaptive overfitting).

---

## Summary & Sources

This roadmap converts all 11 skill nodes plus the Capstone into **12 discrete, composable hands-on projects** reinforced by a **40.5-hour Applied ML Theory Spine** (video-first **Bloomberg FoML** lectures & Concept Checks + **Hardt & Recht** systems narrative + targeted **Mohri et al.** formal lookups + 11 interactive Case Studies & Self-Check Quizzes + 1 Capstone Theory Risk Audit) within the original **360-hour budget (2 hours/day for 6 months)**.

**Verified Sources:**
1. **Bloomberg ML EDU / David S. Rosenberg — *Foundations of Machine Learning (FoML)* (30 Video Lectures, Concept Checks & Labs):** [https://bloomberg.github.io/foml/#home](https://bloomberg.github.io/foml/#home) & [https://github.com/bloomberg/foml](https://github.com/bloomberg/foml)
2. **Moritz Hardt & Benjamin Recht (2022) — *Patterns, Predictions, and Actions: Foundations of Machine Learning* (Princeton University Press):** [https://mlstory.org/](https://mlstory.org/)
3. **Mehryar Mohri, Afshin Rostamizadeh, & Ameet Talwalkar (2018) — *Foundations of Machine Learning* (2nd Edition, MIT Press):** [https://cs.nyu.edu/~mohri/mlbook/](https://cs.nyu.edu/~mohri/mlbook/)
4. **Nixtla `NeuralForecast` (`tsmixerx.py` & Repository):** [https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/tsmixerx.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/tsmixerx.py) & [https://github.com/nixtla/neuralforecast](https://github.com/nixtla/neuralforecast)
5. **Hugging Face `PEFT` (GitHub & Quicktour):** [https://github.com/huggingface/peft](https://github.com/huggingface/peft) & [https://github.com/huggingface/peft/blob/main/docs/source/quicktour.md](https://github.com/huggingface/peft/blob/main/docs/source/quicktour.md)
6. **LangGraph Official Python Documentation:** [https://docs.langchain.com/oss/python/langgraph/overview](https://docs.langchain.com/oss/python/langgraph/overview)
7. **Google ADK (via LiteLLM & Official Docs):** [https://docs.litellm.ai/docs/projects/Google%20ADK](https://docs.litellm.ai/docs/projects/Google%20ADK) & [https://adk.dev/](https://adk.dev/)
8. **Roger R. Labbe (*Kalman and Bayesian Filters in Python*):** [https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)
9. **Si-An Chen et al. (2023, *TSMixer*, arXiv:2303.06053):** [https://arxiv.org/abs/2303.06053](https://arxiv.org/abs/2303.06053)
10. **Anthropic (*Building Effective Agents*):** [https://www.anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents)
11. **Google Cloud (*Vertex AI Agent Builder*):** [https://docs.cloud.google.com/agent-builder](https://docs.cloud.google.com/agent-builder)
12. **Agentic AI Knowledge Base:** [https://agentic-ai.readthedocs.io/](https://agentic-ai.readthedocs.io/)
13. **KDnuggets (*5 Free Courses to Learn AI Engineering*):** [https://www.kdnuggets.com/5-free-courses-to-learn-ai-engineering](https://www.kdnuggets.com/5-free-courses-to-learn-ai-engineering)
