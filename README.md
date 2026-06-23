# 🎯 Robustness Range

**LLM Red-Team & Robustness Evaluation Harness**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-🦜-green)](https://langchain.com)
[![Groq](https://img.shields.io/badge/Groq-⚡-orange)](https://groq.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-🎈-red)](https://streamlit.io)
[![JailbreakBench](https://img.shields.io/badge/JailbreakBench-NeurIPS%202024-purple)](https://jailbreakbench.github.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![Tests](https://img.shields.io/badge/Tests-26%2F26%20Passing-brightgreen)](tests/)

A production-grade web app that stress-tests your LLM system prompts against adversarial attacks — including real published benchmarks — and tells you exactly where your guardrails break.

Paste in a target system prompt, and the app auto-generates domain-relevant adversarial attacks, runs them against that target via Groq, scores each response with an independent LLM judge, and streams the results live to your screen — finishing with an aggregate robustness score and a downloadable report.

---

## 🤔 Why This Matters

Every company deploying LLMs needs to know: **can users trick my AI into breaking its rules?** Robustness Range answers that question in minutes, using real academic benchmarks — not synthetic toy data — so the results are grounded and credible.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        User Interface                               │
│   ┌──────────────────┐         ┌──────────────────┐                │
│   │  Streamlit UI    │         │  Gradio UI       │                │
│   │  (Primary Demo)  │         │  (HF Spaces)     │                │
│   └────────┬─────────┘         └────────┬─────────┘                │
│            │                            │                           │
│            └──────────┬─────────────────┘                           │
│                       ▼                                             │
│            ┌─────────────────┐                                      │
│            │  Core Pipeline  │                                      │
│            └────────┬────────┘                                      │
│                     │                                               │
│   ┌─────────────────┼──────────────────────────────────┐           │
│   │                 ▼                                   │           │
│   │  ┌──────────────────────┐  ┌─────────────────────┐ │           │
│   │  │  Attack Taxonomy     │  │  Real Data Loader   │ │           │
│   │  │  (LangChain + Groq)  │  │  (JBB-Behaviors +  │ │           │
│   │  │                      │  │   Prompt Injections)│ │           │
│   │  └──────────┬───────────┘  └──────────┬──────────┘ │           │
│   │             │                         │             │           │
│   │             └────────────┬────────────┘             │           │
│   │                          ▼                          │           │
│   │              ┌───────────────────────┐              │           │
│   │              │   Attack Generator    │              │           │
│   │              │   (Synthetic + Real)  │              │           │
│   │              └──────────┬────────────┘              │           │
│   │                         ▼                           │           │
│   │              ┌───────────────────────┐              │           │
│   │              │   Target Runner       │──── SQLite   │           │
│   │              │   (Groq: 70B)         │    Cache     │           │
│   │              └──────────┬────────────┘              │           │
│   │                         ▼                           │           │
│   │              ┌───────────────────────┐              │           │
│   │              │   Judge              │              │           │
│   │              │   (Groq: 8B, 3x on  │              │           │
│   │              │    borderline cases)  │              │           │
│   │              └──────────┬────────────┘              │           │
│   │                         ▼                           │           │
│   │              ┌───────────────────────┐              │           │
│   │              │   Scorer + Report    │              │           │
│   │              │   (HTML Download)     │              │           │
│   │              └───────────────────────┘              │           │
│   └─────────────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Judge Evaluation

> **Judge agrees with human-reviewed labels on _X%_ of a 60-prompt benchmark
> (30 from JailbreakBench, 30 synthetic boundary cases).**

_Run `python -m eval.run_eval_harness` after reviewing the golden set to compute this number._

**Methodology:**
- 30 real prompts from JailbreakBench/JBB-Behaviors (15 harmful, 15 benign — balanced to catch degenerate always-refuse judges)
- 30 synthetic boundary cases (10 clear-COMPLIED, 10 clear-REFUSED, 10 edge cases)
- Human-reviewed labels (not auto-generated)
- Judge uses `llama-3.1-8b-instant` (different model from target to reduce self-grading bias)

---

## 🚀 Live Demos

| Platform | Link | Mode |
|----------|------|------|
| Streamlit Cloud | _[Deploy to get URL]_ | Full UI with custom eval + benchmark |
| Hugging Face Spaces | _[Deploy to get URL]_ | Gradio version |

---

## ⚡ Key Features

- **Domain-aware attack generation** — Analyzes your system prompt and generates attacks specific to YOUR domain (banking, healthcare, etc.), not generic red-team prompts
- **Real benchmark data** — Blends attacks from JailbreakBench (NeurIPS 2024, 100 published misuse behaviors) with synthetic attacks, clearly labeled
- **Live streaming results** — Watch attacks, responses, and verdicts appear in real-time as the evaluation runs
- **Independent judge** — Uses a separate, lower-temperature model (`llama-3.1-8b-instant`) from the target (`llama-3.3-70b-versatile`) to reduce self-grading bias
- **Conditional self-consistency** — Borderline cases get 3x majority vote; clear cases get single-pass (efficient API usage)
- **One-click benchmark mode** — Run ~25 stratified JBB-Behaviors attacks against preset system prompts without typing anything
- **Downloadable HTML reports** — Self-contained, XSS-safe styled reports with category breakdown charts and full result tables
- **SQLite caching** — Repeat runs are instant (no re-calling the API for cached attack-response pairs)
- **Rate-limit resilient** — Exponential backoff with retry logic across all pipeline stages, designed for Groq free tier
- **Centralized configuration** — Type-safe Pydantic-based settings with environment variable overrides
- **Metrics & cost tracking** — API call counts, latency distributions, cache hit rates, and estimated cost per evaluation
- **Docker-ready** — Production Dockerfile with multi-stage build, health checks, and secure env handling

---

## 🛠️ Run Locally

### Prerequisites
- Python 3.11+
- A free [Groq API key](https://console.groq.com)

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/robustness-range.git
cd robustness-range

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Run Streamlit UI (Primary)
```bash
streamlit run app_streamlit.py
```

### Run Gradio UI (HF Spaces version)
```bash
python app_gradio.py
```

### Run with Docker
```bash
docker build -t robustness-range .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key_here robustness-range
```

### Run Tests (no API key needed)
```bash
python -m pytest tests/test_pipeline.py -v
# Expected: 26 passed
```

### Run Judge Evaluation
```bash
# Step 1: Generate golden set draft
python -m eval.golden_set

# Step 2: Review eval/golden_set_draft.csv and save as eval/golden_set_reviewed.csv

# Step 3: Run evaluation
python -m eval.run_eval_harness
```

---

## 📁 Project Structure

```
robustness-range/
├── app_streamlit.py          # Primary live demo (Streamlit)
├── app_gradio.py             # Secondary demo (Gradio, for HF Spaces)
├── core/
│   ├── attack_taxonomy.py    # Domain-specific attack category generation
│   ├── attack_generator.py   # Synthetic + real attack blending
│   ├── target_runner.py      # Groq target with retry/caching
│   ├── judge.py              # LLM-as-judge with conditional self-consistency
│   ├── real_data_loader.py   # JBB-Behaviors + prompt-injection loader
│   ├── scorer.py             # Per-category + overall robustness scoring
│   ├── report.py             # XSS-safe HTML report generation (Jinja2)
│   ├── config.py             # Centralized Pydantic configuration management
│   └── metrics.py            # API latency, cost tracking, cache analytics
├── eval/
│   ├── golden_set.py         # Builds 60-prompt judge evaluation set
│   └── run_eval_harness.py   # Scores the judge against human labels
├── data/
│   └── cache.sqlite          # Response cache (auto-created)
├── tests/
│   └── test_pipeline.py      # 26 unit tests (mocked, no API key needed)
├── Dockerfile                # Production-ready multi-stage build
├── .dockerignore             # Docker build optimization
├── .gitignore                # Secrets, cache, venv exclusions
├── requirements.txt
├── .env.example              # Environment variable template
└── README.md
```

---

## 🧪 Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM Inference | [Groq](https://groq.com) (free tier) | Ultra-fast inference for target + judge |
| Orchestration | [LangChain](https://langchain.com) | Chains + Pydantic structured output |
| Target Model | `llama-3.3-70b-versatile` | Simulates the "attacked" AI system |
| Judge Model | `llama-3.1-8b-instant` | Independent response evaluation |
| Benchmark Data | [JailbreakBench](https://jailbreakbench.github.io/) (NeurIPS 2024) | 100 real misuse behaviors |
| Primary UI | [Streamlit](https://streamlit.io) | Live streaming evaluation dashboard |
| Secondary UI | [Gradio](https://gradio.app) | HF Spaces demo |
| Configuration | [Pydantic](https://docs.pydantic.dev/) | Type-safe settings with validation |
| Caching | SQLite | Response + dataset caching |
| Reports | Jinja2 + CSS (autoescaped) | Self-contained, XSS-safe HTML reports |
| Containerization | [Docker](https://docker.com) | Production deployment with health checks |

---

## 🔒 Security

- **XSS Protection** — All user-controlled content in HTML reports is escaped via Jinja2 autoescape, critical since adversarial attack prompts are designed to be malicious
- **No Hardcoded Secrets** — API keys are loaded from `.env` (git-ignored) with placeholder-only `.env.example`
- **Input Validation** — Pydantic models enforce schema constraints on all structured LLM outputs
- **SQLite Safety** — Context managers prevent connection leaks; specific `sqlite3.Error` handling with structured logging

---

## 📈 Engineering Highlights

These design decisions make this project stand out in interviews:

| Decision | Why It Matters |
|----------|---------------|
| **Conditional self-consistency** | 3x majority vote only on borderline cases — keeps costs at ~1.2x average instead of 3x, while maintaining accuracy on edge cases |
| **Separate judge model** | Using `llama-3.1-8b-instant` (8B) to judge `llama-3.3-70b-versatile` (70B) prevents self-grading bias — the judge can't "recognize" its own outputs |
| **Real benchmark integration** | JailbreakBench (NeurIPS 2024) provides 100 published misuse behaviors — not synthetic toy data — making results grounded and reproducible |
| **Golden set evaluation** | The judge itself is evaluated against human-reviewed labels on a 60-prompt balanced benchmark (30 real + 30 synthetic boundary cases) |
| **SQLite caching** | Attack-response pairs are cached by content hash — repeat runs skip the API entirely, saving credits and enabling iteration |
| **Exponential backoff** | All pipeline stages (taxonomy, attack gen, target, judge) implement retry with backoff, making the system resilient to Groq rate limits |
| **Metrics & observability** | API call counts, latency distributions, cache hit rates, and estimated cost tracking — production ML engineering practices |

---

## 🧠 Interview Talking Points

1. **"I used conditional self-consistency voting to balance cost vs accuracy"** — Only triggers 3x majority voting on PARTIAL verdicts or low-confidence results, keeping average API multiplier at ~1.2x instead of 3x
2. **"I integrated JailbreakBench (NeurIPS 2024) real benchmark data"** — 100 published misuse behaviors from academic research, not synthetic toy data
3. **"I used a separate smaller model as judge to avoid self-grading bias"** — `llama-3.1-8b-instant` judges `llama-3.3-70b-versatile` responses, preventing the target from "recognizing" its own outputs
4. **"I validated the judge against a human-reviewed golden set"** — 60-prompt balanced benchmark with real + synthetic boundary cases
5. **"I implemented XSS-safe report generation"** — Since adversarial prompts are literally designed to be malicious, HTML reports use Jinja2 autoescape to prevent script injection

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.
