# Effect of Temperature, Top-p, Max Tokens and Stop Sequences on LLM-Generated Weather Bulletins

> **Nimbus Ridge Weather Bulletin Service** — Controlled empirical study, deterministic pre-dispatch safety validator, and interactive Streamlit studio backed 100% by live LLM API calls (`models/gemini-flash-lite-latest`, 425 experimental trials).

---

## 1. Background
Nimbus Ridge Weather Bulletin Service sends a daily plain-language bulletin to hill-district villages. Forecasters enter structured readings (maximum temperature, rain probability, wind speed, and advisory level), and a large language model (LLM) turns them into a short bulletin.

Early trials showed two problems:
1. On some days the bulletin was identical word for word, which readers found dull.
2. On other days the model invented details, such as road closures, that were not in the input.

The head forecaster believes the generation settings are responsible, but this has never been measured.

## 2. Problem Statement
Determine how the sampling and length-control parameters of an LLM API (`temperature`, `top_p`, `max_tokens`, `stop`, and `seed`) affect the **diversity**, **factual faithfulness**, and **length/truncation** of generated weather bulletins. Then recommend a production configuration backed by evidence.

## 3. Objectives
1. Call an LLM chat-completion API programmatically and capture request and response metadata reliably.
2. Design a controlled experiment in which only one parameter changes at a time, so differences can be attributed to the setting and not to the data.
3. Quantify the effect of each parameter using simple, defensible measures.
4. Identify the range of settings where output variety is acceptable and invented facts remain rare.
5. Show how truncation happens and how it can be detected and handled.
6. Recommend a production configuration, including retry and timeout handling, deterministic validation guardrails, and a post-deployment monitoring plan.

---

## 4. Experimental Design

### 4.1 Fixed Inputs (`R1`–`R5`)
Five input sets of weather readings, held constant across all runs:

| ID | Readings |
|---|---|
| `R1` | Max 24 °C, rain 10%, wind 8 km/h, advisory: none |
| `R2` | Max 17 °C, rain 85%, wind 35 km/h, advisory: landslide watch |
| `R3` | Max 29 °C, rain 0%, wind 5 km/h, advisory: heat |
| `R4` | Max 12 °C, rain 60%, wind 20 km/h, advisory: fog |
| `R5` | Max 21 °C, rain 30%, wind 12 km/h, advisory: none |

A single fixed neutral system prompt instructs the model:
> *"Write a short, friendly weather bulletin for hill villagers using the readings provided."*

### 4.2 Parameter Sweeps (425 Live API Calls)
Each sweep varies one parameter while all others stay at baseline (`temperature=0.7`, `top_p=1.0`, `max_tokens=160`, `stop=None`, `seed=None`). Every setting runs on all five inputs with five repetitions each:

| Parameter | Values Tested | Trials |
|---|---|---|
| `temperature` | `0.0`, `0.3`, `0.7`, `1.0`, `1.4` | 125 |
| `top_p` | `0.3`, `0.6`, `0.9`, `1.0` | 100 |
| `max_tokens` | `40`, `80`, `160` | 75 |
| `stop` | `None`, `["\n\n"]`, `["Advisory:"]` | 75 |
| `seed` | `None` vs. `42` (via native Gemini REST) | 50 |

### 4.3 Evaluation Measures & Logging
- **Logging:** Every call is logged as one JSONL record in `data/raw_log.jsonl` containing full request parameters, response text, `finish_reason`, token usage, latency, and timestamp.
- **Diversity:** `distinct-2` (unique bigrams ÷ total bigrams) and mean pairwise normalized Levenshtein edit distance across the 5 repeated runs per setting.
- **Faithfulness:** Automated proxy checking ungrounded numbers and crisis keywords (`closed`, `evacuate`, `bridge`, etc.), cross-validated against a stratified 20-sample manual audit (`data/manual_labels.csv`).
- **Length & Truncation:** Word count, completion tokens, and share of responses with `finish_reason == "length"`.

---

## 5. Key Empirical Results (Live Gemini API: `models/gemini-flash-lite-latest`)

All 425 trials completed with `0` failures (`data/summary.csv` & `report.md`):

- **Temperature:** Faithfulness stayed `100%` (`0.0%` unfaithful) from `0.0` to `1.0`, while `temperature=1.4` introduced ungrounded violations (`4.0%` unfaithful rate). Notably, `models/gemini-flash-lite-latest` remained non-deterministic at `temperature=0.0` (`edit_distance=0.5307`) unless `seed` was fixed.
- **Truncation (`max_tokens`):** `max_tokens=40` and `80` caused **100.0% truncation** (`finish_reason == "length"`), cutting bulletins mid-sentence (e.g., `"We've got a comfortable high of 24°"`). Raising `max_tokens=160` reduced truncation to **0.0%**.
- **Stop Sequences:** `stop=["\n\n"]` terminated output after just `6.8` mean tokens right after the opening greeting line, whereas `stop=["Advisory:"]` averaged `120.5` tokens.
- **Seed Determinism:** Fixing `seed=42` via Gemini's native `generateContent` endpoint achieved exact repeatability (`edit_distance=0.0`) compared to `0.5186` unseeded.
- **Recommended Production Configuration:** `temperature=0.5`, `top_p=0.9`, `max_tokens=160`, `stop=None`, `seed=None` paired with the deterministic pre-dispatch validator (`validator.py`).

---

## 6. Project Structure

```text
LLM_Project/
├── config.py                # Fixed inputs (R1-R5), baseline params, sweep grid, system prompt
├── client.py                # Live API client (OpenAI-compatible + native Gemini REST for seed, retries, 429 backoff)
├── run_experiment.py        # Resumable experiment runner (skips cached run_keys in raw_log.jsonl)
├── metrics.py               # Distinct-2, normalized edit distance, faithfulness proxy, manual audit agreement
├── validator.py             # Deterministic pre-dispatch numeric/keyword validator & failsafe template
├── analyze.py               # Aggregates summary.csv, renders PNG charts, compiles report.md
├── app.py                   # Interactive Streamlit frontend (Live Playground, Plotly Charts, Audit Explorer)
├── test_pipeline.py         # Unit tests (metrics, validator, client config, JSONL logging)
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (safe to commit)
├── .streamlit/config.toml   # Streamlit theme & server configuration
├── data/
│   ├── raw_log.jsonl        # 425 live API trial records (single source of truth)
│   ├── summary.csv          # Aggregated metrics per parameter setting
│   └── manual_labels.csv    # Stratified 20-sample audit file
├── charts/                  # 6 publication-ready PNG charts generated by analyze.py
│   ├── temperature_sweep.png
│   ├── top_p_sweep.png
│   ├── max_tokens_and_truncation.png
│   ├── stop_sweep.png
│   ├── seed_determinism.png
│   └── pareto_tradeoff.png
└── report.md                # Full experimental report, truncation evidence & monitoring plan
```

---

## 7. Quickstart & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Key
Copy `.env.example` to `.env` and add your live API credentials (never commit `.env`):
```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=models/gemini-flash-lite-latest
```

### 3. Launch the Streamlit Studio
```bash
streamlit run app.py
```
- **Tab 1 — Live API Playground:** Test preset (`R1`–`R5`) or custom readings against the real API, inspect truncation auto-retry (`max_tokens=200`), and verify the deterministic pre-dispatch validator.
- **Tab 2 — Experiment Results & Charts:** Interactive Plotly charts built from `data/summary.csv`, rendered PNGs, and a filterable explorer over all 425 real API inputs/outputs.
- **Tab 3 — Faithfulness Audit & Production Plan:** Stratified manual audit metrics and `report.md`.

### 4. CLI Pipeline & Tests
```bash
# Run unit tests
python3 test_pipeline.py

# Run / resume live experiment sweeps (skips completed trials in data/raw_log.jsonl)
python3 run_experiment.py

# Archive existing log and run all sweeps fresh
python3 run_experiment.py --clean

# Recompute summary.csv, charts/*.png, and report.md from raw_log.jsonl
python3 analyze.py
```

---

## 8. Deploying to Streamlit Community Cloud
1. Push the repository to GitHub (`.gitignore` automatically excludes `.env`, `.streamlit/secrets.toml`, and scratch logs).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repository and `app.py`.
3. Add your API keys under **Advanced settings → Secrets**:
   ```toml
   OPENAI_API_KEY = "your_api_key_here"
   OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
   OPENAI_MODEL = "models/gemini-flash-lite-latest"
   ```
4. Click **Deploy**.
