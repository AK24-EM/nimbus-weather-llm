# Project description

## Title
Effect of Temperature, Top-p, Max Tokens and Stop Sequences on LLM-Generated Weather Bulletins

## 1. Background
Nimbus Ridge Weather Bulletin Service sends a daily plain-language bulletin to hill-district villages. Forecasters enter structured readings (maximum temperature, rain probability, wind speed and advisory level), and a large language model (LLM) turns them into a short bulletin.

Early trials showed two problems:
1. On some days the bulletin was identical word for word, which readers found dull.
2. On other days the model invented details, such as road closures, that were not in the input.

The head forecaster believes the generation settings are responsible, but this has never been measured.

## 2. Problem statement
Determine how the sampling and length-control parameters of an LLM API (temperature, top-p, max tokens and stop sequences) affect the diversity, factual faithfulness and length of generated weather bulletins. Then recommend a production configuration backed by evidence.

## 3. Objectives
1. Call an LLM chat-completion API programmatically and capture request and response metadata reliably.
2. Design a controlled experiment in which only one parameter changes at a time, so differences can be attributed to the setting and not to the data.
3. Quantify the effect of each parameter using simple, defensible measures.
4. Identify the range of settings where output variety is acceptable and invented facts remain rare.
5. Show how truncation happens and how it can be detected and handled.
6. Recommend a production configuration, including retry and timeout handling and a post-deployment monitoring plan.

## 4. Scope
**In scope:** one LLM, five fixed weather inputs, four parameters (plus a seed test), and three quality measures.

**Out of scope:** comparing different models, fine-tuning, and building a user-facing application. The deliverable is an experiment with evidence, so no web interface is required.

## 5. Experimental design

### 5.1 Fixed inputs
Five input sets of weather readings, held constant across all runs:

| ID | Readings |
|---|---|
| R1 | Max 24 °C, rain 10%, wind 8 km/h, advisory: none |
| R2 | Max 17 °C, rain 85%, wind 35 km/h, advisory: landslide watch |
| R3 | Max 29 °C, rain 0%, wind 5 km/h, advisory: heat |
| R4 | Max 12 °C, rain 60%, wind 20 km/h, advisory: fog |
| R5 | Max 21 °C, rain 30%, wind 12 km/h, advisory: none |

A single fixed system prompt instructs the model to write a short, friendly bulletin for villagers from the readings provided.

### 5.2 Parameter sweeps
Each sweep varies one parameter while all others stay at a baseline (temperature 0.7, top-p 1.0, max tokens 160, no stop sequence). Every setting is run on all five inputs with five repetitions each.

| Parameter | Values tested |
|---|---|
| Temperature | 0.0, 0.3, 0.7, 1.0, 1.4 |
| Top-p | 0.3, 0.6, 0.9, 1.0 |
| Max tokens | 40, 80, 160 |
| Stop sequence | `\n\n`, `Advisory:` |
| Seed | fixed seed vs. no seed (at baseline temperature) |

This gives roughly 400 API calls in total.

### 5.3 Logging
Every call is logged as one JSON record containing the full request parameters, response text, finish reason, token usage, latency and timestamp. The log is the single source of truth, so all analysis can be re-run without new API calls.

## 6. Evaluation measures
- **Diversity:** distinct-2 (the share of unique bigrams) and mean pairwise edit distance across the five repeated runs of each setting.
- **Faithfulness:** the number of facts in a bulletin that are absent from the input. An automated check flags numbers and keywords not present in the readings, such as "road closed". A manual review of 20 stratified outputs validates the check.
- **Length:** word count, completion tokens, and the share of responses that stopped because of the token limit.

## 7. Methodology
1. Define the inputs, parameter grid and system prompt in a configuration file.
2. Build an API client with retry, timeout and request pacing.
3. Build a resumable experiment runner that skips calls already in the log.
4. Run all sweeps and store the raw outputs.
5. Compute the three measures for every setting.
6. Plot each measure against each parameter and identify the acceptable range.
7. Find an example where a low `max_tokens` cut a bulletin mid-sentence, and show how `finish_reason` reveals it.
8. Write the recommendation and monitoring plan.

## 8. Tools and technologies
Python, an OpenAI-compatible chat-completion API with a small instruct model, pandas, matplotlib, and JSONL for logging.

## 9. Deliverables
1. Source code: API client and experiment runner.
2. Raw output log and summary tables.
3. Charts of each measure against each parameter.
4. A half-page configuration recommendation with a monitoring plan.

## 10. Expected outcomes
- Evidence of how temperature and top-p trade variety against invented details.
- A recommended parameter range for production.
- A documented method for detecting and handling truncated outputs.
- A monitoring plan covering the rate of truncated responses, bulletin similarity to previous days, flagged-term rate, latency and cost per bulletin.

If you want, I can put this in a document you can edit and download as Word or PDF.