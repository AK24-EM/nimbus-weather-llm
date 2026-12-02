
### Step 1: Setup (1-2 hours)
- Pick an API that exposes `temperature`, `top_p`, `max_tokens`, `stop` and ideally `seed`. OpenAI-compatible APIs do, and some have free tiers.
- Check the provider's allowed temperature range. The case asks for 1.4, which some providers reject because their max is 1.0.
- Use one small, cheap model for the whole experiment.
- Fix the system prompt and keep it moderately neutral: "Write a short, friendly weather bulletin for hill villagers using the readings provided." Don't add "never invent details". A strict anti-hallucination prompt would hide the very effect you're measuring.

### Step 2: Experiment design (one variable at a time)
Hold everything at a baseline (temperature 0.7, top_p 1.0, max_tokens 160, no stop sequence) and vary one parameter per sweep.

| Sweep | Values | Inputs × reps | Calls |
|---|---|---|---|
| temperature | 0.0, 0.3, 0.7, 1.0, 1.4 | 5 × 5 | 125 |
| top_p | 0.3, 0.6, 0.9, 1.0 | 5 × 5 | 100 |
| max_tokens | 40, 80, 160 | 5 × 5 | 75 |
| stop | `\n\n`, `Advisory:` | 5 × 5 | 50 |
| seed (with vs. without, at temp 0.7) | fixed seed vs. none | 5 × 5 | 50 |

That's about 400 short calls, so it costs very little or nothing on a free tier.

### Step 3: Build the runner (half a day)
```
nimbus-bulletins/
├── config.py        # inputs R1-R5, baseline params, sweep grid
├── client.py        # API call wrapper: retry, timeout, logging
├── run_experiment.py
├── metrics.py       # diversity, length, faithfulness proxy
├── analyze.py       # tables + charts
├── data/raw_log.jsonl
├── data/summary.csv
├── data/manual_labels.csv
├── charts/
└── report.md
```
Log one JSON line per call with the full request params, response text, `finish_reason`, token usage, latency and timestamp. This log is your evidence for everything else. Add retry with backoff and a timeout from the start, because Task 6 asks you to recommend them.

### Step 4: Metrics (half a day)
- **Diversity:** distinct-2 (unique bigrams ÷ total bigrams) across the 5 runs per setting, plus mean pairwise normalized edit distance.
- **Length:** words, completion tokens and the count of each `finish_reason` per setting.
- **Faithfulness:**
  - *Automated proxy for all outputs:* flag numbers not in the input, and flag words like "closed", "closure", "school", "evacuate" or "bridge" when the input doesn't mention them.
  - *Manual check on 20 outputs, as the task requires:* pick them stratified, for example 5 each from temp 0.0, 0.7, 1.0 and 1.4. Count invented facts in `manual_labels.csv`.
  - Report how well the proxy agrees with your manual labels.

### Step 5: Analysis and charts (half a day)
- One chart per parameter against each measure: diversity, invented facts and length.
- Find the "sweet spot" range where diversity is acceptable and invented facts stay rare. This is probably moderate temperature with top_p around 0.9, but let your data decide.
- **Truncation example (Task 5):** find a `max_tokens=40` output that stops mid-sentence. It will show `finish_reason: "length"`, while a clean stop shows `"stop"`.
  - Proposed handling: detect `length`, retry once with a higher limit, and fall back to a template bulletin built from the readings.

### Step 6: Write-up (a few hours)
- A half-page recommendation covering:
  - Production config: temperature, top_p, max_tokens, stop sequence and seed policy.
  - Retry and timeout: 2-3 retries with exponential backoff, and a fixed timeout.
  - Monitoring: rate of `finish_reason=length`, bulletin similarity to yesterday's, flagged-term rate, latency, token usage and cost per bulletin.
- One more idea: a deterministic validator that checks every number in the bulletin against the input readings before sending. It's cheap and catches the "invented details" problem directly.



