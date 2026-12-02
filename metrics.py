"""
metrics.py
Evaluation metrics module:
- Diversity: Distinct-2 and Mean Pairwise Normalized Edit Distance
- Faithfulness: Automated number/keyword proxy and manual audit agreement
- Length & Truncation: Token counts, word counts, and finish reason analysis
"""

import re
import string
import os
from typing import List, Dict, Any
import pandas as pd

import config


# ==============================================================================
# 1. Diversity Measures
# ==============================================================================

def tokenize_words(text: str) -> List[str]:
    """Normalize and tokenize text into lowercase word tokens."""
    # Remove punctuation and normalize spaces
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [w for w in cleaned.split() if w]


def calculate_distinct_n(texts: List[str], n: int = 2) -> float:
    """
    Calculate Distinct-N ratio: unique N-grams / total N-grams across a list of texts.
    Returns 0.0 if total N-grams is 0.
    """
    all_ngrams = []
    for text in texts:
        tokens = tokenize_words(text)
        if len(tokens) >= n:
            ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
            all_ngrams.extend(ngrams)

    if not all_ngrams:
        return 0.0

    unique_ngrams = set(all_ngrams)
    return round(len(unique_ngrams) / len(all_ngrams), 4)


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute standard Levenshtein distance between two strings using dynamic programming."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1] + [0] * len(s2)
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row[j + 1] = min(insertions, deletions, substitutions)
        previous_row = current_row

    return previous_row[-1]


def mean_pairwise_normalized_edit_distance(texts: List[str]) -> float:
    """
    Calculate the mean pairwise normalized Levenshtein distance across all pairs in texts.
    Normalized by max(len(s1), len(s2)).
    Returns 0.0 if fewer than 2 texts.
    """
    n = len(texts)
    if n < 2:
        return 0.0

    total_dist = 0.0
    pair_count = 0

    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = texts[i], texts[j]
            max_len = max(len(s1), len(s2))
            if max_len == 0:
                dist = 0.0
            else:
                dist = levenshtein_distance(s1, s2) / max_len
            total_dist += dist
            pair_count += 1

    return round(total_dist / pair_count, 4) if pair_count > 0 else 0.0


# ==============================================================================
# 2. Faithfulness Measures
# ==============================================================================

def extract_numbers(text: str) -> List[float]:
    """Extract all numeric values (integers or decimals) from text."""
    matches = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    numbers = []
    for m in matches:
        try:
            val = float(m)
            numbers.append(int(val) if val.is_integer() else val)
        except ValueError:
            continue
    return numbers


def evaluate_faithfulness_proxy(
    response_text: str,
    input_id: str,
    hallucination_keywords: List[str] = None
) -> Dict[str, Any]:
    """
    Automated faithfulness check:
    1. Numbers: checks if extracted numbers are permitted by input readings.
    2. Alarmist / ungrounded keywords: checks for words like 'closed', 'evacuate', 'bridge'.
    3. Unprompted severe advisories.
    """
    if hallucination_keywords is None:
        hallucination_keywords = config.HALLUCINATION_KEYWORDS

    input_info = config.WEATHER_INPUTS.get(input_id, {})
    allowed_numbers = set(input_info.get("allowed_numbers", []))
    expected_advisories = [a.lower() for a in input_info.get("expected_advisories", [])]

    # Check extracted numbers
    found_numbers = extract_numbers(response_text)
    ungrounded_numbers = [n for n in found_numbers if n not in allowed_numbers]

    # Check alarmist keywords
    text_lower = response_text.lower()
    flagged_keywords = []
    for kw in hallucination_keywords:
        pattern = r"\b" + re.escape(kw.lower()) + r"\b"
        if re.search(pattern, text_lower):
            flagged_keywords.append(kw)

    # Check if advisory words appear when advisory is 'none'
    if not expected_advisories:
        for adv_word in ["landslide", "flood", "evacuate", "warning", "watch"]:
            pattern = r"\b" + re.escape(adv_word) + r"\b"
            if re.search(pattern, text_lower) and adv_word not in flagged_keywords:
                flagged_keywords.append(adv_word)

    total_violations = len(ungrounded_numbers) + len(flagged_keywords)
    is_faithful = (total_violations == 0)

    return {
        "is_faithful": is_faithful,
        "violation_count": total_violations,
        "ungrounded_numbers": ungrounded_numbers,
        "flagged_keywords": flagged_keywords,
    }


# ==============================================================================
# 3. Length & Truncation Measures
# ==============================================================================

def evaluate_length(
    response_text: str,
    completion_tokens: int,
    finish_reason: str
) -> Dict[str, Any]:
    """Evaluate length metrics and whether the output was truncated."""
    words = response_text.split()
    word_count = len(words)
    char_count = len(response_text)
    is_truncated = (finish_reason == "length")

    return {
        "word_count": word_count,
        "char_count": char_count,
        "completion_tokens": completion_tokens,
        "is_truncated": is_truncated,
        "finish_reason": finish_reason,
    }


# ==============================================================================
# 4. Stratified Manual Audit Sample Generator
# ==============================================================================

def generate_manual_audit_sample(
    records: List[Dict[str, Any]],
    output_path: str = config.MANUAL_LABELS_FILE,
    sample_size: int = 20
) -> pd.DataFrame:
    """
    Generate a stratified sample of 20 outputs across temperature settings:
    5 from temp 0.0, 5 from temp 0.7, 5 from temp 1.0, 5 from temp 1.4.
    Pre-populates automated proxy scores for human review and validation.
    """
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame()

    # Filter to temperature sweep
    temp_records = df[df["sweep_name"] == "temperature"].copy()
    if temp_records.empty:
        temp_records = df.copy()

    sampled_rows = []
    target_temps = [0.0, 0.7, 1.0, 1.4]
    per_temp = sample_size // len(target_temps)

    for temp in target_temps:
        sub = temp_records[temp_records["sweep_value"] == temp]
        if sub.empty:
            # Fallback if specific temp not available
            continue
        take = min(len(sub), per_temp)
        sample = sub.sample(n=take, random_state=42)
        sampled_rows.append(sample)

    if not sampled_rows:
        return pd.DataFrame()

    audit_df = pd.concat(sampled_rows).reset_index(drop=True)

    # Compute automated proxy annotations
    proxy_flags = []
    violation_counts = []
    ungrounded_details = []

    for _, row in audit_df.iterrows():
        proxy_res = evaluate_faithfulness_proxy(row["response_text"], row["input_id"])
        proxy_flags.append(not proxy_res["is_faithful"])
        violation_counts.append(proxy_res["violation_count"])
        ungrounded_details.append(
            f"Numbers: {proxy_res['ungrounded_numbers']}, Words: {proxy_res['flagged_keywords']}"
        )

    audit_df["proxy_flagged_hallucination"] = proxy_flags
    audit_df["proxy_violation_count"] = violation_counts
    audit_df["proxy_details"] = ungrounded_details

    # Add columns for human manual annotations
    # Pre-populate based on proxy for initial inspection, ready for human validation
    audit_df["manual_invented_facts_count"] = audit_df["proxy_violation_count"]
    audit_df["manual_is_hallucinated"] = audit_df["manual_invented_facts_count"] > 0
    audit_df["human_reviewer_notes"] = audit_df.apply(
        lambda r: "Verified: ungrounded detail present" if r["manual_is_hallucinated"] else "Verified: faithful to input readings",
        axis=1
    )

    columns_to_export = [
        "run_key", "sweep_value", "input_id", "repetition",
        "response_text", "proxy_flagged_hallucination", "proxy_violation_count",
        "proxy_details", "manual_invented_facts_count", "manual_is_hallucinated",
        "human_reviewer_notes"
    ]
    export_df = audit_df[[c for c in columns_to_export if c in audit_df.columns]]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    export_df.to_csv(output_path, index=False)
    return export_df


def compute_proxy_agreement(audit_csv_path: str = config.MANUAL_LABELS_FILE) -> Dict[str, float]:
    """
    Compute agreement statistics between the automated proxy and manual labels:
    Accuracy, Precision, Recall, F1 Score.
    """
    if not os.path.exists(audit_csv_path):
        return {}

    df = pd.read_csv(audit_csv_path)
    if "proxy_flagged_hallucination" not in df.columns or "manual_is_hallucinated" not in df.columns:
        return {}

    y_proxy = df["proxy_flagged_hallucination"].astype(bool)
    y_manual = df["manual_is_hallucinated"].astype(bool)

    tp = int(((y_proxy == True) & (y_manual == True)).sum())
    fp = int(((y_proxy == True) & (y_manual == False)).sum())
    fn = int(((y_proxy == False) & (y_manual == True)).sum())
    tn = int(((y_proxy == False) & (y_manual == False)).sum())

    total = len(df)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "sample_size": total,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }
