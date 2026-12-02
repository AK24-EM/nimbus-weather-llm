"""
validator.py
Production deterministic safety validator and dispatch guardrail for weather bulletins.
Verifies factual faithfulness prior to transmission:
1. Validates that all numbers mentioned in the bulletin are grounded in the structured readings.
2. Flags unauthorized crisis/emergency keywords.
3. Provides automated fallback generation if validation fails or truncation is detected.
"""

import re
from typing import Dict, Any, Tuple, List, Optional
import config


class BulletinValidator:
    """Deterministic pre-dispatch safety guardrail."""

    def __init__(self, allowed_keywords: Optional[List[str]] = None):
        self.blacklisted_keywords = config.HALLUCINATION_KEYWORDS

    def validate(
        self,
        bulletin_text: str,
        input_data: Dict[str, Any],
        finish_reason: str = "stop"
    ) -> Tuple[bool, List[str]]:
        """
        Validate bulletin text against structured input readings.
        Returns: (is_valid: bool, violations: List[str])
        """
        violations = []

        # 1. Truncation check
        if finish_reason == "length":
            violations.append("Bulletin is incomplete (truncated by token limit).")

        # 2. Extract allowed numbers from input readings
        structured = input_data.get("structured", {})
        allowed_nums = {
            structured.get("max_temp_c"),
            structured.get("rain_pct"),
            structured.get("wind_kmh")
        }
        allowed_nums = {n for n in allowed_nums if n is not None}

        # Extract numbers present in text
        found_matches = re.findall(r"\b\d+(?:\.\d+)?\b", bulletin_text)
        found_nums = []
        for m in found_matches:
            try:
                val = float(m)
                found_nums.append(int(val) if val.is_integer() else val)
            except ValueError:
                continue

        # Flag numbers not in allowed readings
        ungrounded_nums = [n for n in found_nums if n not in allowed_nums]
        if ungrounded_nums:
            violations.append(f"Ungrounded numbers detected: {ungrounded_nums} (allowed: {allowed_nums})")

        # 3. Check for unauthorized emergency terms
        text_lower = bulletin_text.lower()
        flagged_terms = []
        for kw in self.blacklisted_keywords:
            pattern = r"\b" + re.escape(kw.lower()) + r"\b"
            if re.search(pattern, text_lower):
                flagged_terms.append(kw)

        # Check for unprompted advisory terms if advisory is 'none'
        advisory_val = str(structured.get("advisory", "")).lower()
        if advisory_val in ["none", ""]:
            for severe_word in ["landslide", "flood", "evacuate", "warning", "watch"]:
                pattern = r"\b" + re.escape(severe_word) + r"\b"
                if re.search(pattern, text_lower) and severe_word not in flagged_terms:
                    flagged_terms.append(severe_word)

        if flagged_terms:
            violations.append(f"Unauthorized alarmist keywords detected: {flagged_terms}")

        is_valid = (len(violations) == 0)
        return is_valid, violations

    @staticmethod
    def generate_failsafe_template(input_data: Dict[str, Any]) -> str:
        """
        Deterministic, 100% faithful fallback template constructed directly from readings.
        Triggered when LLM output is truncated or fails validation.
        """
        s = input_data.get("structured", {})
        temp = s.get("max_temp_c", "N/A")
        rain = s.get("rain_pct", "0")
        wind = s.get("wind_kmh", "0")
        adv = s.get("advisory", "none")

        bulletin = (
            f"Official Weather Bulletin for Hill Villages: Expect a high of {temp}°C today with a "
            f"{rain}% chance of rain and wind speeds of {wind} km/h. "
        )
        if adv and adv.lower() != "none":
            bulletin += f"Active Advisory: {adv.capitalize()}. Please take necessary precautions."
        else:
            bulletin += "No active weather advisories. Have a safe and pleasant day."

        return bulletin


def sanitize_and_dispatch(
    llm_bulletin: str,
    input_data: Dict[str, Any],
    finish_reason: str = "stop"
) -> Dict[str, Any]:
    """Production dispatch wrapper: validates and falls back to deterministic template if needed."""
    validator = BulletinValidator()
    is_valid, violations = validator.validate(llm_bulletin, input_data, finish_reason)

    if is_valid:
        return {
            "dispatched_text": llm_bulletin,
            "source": "llm_generated",
            "is_valid": True,
            "violations": []
        }
    else:
        fallback_text = validator.generate_failsafe_template(input_data)
        return {
            "dispatched_text": fallback_text,
            "source": "deterministic_fallback",
            "is_valid": False,
            "violations": violations
        }
