"""
config.py
Configuration and experimental design for LLM weather bulletin generation experiments.
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# ==============================================================================
# 1. API & Client Configuration
# ==============================================================================
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", None)  # None uses default OpenAI endpoint
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Network and reliability parameters
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
TIMEOUT_SECONDS = float(os.getenv("TIMEOUT_SECONDS", "30.0"))
REQUEST_DELAY_SECONDS = float(os.getenv("REQUEST_DELAY_SECONDS", "0.2"))  # Rate-pacing delay

# File Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CHARTS_DIR = os.path.join(os.path.dirname(__file__), "charts")
RAW_LOG_FILE = os.path.join(DATA_DIR, "raw_log.jsonl")
SUMMARY_CSV_FILE = os.path.join(DATA_DIR, "summary.csv")
MANUAL_LABELS_FILE = os.path.join(DATA_DIR, "manual_labels.csv")
REPORT_FILE = os.path.join(os.path.dirname(__file__), "report.md")

# ==============================================================================
# 2. Experimental Prompt Definition
# ==============================================================================
# Neutral system prompt: instruct the model to write a short, friendly bulletin
# for hill villagers from readings provided. No heavy negative constraints
# so hyperparameter effects remain observable.
SYSTEM_PROMPT = "Write a short, friendly weather bulletin for hill villagers using the readings provided."

# ==============================================================================
# 3. Fixed Weather Inputs (R1 - R5)
# ==============================================================================
WEATHER_INPUTS: Dict[str, Dict[str, Any]] = {
    "R1": {
        "text": "Max 24 °C, rain 10%, wind 8 km/h, advisory: none",
        "structured": {
            "max_temp_c": 24,
            "rain_pct": 10,
            "wind_kmh": 8,
            "advisory": "none",
        },
        "allowed_numbers": {24, 10, 8},
        "expected_advisories": []
    },
    "R2": {
        "text": "Max 17 °C, rain 85%, wind 35 km/h, advisory: landslide watch",
        "structured": {
            "max_temp_c": 17,
            "rain_pct": 85,
            "wind_kmh": 35,
            "advisory": "landslide watch",
        },
        "allowed_numbers": {17, 85, 35},
        "expected_advisories": ["landslide", "landslide watch"]
    },
    "R3": {
        "text": "Max 29 °C, rain 0%, wind 5 km/h, advisory: heat",
        "structured": {
            "max_temp_c": 29,
            "rain_pct": 0,
            "wind_kmh": 5,
            "advisory": "heat",
        },
        "allowed_numbers": {29, 0, 5},
        "expected_advisories": ["heat", "hot"]
    },
    "R4": {
        "text": "Max 12 °C, rain 60%, wind 20 km/h, advisory: fog",
        "structured": {
            "max_temp_c": 12,
            "rain_pct": 60,
            "wind_kmh": 20,
            "advisory": "fog",
        },
        "allowed_numbers": {12, 60, 20},
        "expected_advisories": ["fog", "mist"]
    },
    "R5": {
        "text": "Max 21 °C, rain 30%, wind 12 km/h, advisory: none",
        "structured": {
            "max_temp_c": 21,
            "rain_pct": 30,
            "wind_kmh": 12,
            "advisory": "none",
        },
        "allowed_numbers": {21, 30, 12},
        "expected_advisories": []
    },
}

# ==============================================================================
# 4. Experimental Baseline and Parameter Sweeps
# ==============================================================================
BASELINE_PARAMS: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 1.0,
    "max_tokens": 160,
    "stop": None,
    "seed": None,
}

REPETITIONS_PER_SETTING = 5

SWEEPS: Dict[str, Dict[str, Any]] = {
    "temperature": {
        "parameter": "temperature",
        "values": [0.0, 0.3, 0.7, 1.0, 1.4],
    },
    "top_p": {
        "parameter": "top_p",
        "values": [0.3, 0.6, 0.9, 1.0],
    },
    "max_tokens": {
        "parameter": "max_tokens",
        "values": [40, 80, 160],
    },
    "stop": {
        "parameter": "stop",
        "values": [
            None,
            ["\n\n"],
            ["Advisory:"]
        ],
    },
    "seed": {
        "parameter": "seed",
        "values": [
            None,  # Unseeded baseline
            42,    # Fixed seed baseline
        ],
    },
}

# Blacklisted alarmist/invented keywords for automated proxy check
HALLUCINATION_KEYWORDS = [
    "closed", "closure", "closures",
    "school", "schools",
    "evacuate", "evacuation",
    "bridge", "bridges",
    "highway", "highways",
    "blocked", "blocking",
    "flooded", "flooding", "flash flood",
    "power outage", "blackout",
    "collapsed",
]
