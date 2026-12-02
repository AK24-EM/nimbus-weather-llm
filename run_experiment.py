"""
run_experiment.py
Resumable experiment runner for LLM weather bulletin generation sweeps.
Orchestrates parameter sweeps, checks raw_log.jsonl to skip already completed runs,
and populates the manual audit CSV sample.
"""

import argparse
import os
import json
import logging
from typing import List, Dict, Any

import config
from client import LLMClient, make_run_key, load_completed_run_keys
from metrics import generate_manual_audit_sample

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_experiment")


def build_trial_plan(selected_sweeps: List[str]) -> List[Dict[str, Any]]:
    """Build the full list of experimental trials to execute."""
    trials = []

    for sweep_name in selected_sweeps:
        if sweep_name not in config.SWEEPS:
            logger.warning("Unknown sweep '%s', skipping.", sweep_name)
            continue

        sweep_def = config.SWEEPS[sweep_name]
        param_name = sweep_def["parameter"]
        values = sweep_def["values"]

        for val in values:
            # Baseline parameter template
            params = dict(config.BASELINE_PARAMS)
            params[param_name] = val

            for input_id, input_info in config.WEATHER_INPUTS.items():
                for rep in range(1, config.REPETITIONS_PER_SETTING + 1):
                    trial = {
                        "sweep_name": sweep_name,
                        "sweep_value": val,
                        "parameter_name": param_name,
                        "parameters": params,
                        "input_id": input_id,
                        "user_prompt": f"Readings: {input_info['text']}",
                        "system_prompt": config.SYSTEM_PROMPT,
                        "repetition": rep,
                        "run_key": make_run_key(sweep_name, val, input_id, rep)
                    }
                    trials.append(trial)

    return trials


def run_experiments(
    sweeps: List[str] = None,
    force: bool = False
) -> None:
    """Run all planned trials against the live API, skipping completed trials unless force=True."""
    if sweeps is None or "all" in sweeps:
        sweeps = list(config.SWEEPS.keys())

    logger.info("Initializing experiment runner for sweeps: %s", sweeps)
    llm_client = LLMClient()

    ok, verify_msg = llm_client.verify_connection()
    if not ok:
        logger.error("Pre-flight check failed: %s", verify_msg)
        logger.error("Please check your API key, base URL, and model in .env or environment.")
        return
    logger.info("Pre-flight check: %s", verify_msg)

    completed_keys = set() if force else load_completed_run_keys(config.RAW_LOG_FILE)
    logger.info("Found %d already completed trials in %s", len(completed_keys), config.RAW_LOG_FILE)

    trials = build_trial_plan(sweeps)
    total_trials = len(trials)
    logger.info("Total planned trials across selected sweeps: %d", total_trials)

    executed_count = 0
    skipped_count = 0
    error_count = 0

    for idx, trial in enumerate(trials, 1):
        run_key = trial["run_key"]
        if run_key in completed_keys and not force:
            skipped_count += 1
            continue

        logger.info(
            "[%d/%d] Executing sweep=%s, %s=%s, input=%s, rep=%d",
            idx, total_trials,
            trial["sweep_name"],
            trial["parameter_name"],
            trial["sweep_value"],
            trial["input_id"],
            trial["repetition"]
        )

        record = llm_client.call_chat_completion(
            system_prompt=trial["system_prompt"],
            user_prompt=trial["user_prompt"],
            parameters=trial["parameters"],
            sweep_name=trial["sweep_name"],
            sweep_value=trial["sweep_value"],
            input_id=trial["input_id"],
            repetition=trial["repetition"],
        )

        if record.get("status") == "success":
            executed_count += 1
            completed_keys.add(run_key)
        else:
            error_count += 1

    logger.info("=" * 60)
    logger.info(
        "Experiment Run Summary: Total: %d, Executed: %d, Skipped (Cached): %d, Failed: %d",
        total_trials, executed_count, skipped_count, error_count
    )
    logger.info("=" * 60)

    # Post-run: Generate or update stratified manual audit sample
    if os.path.exists(config.RAW_LOG_FILE):
        records = []
        with open(config.RAW_LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if records:
            logger.info("Generating stratified 20-sample audit file at %s", config.MANUAL_LABELS_FILE)
            generate_manual_audit_sample(records, config.MANUAL_LABELS_FILE, sample_size=20)


def main():
    parser = argparse.ArgumentParser(description="LLM Weather Bulletin Experiment Runner")
    parser.add_argument(
        "--sweep",
        nargs="+",
        default=["all"],
        help=f"Sweep(s) to execute: {list(config.SWEEPS.keys())} or 'all' (default: all)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-execution of all trials, ignoring existing log entries"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Archive existing raw_log.jsonl to raw_log_archive.jsonl and start a fresh log"
    )
    args = parser.parse_args()

    if args.clean and os.path.exists(config.RAW_LOG_FILE):
        archive_path = os.path.join(config.DATA_DIR, "raw_log_archive.jsonl")
        logger.info("Archiving existing %s to %s", config.RAW_LOG_FILE, archive_path)
        if os.path.exists(archive_path):
            os.remove(archive_path)
        os.rename(config.RAW_LOG_FILE, archive_path)

    run_experiments(sweeps=args.sweep, force=args.force)


if __name__ == "__main__":
    main()
