"""
client.py
Robust API client for LLM weather bulletin generation with retry, backoff,
pacing, timeout handling, and append-only JSONL logging.
"""

import os
import json
import time
import random
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Optional, Set, Tuple
import requests

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def make_run_key(sweep_name: str, param_val: Any, input_id: str, repetition: int) -> str:
    """Create a unique deterministic key for an experiment trial."""
    return f"{sweep_name}_{str(param_val)}_{input_id}_rep{repetition}"


def load_completed_run_keys(log_file: str = config.RAW_LOG_FILE) -> Set[str]:
    """Read the raw JSONL log and return all completed run keys for resumability."""
    if not os.path.exists(log_file):
        return set()
    
    completed = set()
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                key = record.get("run_key")
                if key:
                    completed.add(key)
                else:
                    # Fallback key construction
                    s_name = record.get("sweep_name", "")
                    p_val = record.get("sweep_value", "")
                    i_id = record.get("input_id", "")
                    rep = record.get("repetition", 0)
                    completed.add(make_run_key(s_name, p_val, i_id, rep))
            except json.JSONDecodeError:
                continue
    return completed


def append_log_record(record: Dict[str, Any], log_file: str = config.RAW_LOG_FILE) -> None:
    """Safely append a single JSON record to the log file."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


class LLMClient:
    """Live API client for calling OpenAI-compatible and native Gemini chat-completion endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else config.API_KEY
        self.base_url = base_url if base_url is not None else config.BASE_URL
        self.model_name = model_name if model_name is not None else config.MODEL_NAME

        if not self.api_key:
            raise RuntimeError("A real API key is required (set OPENAI_API_KEY in .env or pass api_key).")

        from openai import OpenAI
        client_kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self.openai_client = OpenAI(**client_kwargs)
        logger.info("Initialized live OpenAI-compatible client with model: %s", self.model_name)

    def verify_connection(self) -> Tuple[bool, str]:
        """Test live API connectivity with a minimal test completion before running sweeps."""
        try:
            logger.info("Testing live API connection to model '%s'...", self.model_name)
            resp = self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=5,
                timeout=config.TIMEOUT_SECONDS,
            )
            content = resp.choices[0].message.content or ""
            return True, f"Live API verified successfully. Response: '{content.strip()}'"
        except Exception as e:
            return False, f"API Connection Test Failed: {str(e)}"

    def call_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        parameters: Dict[str, Any],
        sweep_name: str,
        sweep_value: Any,
        input_id: str,
        repetition: int,
        log_file: Optional[str] = config.RAW_LOG_FILE,
        pacing_delay: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute a real LLM API call with retries and exponential backoff, recording full metadata.
        """
        run_key = make_run_key(sweep_name, sweep_value, input_id, repetition)
        start_time = time.perf_counter()
        timestamp_iso = datetime.now(timezone.utc).isoformat()
        delay_s = config.REQUEST_DELAY_SECONDS if pacing_delay is None else pacing_delay

        # Real OpenAI-compatible call (or native Gemini REST when seed is set on Google endpoint)
        use_gemini_native = bool(
            self.base_url
            and "generativelanguage.googleapis.com" in self.base_url
            and parameters.get("seed") is not None
        )

        if use_gemini_native:
            return self._call_gemini_native(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                parameters=parameters,
                sweep_name=sweep_name,
                sweep_value=sweep_value,
                input_id=input_id,
                repetition=repetition,
                run_key=run_key,
                start_time=start_time,
                timestamp_iso=timestamp_iso,
                log_file=log_file,
                pacing_delay=delay_s,
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        api_params: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": parameters.get("temperature", 0.7),
            "top_p": parameters.get("top_p", 1.0),
            "max_tokens": parameters.get("max_tokens", 160),
            "timeout": config.TIMEOUT_SECONDS,
        }
        if parameters.get("stop"):
            api_params["stop"] = parameters["stop"]
        if parameters.get("seed") is not None:
            api_params["seed"] = parameters["seed"]

        last_error = None
        for attempt in range(config.MAX_RETRIES + 1):
            try:
                # Pacing delay
                if delay_s > 0:
                    time.sleep(delay_s)

                response = self.openai_client.chat.completions.create(**api_params)
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

                if not response.choices:
                    raise ValueError("Empty choices list returned by API.")
                choice = response.choices[0]
                text = choice.message.content or ""
                finish_reason = choice.finish_reason or "stop"

                usage = response.usage
                prompt_tokens = usage.prompt_tokens if usage else 0
                comp_tokens = usage.completion_tokens if usage else 0
                total_tokens = usage.total_tokens if usage else 0

                record = {
                    "run_key": run_key,
                    "timestamp": timestamp_iso,
                    "sweep_name": sweep_name,
                    "sweep_value": sweep_value,
                    "input_id": input_id,
                    "repetition": repetition,
                    "model": self.model_name,
                    "parameters": parameters,
                    "prompt_system": system_prompt,
                    "prompt_user": user_prompt,
                    "response_text": text,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms,
                    "retries": attempt,
                    "status": "success"
                }
                if log_file:
                    append_log_record(record, log_file=log_file)
                return record

            except Exception as e:
                last_error = e
                # If provider rejected 'seed', drop it and retry immediately
                if "seed" in str(e).lower() and "seed" in api_params:
                    logger.warning("Provider does not support 'seed' parameter. Retrying without seed.")
                    api_params.pop("seed", None)
                    continue

                if "429" in str(e) or "rate" in str(e).lower() or "resource_exhausted" in str(e).lower():
                    sleep_time = 12.0 + random.uniform(2.0, 5.0)
                    logger.warning("Rate limit hit (429) on attempt %d/%d. Cooling down for %.1fs...", attempt + 1, config.MAX_RETRIES + 1, sleep_time)
                    time.sleep(sleep_time)
                    continue

                logger.warning(
                    "API call failed on attempt %d/%d for key %s: %s",
                    attempt + 1, config.MAX_RETRIES + 1, run_key, str(e)
                )
                if attempt < config.MAX_RETRIES:
                    backoff = min(15.0, 2.0 * (2 ** attempt)) + random.uniform(0.5, 1.5)
                    time.sleep(backoff)

        # If all retries exhausted, log failure record
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        failed_record = {
            "run_key": run_key,
            "timestamp": timestamp_iso,
            "sweep_name": sweep_name,
            "sweep_value": sweep_value,
            "input_id": input_id,
            "repetition": repetition,
            "model": self.model_name,
            "parameters": parameters,
            "prompt_system": system_prompt,
            "prompt_user": user_prompt,
            "response_text": "",
            "finish_reason": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": latency_ms,
            "retries": config.MAX_RETRIES,
            "status": f"failed: {str(last_error)}"
        }
        if log_file:
            append_log_record(failed_record, log_file=log_file)
        return failed_record

    def _call_gemini_native(
        self,
        system_prompt: str,
        user_prompt: str,
        parameters: Dict[str, Any],
        sweep_name: str,
        sweep_value: Any,
        input_id: str,
        repetition: int,
        run_key: str,
        start_time: float,
        timestamp_iso: str,
        log_file: Optional[str] = config.RAW_LOG_FILE,
        pacing_delay: float = config.REQUEST_DELAY_SECONDS,
    ) -> Dict[str, Any]:
        """Call native Gemini REST generateContent endpoint so 'seed' is natively honored."""
        model_path = self.model_name if self.model_name.startswith("models/") else f"models/{self.model_name}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent?key={self.api_key}"

        gen_config: Dict[str, Any] = {
            "temperature": parameters.get("temperature", 0.7),
            "topP": parameters.get("top_p", 1.0),
            "maxOutputTokens": parameters.get("max_tokens", 160),
            "seed": int(parameters["seed"]),
        }
        if parameters.get("stop"):
            gen_config["stopSequences"] = parameters["stop"]

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }

        last_error = None
        for attempt in range(config.MAX_RETRIES + 1):
            try:
                if pacing_delay > 0:
                    time.sleep(pacing_delay)

                resp = requests.post(url, json=payload, timeout=config.TIMEOUT_SECONDS)
                if resp.status_code == 429:
                    sleep_time = 12.0 + random.uniform(2.0, 5.0)
                    logger.warning("Rate limit hit (429) on native Gemini attempt %d/%d. Cooling down for %.1fs...", attempt + 1, config.MAX_RETRIES + 1, sleep_time)
                    time.sleep(sleep_time)
                    last_error = f"HTTP 429: {resp.text[:200]}"
                    continue

                resp.raise_for_status()
                data = resp.json()
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

                candidates = data.get("candidates") or []
                if not candidates:
                    raise ValueError(f"Empty candidates returned by Gemini API: {data}")
                cand = candidates[0]
                parts = cand.get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
                raw_finish = cand.get("finishReason", "STOP")
                finish_map = {"STOP": "stop", "MAX_TOKENS": "length"}
                finish_reason = finish_map.get(raw_finish, str(raw_finish).lower())

                usage = data.get("usageMetadata", {})
                prompt_tokens = usage.get("promptTokenCount", 0)
                comp_tokens = usage.get("candidatesTokenCount", 0)
                total_tokens = usage.get("totalTokenCount", prompt_tokens + comp_tokens)

                record = {
                    "run_key": run_key,
                    "timestamp": timestamp_iso,
                    "sweep_name": sweep_name,
                    "sweep_value": sweep_value,
                    "input_id": input_id,
                    "repetition": repetition,
                    "model": self.model_name,
                    "parameters": parameters,
                    "prompt_system": system_prompt,
                    "prompt_user": user_prompt,
                    "response_text": text,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms,
                    "retries": attempt,
                    "status": "success"
                }
                if log_file:
                    append_log_record(record, log_file=log_file)
                return record

            except Exception as e:
                last_error = e
                logger.warning(
                    "Native Gemini call failed on attempt %d/%d for key %s: %s",
                    attempt + 1, config.MAX_RETRIES + 1, run_key, str(e)
                )
                if attempt < config.MAX_RETRIES:
                    backoff = min(15.0, 2.0 * (2 ** attempt)) + random.uniform(0.5, 1.5)
                    time.sleep(backoff)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        failed_record = {
            "run_key": run_key,
            "timestamp": timestamp_iso,
            "sweep_name": sweep_name,
            "sweep_value": sweep_value,
            "input_id": input_id,
            "repetition": repetition,
            "model": self.model_name,
            "parameters": parameters,
            "prompt_system": system_prompt,
            "prompt_user": user_prompt,
            "response_text": "",
            "finish_reason": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": latency_ms,
            "retries": config.MAX_RETRIES,
            "status": f"failed: {str(last_error)}"
        }
        if log_file:
            append_log_record(failed_record, log_file=log_file)
        return failed_record
