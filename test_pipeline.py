"""
test_pipeline.py
Unit and integration tests for LLM weather bulletin generation pipeline.
"""

import unittest
import os
import tempfile

import config
import metrics
import validator
from client import LLMClient, make_run_key, load_completed_run_keys, append_log_record


class TestMetrics(unittest.TestCase):
    def test_distinct_n(self):
        texts_identical = [
            "Sunny day in the village today",
            "Sunny day in the village today"
        ]
        d2_identical = metrics.calculate_distinct_n(texts_identical, n=2)
        # All bigrams are duplicates of each other, so unique/total should be 0.5
        self.assertAlmostEqual(d2_identical, 0.5, places=2)

        texts_diverse = [
            "Sunny day in the village today",
            "Heavy rain fell down near hilltops"
        ]
        d2_diverse = metrics.calculate_distinct_n(texts_diverse, n=2)
        # Unique bigrams == total bigrams, distinct-2 = 1.0
        self.assertEqual(d2_diverse, 1.0)

    def test_levenshtein_distance(self):
        self.assertEqual(metrics.levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(metrics.levenshtein_distance("weather", "weather"), 0)
        self.assertEqual(metrics.levenshtein_distance("", "hello"), 5)

    def test_pairwise_edit_distance(self):
        texts = ["hello", "hello", "hello"]
        self.assertEqual(metrics.mean_pairwise_normalized_edit_distance(texts), 0.0)

        texts_diff = ["hello", "world"]
        dist = metrics.mean_pairwise_normalized_edit_distance(texts_diff)
        self.assertGreater(dist, 0.5)

    def test_faithfulness_proxy(self):
        # R1 allowed: 24, 10, 8
        valid_text = "Today's high is 24 °C with 10% rain and 8 km/h wind. Advisory: none."
        res_valid = metrics.evaluate_faithfulness_proxy(valid_text, "R1")
        self.assertTrue(res_valid["is_faithful"])
        self.assertEqual(res_valid["violation_count"], 0)

        # Injected hallucination: temperature 35 and keyword 'closed'
        invalid_text = "High of 35 °C today! Road closed due to landslides."
        res_invalid = metrics.evaluate_faithfulness_proxy(invalid_text, "R1")
        self.assertFalse(res_invalid["is_faithful"])
        self.assertIn(35, res_invalid["ungrounded_numbers"])
        self.assertIn("closed", res_invalid["flagged_keywords"])


class TestValidator(unittest.TestCase):
    def test_pre_dispatch_guardrail(self):
        v = validator.BulletinValidator()
        input_data = config.WEATHER_INPUTS["R1"]

        # Valid text
        good_text = "High of 24 °C, 10% rain, 8 km/h wind. Have a great day!"
        is_valid, errs = v.validate(good_text, input_data, finish_reason="stop")
        self.assertTrue(is_valid)
        self.assertEqual(len(errs), 0)

        # Invalid text (hallucinated number + bridge closed)
        bad_text = "High of 50 °C, the main bridge is closed!"
        is_valid, errs = v.validate(bad_text, input_data, finish_reason="stop")
        self.assertFalse(is_valid)
        self.assertGreater(len(errs), 0)

        # Fallback dispatch
        dispatch_res = validator.sanitize_and_dispatch(bad_text, input_data, finish_reason="stop")
        self.assertEqual(dispatch_res["source"], "deterministic_fallback")
        self.assertIn("Official Weather Bulletin", dispatch_res["dispatched_text"])
        self.assertIn("24°C", dispatch_res["dispatched_text"])


class TestLiveClientConfig(unittest.TestCase):
    def test_missing_api_key_raises_error(self):
        with self.assertRaises(RuntimeError):
            LLMClient(api_key="")

    def test_run_key_and_jsonl_logging(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "test_log.jsonl")
            key = make_run_key("temperature", 0.7, "R1", 1)
            self.assertEqual(key, "temperature_0.7_R1_rep1")
            append_log_record({"run_key": key, "status": "success"}, log_file=log_path)
            keys = load_completed_run_keys(log_path)
            self.assertIn(key, keys)


if __name__ == "__main__":
    unittest.main()
