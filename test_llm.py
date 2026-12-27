from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree

from backend.Engine import db, llm, llm_usage


class GeminiLlmTests(unittest.TestCase):
    def test_gemini_api_key_configures_chat(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            self.assertTrue(llm.is_configured())

    def test_complete_uses_gemini_generate_content_format(self) -> None:
        response = {
            "candidates": [
                {"content": {"parts": [{"text": "Hello "}, {"text": "there."}]}}
            ]
        }
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "Hi."},
            {"role": "user", "content": "Continue."},
        ]
        with (
            patch("backend.Engine.privacy.is_enabled", return_value=False),
            patch.object(llm, "is_configured", return_value=True),
            patch.object(llm, "_post", return_value=response) as post,
        ):
            result = llm._complete(
                messages,
                temperature=0.5,
                max_tokens=50,
                timeout=3.0,
            )

        self.assertEqual(result, "Hello there.")
        post.assert_called_once_with(
            "/models/gemini-3.5-flash-lite:generateContent",
            {
                "contents": [
                    {"role": "user", "parts": [{"text": "Say hello."}]},
                    {"role": "model", "parts": [{"text": "Hi."}]},
                    {"role": "user", "parts": [{"text": "Continue."}]},
                ],
                "generationConfig": {
                    "temperature": 0.5,
                    "maxOutputTokens": 50,
                },
                "systemInstruction": {"parts": [{"text": "Be concise."}]},
            },
            3.0,
        )

    def test_post_records_gemini_token_usage_without_storing_prompt(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {
                "usageMetadata": {
                    "promptTokenCount": 17,
                    "candidatesTokenCount": 8,
                }
            }
        ).encode()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("urllib.request.urlopen", return_value=response),
            patch("backend.Engine.db.record_llm_usage") as record,
        ):
            result = llm._post("/models/test:generateContent", {}, timeout=1.0)

        self.assertIn("usageMetadata", result)
        record.assert_called_once()
        self.assertEqual(record.call_args.args, ("gemini-3.5-flash-lite",))
        self.assertEqual(
            {key: value for key, value in record.call_args.kwargs.items() if key != "latency_ms"},
            {
                "success": True,
                "input_tokens": 17,
                "output_tokens": 8,
                "used_tokens": 25,
            },
        )

    def test_daily_usage_tracks_limits_requests_responses_and_latency(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "usage.db"
            db.record_llm_usage(
                "gemini-3.5-flash-lite",
                success=True,
                input_tokens=17,
                output_tokens=8,
                used_tokens=25,
                latency_ms=300,
                database_path=database_path,
            )
            db.record_llm_usage(
                "gemini-3.5-flash-lite",
                success=False,
                database_path=database_path,
            )
            db.set_llm_daily_token_limit(
                "gemini-3.5-flash-lite",
                100,
                database_path=database_path,
            )

            usage = db.get_llm_usage(
                "gemini-3.5-flash-lite",
                database_path=database_path,
            )
            history = db.get_llm_usage_history(
                "gemini-3.5-flash-lite",
                days=7,
                database_path=database_path,
            )

        self.assertEqual(usage["usedTokens"], 25)
        self.assertEqual(usage["remainingTokens"], 75)
        self.assertEqual(usage["requestCount"], 2)
        self.assertEqual(usage["responseCount"], 1)
        self.assertEqual(usage["errorCount"], 1)
        self.assertEqual(usage["averageResponseTimeMs"], 300)
        self.assertEqual(usage["inputTokens"], 17)
        self.assertEqual(usage["outputTokens"], 8)
        self.assertEqual(len(history), 7)
        self.assertEqual(history[-1]["usedTokens"], 25)

    def test_usage_chart_is_valid_svg_with_token_series(self) -> None:
        svg = llm_usage.usage_chart_svg(
            [
                {
                    "date": "2026-12-25",
                    "inputTokens": 120,
                    "outputTokens": 80,
                    "usedTokens": 200,
                }
            ]
        )

        root = ElementTree.fromstring(svg)
        self.assertEqual(root.attrib["viewBox"], "0 0 760 330")
        self.assertIn("Tokens used", svg)
        self.assertIn("Input", svg)
        self.assertIn("Output", svg)

if __name__ == "__main__":
    unittest.main()
