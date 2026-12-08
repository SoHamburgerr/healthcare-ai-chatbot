"""Unit tests for MedAssist AI Healthcare Chatbot."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Allow running unit tests even before third-party packages are installed.
if "openai" not in sys.modules:
    try:
        import openai  # noqa: F401
    except ModuleNotFoundError:
        fake_openai = types.ModuleType("openai")

        class _FakeOpenAIError(Exception):
            pass

        fake_openai.OpenAI = MagicMock()
        fake_openai.APIError = _FakeOpenAIError
        fake_openai.AuthenticationError = type("AuthenticationError", (_FakeOpenAIError,), {})
        fake_openai.InternalServerError = type("InternalServerError", (_FakeOpenAIError,), {})
        fake_openai.NotFoundError = type("NotFoundError", (_FakeOpenAIError,), {})
        fake_openai.RateLimitError = type("RateLimitError", (_FakeOpenAIError,), {})
        fake_openai.APIConnectionError = type("APIConnectionError", (_FakeOpenAIError,), {})
        sys.modules["openai"] = fake_openai

from src.chatbot import (
    GEMINI_OPENAI_BASE_URL,
    ChatbotError,
    HealthcareChatbot,
)
from src.history import ChatHistoryManager
from src.prompts import build_healthcare_system_prompt
from src.safety import check_emergency_red_flags


class TestPromptsAndSafety(unittest.TestCase):
    def test_system_prompt_contains_language_and_domain(self) -> None:
        prompt = build_healthcare_system_prompt("Kannada")
        self.assertIn("Kannada", prompt)
        self.assertIn("MedAssist AI", prompt)
        self.assertIn("healthcare", prompt.lower())

    def test_emergency_red_flag_detection(self) -> None:
        self.assertTrue(check_emergency_red_flags("I am having severe chest pain"))
        self.assertTrue(check_emergency_red_flags("Sudden difficulty breathing right now"))
        self.assertFalse(check_emergency_red_flags("What are good foods for iron deficiency?"))
        self.assertFalse(check_emergency_red_flags(""))


class TestChatHistoryManager(unittest.TestCase):
    def test_save_load_list_delete_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manager = ChatHistoryManager(storage_dir=Path(tmp_dir))
            messages = [
                {"role": "user", "content": "Symptoms of dehydration?", "timestamp": "10:00"},
                {"role": "assistant", "content": "Dry mouth and thirst.", "timestamp": "10:01"},
            ]
            manager.save_session("session_test_1", messages, language="Hindi")

            sessions = manager.list_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["session_id"], "session_test_1")
            self.assertEqual(sessions[0]["message_count"], 2)

            loaded = manager.load_session("session_test_1")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["language"], "Hindi")

            txt = manager.export_as_text(messages, "session_test_1", "Hindi")
            self.assertIn("MedAssist AI", txt)
            self.assertIn("Symptoms of dehydration?", txt)

            md = manager.export_as_markdown(messages, "session_test_1", "Hindi")
            self.assertIn("# MedAssist AI", md)

            exported_json = json.loads(
                manager.export_as_json(messages, "session_test_1", "Hindi")
            )
            self.assertEqual(len(exported_json["messages"]), 2)

            self.assertTrue(manager.delete_session("session_test_1"))
            self.assertIsNone(manager.load_session("session_test_1"))


class TestHealthcareChatbot(unittest.TestCase):
    def test_gemini_provider_uses_gemini_base_url(self) -> None:
        with patch("src.chatbot.OpenAI") as mock_openai_cls:
            bot = HealthcareChatbot(api_key="AIza-test-key", provider="gemini")
            self.assertEqual(bot.model, "gemini-3.8-flash")
            mock_openai_cls.assert_called_once_with(
                api_key="AIza-test-key",
                base_url=GEMINI_OPENAI_BASE_URL,
            )

    def test_demo_mode_response_and_emergency_banner(self) -> None:
        bot = HealthcareChatbot(api_key=None, provider="gemini")
        res = bot.generate_response(
            user_message="What are symptoms of dehydration?",
            conversation_history=[],
            language="English",
            demo_mode=True,
        )
        self.assertFalse(res["is_emergency"])
        self.assertIn("dehydration", res["reply"].lower())

        urgent = bot.generate_response(
            user_message="I have chest pain",
            conversation_history=[],
            language="English",
            demo_mode=True,
        )
        self.assertTrue(urgent["is_emergency"])
        self.assertIn("URGENT MEDICAL NOTICE", urgent["reply"])

    def test_missing_api_key_raises_chatbot_error(self) -> None:
        bot = HealthcareChatbot(api_key="", provider="gemini")
        with self.assertRaises(ChatbotError) as ctx:
            bot.generate_response(
                user_message="How to reduce fever?",
                conversation_history=[],
                demo_mode=False,
            )
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_mocked_gemini_completion_and_audio_transcription(self) -> None:
        bot = HealthcareChatbot(
            api_key="AIza-test-key",
            provider="gemini",
            model="gemini-3.8-flash",
        )
        mock_client = MagicMock()
        mock_message = MagicMock()
        mock_message.content = "Drink plenty of fluids and rest."
        mock_choice = MagicMock()
        mock_choice.message = mock_message
        mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
        bot._client = mock_client

        result = bot.generate_response(
            user_message="How to treat a mild cold?",
            conversation_history=[],
            language="Spanish",
            demo_mode=False,
        )
        self.assertEqual(result["model"], "gemini-3.8-flash")
        self.assertIn("Drink plenty of fluids", result["reply"])

        mock_message.content = "What helps a sore throat?"
        transcript = bot.transcribe_audio(b"RIFF....", language="English")
        self.assertEqual(transcript, "What helps a sore throat?")

    def test_list_available_models_strips_prefix(self) -> None:
        bot = HealthcareChatbot(api_key="AIza-test-key", provider="gemini")
        mock_client = MagicMock()
        m1 = MagicMock()
        m1.id = "models/gemini-3.8-flash"
        m2 = MagicMock()
        m2.id = "gemini-4-hydrogen"
        mock_client.models.list.return_value = MagicMock(data=[m1, m2])
        bot._client = mock_client

        self.assertEqual(
            bot.list_available_models(),
            ["gemini-3.8-flash", "gemini-4-hydrogen"],
        )

    def test_503_retries_and_falls_back_to_another_gemini_model(self) -> None:
        from openai import InternalServerError

        bot = HealthcareChatbot(
            api_key="AIza-test-key",
            provider="gemini",
            model="gemini-3.8-flash",
        )
        mock_client = MagicMock()
        mock_message = MagicMock()
        mock_message.content = "Fallback model response."
        mock_choice = MagicMock()
        mock_choice.message = mock_message

        err_503 = InternalServerError("503 Service Unavailable")
        mock_client.chat.completions.create.side_effect = [
            err_503,
            err_503,
            MagicMock(choices=[mock_choice]),
        ]
        bot._client = mock_client

        with patch("src.chatbot.time.sleep"):
            result = bot.generate_response(
                user_message="How much water daily?",
                conversation_history=[],
                language="English",
                demo_mode=False,
            )

        self.assertEqual(result["model"], "gemini-3.5-flash-lite")
        self.assertIn("Fallback model response.", result["reply"])

    def test_mocked_openai_whisper_transcription(self) -> None:
        bot = HealthcareChatbot(
            api_key="sk-test-key",
            provider="openai",
            model="gpt-4o-mini",
        )
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = MagicMock(
            text="Tips for better sleep?"
        )
        bot._client = mock_client

        transcript = bot.transcribe_audio(b"RIFF....", language="English")
        self.assertEqual(transcript, "Tips for better sleep?")


if __name__ == "__main__":
    unittest.main()
