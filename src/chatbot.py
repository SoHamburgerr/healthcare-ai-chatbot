"""OpenAI-compatible API client wrapper supporting Google Gemini and OpenAI."""

from __future__ import annotations

import base64
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

from src.prompts import LANGUAGE_CODES, build_healthcare_system_prompt
from src.safety import EMERGENCY_ALERT_MESSAGE, check_emergency_red_flags

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

PROVIDER_MODELS = {
    "gemini": [
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-4-neon",
    ],
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
}


class ChatbotError(RuntimeError):
    """Raised when the AI API request cannot be completed."""


class HealthcareChatbot:
    """Handles healthcare chat completions and voice transcription via Gemini or OpenAI."""

    def __init__(
        self,
        api_key: str | None = None,
        provider: str = "gemini",
        model: str | None = None,
        temperature: float = 0.4,
        max_history_messages: int = 12,
    ) -> None:
        self.provider = provider.lower() if provider else "gemini"
        if self.provider not in PROVIDER_MODELS:
            self.provider = "gemini"

        self.api_key = (api_key or "").strip()
        self.model = model or PROVIDER_MODELS[self.provider][0]
        self.temperature = temperature
        self.max_history_messages = max_history_messages

        if self.api_key:
            if self.provider == "gemini":
                self._client: OpenAI | None = OpenAI(
                    api_key=self.api_key,
                    base_url=GEMINI_OPENAI_BASE_URL,
                )
            else:
                self._client = OpenAI(api_key=self.api_key)
        else:
            self._client = None

    @property
    def is_configured(self) -> bool:
        """Return True if an API key is present."""
        return self._client is not None

    def generate_response(
        self,
        user_message: str,
        conversation_history: list[dict[str, Any]],
        language: str = "English",
        demo_mode: bool = False,
    ) -> dict[str, Any]:
        """Generate a healthcare response from Gemini/OpenAI API (or demo fallback)."""
        cleaned_message = user_message.strip()
        if not cleaned_message:
            raise ValueError("Please enter a valid healthcare question.")

        is_emergency = check_emergency_red_flags(cleaned_message)

        if demo_mode:
            reply_text = self._generate_demo_reply(cleaned_message, language)
            used_model = "demo-mode"
        else:
            if not self._client:
                key_name = "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
                raise ChatbotError(
                    f"API key is missing. Add {key_name} to your .env file "
                    "or paste it in the sidebar, or enable Offline Demo Mode for preview."
                )
            reply_text, used_model = self._call_chat_completion(
                cleaned_message=cleaned_message,
                conversation_history=conversation_history,
                language=language,
            )

        if is_emergency:
            reply_text = f"**{EMERGENCY_ALERT_MESSAGE}**\n\n---\n\n{reply_text}"

        return {
            "reply": reply_text,
            "is_emergency": is_emergency,
            "model": used_model,
        }

    def _call_chat_completion(
        self,
        cleaned_message: str,
        conversation_history: list[dict[str, Any]],
        language: str,
    ) -> tuple[str, str]:
        """Send system prompt, recent history, and user message with retry & fallback."""
        assert self._client is not None
        system_prompt = build_healthcare_system_prompt(language=language)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        recent_history = conversation_history[-self.max_history_messages :]
        for item in recent_history:
            role = item.get("role")
            content = item.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        if not recent_history or recent_history[-1].get("content") != cleaned_message:
            messages.append({"role": "user", "content": cleaned_message})

        provider_label = "Gemini" if self.provider == "gemini" else "OpenAI"

        # Try chosen model first, then fall back to alternate Gemini models on 503/429.
        candidate_models = [self.model]
        if self.provider == "gemini":
            for fallback in ("gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"):
                if fallback not in candidate_models:
                    candidate_models.append(fallback)

        last_transient_error: Exception | None = None
        for model_index, target_model in enumerate(candidate_models):
            attempts = 2 if model_index == 0 else 1
            for attempt in range(attempts):
                try:
                    completion = self._client.chat.completions.create(
                        model=target_model,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=900,
                    )
                    content = completion.choices[0].message.content
                    reply = (content or "").strip() or (
                        "I could not generate a response. Please try again."
                    )
                    return reply, target_model
                except AuthenticationError as exc:
                    raise ChatbotError(
                        f"Invalid {provider_label} API key. Please check your key in .env or the sidebar."
                    ) from exc
                except NotFoundError as exc:
                    if model_index == 0:
                        raise ChatbotError(
                            f"{provider_label} model '{target_model}' was not found (404). "
                            "Select a different model or click 'Fetch Live Models' in the sidebar."
                        ) from exc
                    last_transient_error = exc
                    break
                except (InternalServerError, RateLimitError) as exc:
                    last_transient_error = exc
                    if attempt + 1 < attempts:
                        time.sleep(1.5)
                        continue
                    break
                except APIConnectionError as exc:
                    raise ChatbotError(
                        f"Network error while connecting to {provider_label} API. Check your internet connection."
                    ) from exc
                except APIError as exc:
                    status_code = getattr(exc, "status_code", None)
                    if status_code in (429, 500, 502, 503, 504):
                        last_transient_error = exc
                        if attempt + 1 < attempts:
                            time.sleep(1.5)
                            continue
                        break
                    raise ChatbotError(f"{provider_label} API returned an error: {exc}") from exc

        raise ChatbotError(
            f"{provider_label} servers are temporarily busy/unavailable (503/429) across "
            "tried models. Wait a few seconds and retry, or click 'Fetch Live Models' in the sidebar."
        ) from last_transient_error

    def list_available_models(self) -> list[str]:
        """Fetch live model IDs accessible with the configured API key."""
        if not self._client:
            return []
        try:
            models_page = self._client.models.list()
            names: list[str] = []
            for item in getattr(models_page, "data", []):
                model_id = getattr(item, "id", "")
                if model_id:
                    clean_id = model_id.removeprefix("models/")
                    names.append(clean_id)
            return names
        except APIError as exc:
            raise ChatbotError(f"Could not fetch models: {exc}") from exc

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        language: str = "English",
        filename: str = "voice_input.wav",
    ) -> str:
        """Transcribe spoken healthcare queries using Gemini multimodal or OpenAI Whisper."""
        if not audio_bytes:
            raise ValueError("Recorded audio is empty.")
        if not self._client:
            raise ChatbotError("Voice transcription requires an active Gemini or OpenAI API key.")

        try:
            if self.provider == "gemini":
                encoded_audio = base64.b64encode(audio_bytes).decode("utf-8")
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        f"Transcribe the spoken audio accurately in {language}. "
                                        "Return only the transcribed text with no extra commentary."
                                    ),
                                },
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": encoded_audio,
                                        "format": "wav",
                                    },
                                },
                            ],
                        }
                    ],
                )
                content = response.choices[0].message.content
                return (content or "").strip()

            lang_code = LANGUAGE_CODES.get(language, "en")
            transcript = self._client.audio.transcriptions.create(
                model="whisper-1",
                file=(filename, audio_bytes, "audio/wav"),
                language=lang_code,
            )
            text = getattr(transcript, "text", "") or ""
            return text.strip()
        except AuthenticationError as exc:
            raise ChatbotError("Invalid API key for voice transcription.") from exc
        except APIError as exc:
            raise ChatbotError(f"Voice transcription error: {exc}") from exc

    @staticmethod
    def _generate_demo_reply(user_message: str, language: str) -> str:
        """Provide a structured offline sample response when Demo Mode is enabled."""
        lower = user_message.lower()
        if "dehydration" in lower or "water" in lower:
            body = (
                "Common signs of dehydration include dry mouth, thirst, dark yellow urine, "
                "fatigue, and dizziness.\n\n"
                "**Prevention tips:**\n"
                "- Sip water consistently throughout the day.\n"
                "- Include oral rehydration salts (ORS) or electrolyte fluids after heavy sweating or fever.\n"
                "- Eat water-rich fruits and vegetables like cucumber, watermelon, and oranges.\n\n"
                "Seek medical care if someone cannot keep fluids down, feels confused, or has very little urination."
            )
        elif "blood pressure" in lower or "bp" in lower:
            body = (
                "For most adults, a normal blood pressure reading is around **below 120/80 mmHg**.\n\n"
                "**Healthy habits to support blood pressure:**\n"
                "- Reduce excess salt/sodium intake and processed foods.\n"
                "- Aim for 30 minutes of moderate physical activity most days.\n"
                "- Manage stress, prioritize 7-8 hours of sleep, and monitor readings regularly.\n\n"
                "Consult a physician before starting or adjusting any blood pressure medication."
            )
        elif "burn" in lower or "first aid" in lower:
            body = (
                "For a **minor superficial burn**:\n"
                "1. Cool the area under cool (not ice-cold) running water for 10 to 20 minutes.\n"
                "2. Gently remove tight rings or watches near the area before swelling starts.\n"
                "3. Cover loosely with a clean, sterile, non-stick bandage.\n"
                "4. Avoid applying butter, toothpaste, or popping blisters.\n\n"
                "Seek urgent medical care for deep, large, electrical, chemical, or facial burns."
            )
        elif "diabetes" in lower or "diet" in lower:
            body = (
                "A balanced meal pattern for blood sugar management focuses on steady nutrition:\n"
                "- **Half your plate:** Non-starchy vegetables (spinach, broccoli, salad greens).\n"
                "- **Quarter plate:** Lean protein (dal, paneer, eggs, fish, chicken, tofu).\n"
                "- **Quarter plate:** High-fiber complex carbs (whole grains, millets, brown rice, oats).\n"
                "- Limit sugary drinks and refined snacks, and consult a registered dietitian or doctor for personalized targets."
            )
        else:
            body = (
                f"Thank you for your healthcare question: *\"{user_message}\"*\n\n"
                "**General Guidance (Offline Demo Mode):**\n"
                "- Track when symptoms started, how severe they are, and any triggers.\n"
                "- Maintain hydration, rest, and avoid self-medicating with prescription drugs.\n"
                "- Consult a qualified doctor for an accurate clinical evaluation.\n\n"
                "*(Connect your Gemini or OpenAI API key in `.env` or the sidebar to receive live AI responses.)*"
            )

        return (
            f"*[Demo Mode | Selected Language: {language}]*\n\n"
            f"{body}\n\n"
            "*Note: This information is for educational awareness only and is not a medical diagnosis.*"
        )
