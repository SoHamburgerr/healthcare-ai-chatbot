"""Streamlit web interface for MedAssist AI - Healthcare Chatbot."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.chatbot import PROVIDER_MODELS, ChatbotError, HealthcareChatbot
from src.history import ChatHistoryManager
from src.prompts import (
    MEDICAL_DISCLAIMER,
    QUICK_HEALTH_PROMPTS,
    SUPPORTED_LANGUAGES,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
HISTORY_DIR = BASE_DIR / "chat_history"

st.set_page_config(
    page_title="MedAssist AI - Healthcare Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = ChatHistoryManager.create_session_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "language" not in st.session_state:
        st.session_state.language = "English"
    if "last_audio_hash" not in st.session_state:
        st.session_state.last_audio_hash = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "live_models" not in st.session_state:
        st.session_state.live_models = {}


def handle_user_query(
    query: str,
    chatbot: HealthcareChatbot,
    history_manager: ChatHistoryManager,
    language: str,
    model_name: str,
    demo_mode: bool,
) -> None:
    """Append user query, call chatbot, save history, and display response."""
    timestamp = datetime.now().strftime("%H:%M")
    st.session_state.messages.append(
        {"role": "user", "content": query, "timestamp": timestamp}
    )

    with st.chat_message("user"):
        st.markdown(query)
        st.caption(f"Sent at {timestamp}")

    with st.chat_message("assistant"):
        with st.spinner("Consulting MedAssist AI..."):
            try:
                result = chatbot.generate_response(
                    user_message=query,
                    conversation_history=st.session_state.messages[:-1],
                    language=language,
                    demo_mode=demo_mode,
                )
                reply = result["reply"]
                reply_time = datetime.now().strftime("%H:%M")

                if result["is_emergency"]:
                    st.error("Emergency warning signs detected in your message.")
                st.markdown(reply)
                st.caption(f"MedAssist AI ({result['model']}) • {reply_time}")

                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "timestamp": reply_time}
                )
                history_manager.save_session(
                    session_id=st.session_state.session_id,
                    messages=st.session_state.messages,
                    language=language,
                    model=model_name,
                )
            except (ChatbotError, ValueError) as exc:
                st.error(str(exc))


def main() -> None:
    """Run the MedAssist AI Streamlit application."""
    init_session_state()
    history_manager = ChatHistoryManager(storage_dir=HISTORY_DIR)

    # Sidebar configuration
    with st.sidebar:
        st.title("🩺 MedAssist AI")
        st.caption("Healthcare Chatbot • Gemini & OpenAI-Compatible API")

        provider_label = st.selectbox(
            "AI Provider",
            options=["Google Gemini (Recommended)", "OpenAI"],
            index=0,
        )
        provider = "gemini" if provider_label.startswith("Google Gemini") else "openai"

        default_env_key = (
            os.getenv("GEMINI_API_KEY", "")
            if provider == "gemini"
            else os.getenv("OPENAI_API_KEY", "")
        )
        key_label = "Gemini API Key" if provider == "gemini" else "OpenAI API Key"
        key_help = (
            "Loaded from GEMINI_API_KEY in .env if set, or paste your AIza... key from Google AI Studio."
            if provider == "gemini"
            else "Loaded from OPENAI_API_KEY in .env if set, or paste your sk-... key."
        )
        api_key_input = st.text_input(
            key_label,
            value=default_env_key,
            type="password",
            help=key_help,
        )

        model_options = st.session_state.live_models.get(
            provider, PROVIDER_MODELS[provider]
        )
        model_name = st.selectbox(
            "Model",
            options=model_options,
            index=0,
        )
        if api_key_input.strip() and st.button(
            "🔄 Fetch Live Models", use_container_width=True
        ):
            try:
                temp_bot = HealthcareChatbot(
                    api_key=api_key_input, provider=provider
                )
                fetched = temp_bot.list_available_models()
                if provider == "gemini":
                    gemini_only = [m for m in fetched if "gemini" in m.lower()]
                    fetched = gemini_only or fetched
                if fetched:
                    st.session_state.live_models[provider] = fetched
                    st.rerun()
                else:
                    st.warning("No models returned for this API key.")
            except ChatbotError as exc:
                st.error(str(exc))

        language = st.selectbox(
            "Response Language (Multilingual)",
            options=SUPPORTED_LANGUAGES,
            index=SUPPORTED_LANGUAGES.index(st.session_state.language),
        )
        st.session_state.language = language

        temperature = st.slider(
            "Response Creativity (Temperature)",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.1,
        )

        demo_mode = st.toggle(
            "Offline Demo Mode (No API Key)",
            value=not bool(api_key_input.strip()),
            help="Preview healthcare responses offline without calling the API.",
        )

        st.divider()
        st.subheader("Conversation Controls")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🆕 New Chat", use_container_width=True):
                st.session_state.session_id = ChatHistoryManager.create_session_id()
                st.session_state.messages = []
                st.session_state.last_audio_hash = None
                st.rerun()
        with col2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                history_manager.delete_session(st.session_state.session_id)
                st.rerun()

        # Download transcript options
        if st.session_state.messages:
            st.markdown("**Download Conversation**")
            txt_data = history_manager.export_as_text(
                st.session_state.messages,
                st.session_state.session_id,
                language,
            )
            md_data = history_manager.export_as_markdown(
                st.session_state.messages,
                st.session_state.session_id,
                language,
            )
            json_data = history_manager.export_as_json(
                st.session_state.messages,
                st.session_state.session_id,
                language,
            )

            dl_col1, dl_col2, dl_col3 = st.columns(3)
            with dl_col1:
                st.download_button(
                    "TXT",
                    data=txt_data,
                    file_name=f"{st.session_state.session_id}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with dl_col2:
                st.download_button(
                    "MD",
                    data=md_data,
                    file_name=f"{st.session_state.session_id}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl_col3:
                st.download_button(
                    "JSON",
                    data=json_data,
                    file_name=f"{st.session_state.session_id}.json",
                    mime="application/json",
                    use_container_width=True,
                )

        st.divider()
        st.subheader("Saved Chat History")
        saved_sessions = history_manager.list_sessions()
        if not saved_sessions:
            st.caption("No saved consultations yet.")
        else:
            for item in saved_sessions[:10]:
                sid = item["session_id"]
                label = f"{item['title']} ({item['message_count']} msgs)"
                if st.button(label, key=f"load_{sid}", use_container_width=True):
                    loaded = history_manager.load_session(sid)
                    if loaded:
                        st.session_state.session_id = loaded["session_id"]
                        st.session_state.messages = loaded.get("messages", [])
                        loaded_lang = loaded.get("language", "English")
                        if loaded_lang in SUPPORTED_LANGUAGES:
                            st.session_state.language = loaded_lang
                        st.rerun()

    # Main content area
    st.title("🩺 MedAssist AI — Healthcare Assistant")
    st.info(MEDICAL_DISCLAIMER)

    chatbot = HealthcareChatbot(
        api_key=api_key_input,
        provider=provider,
        model=model_name,
        temperature=temperature,
    )

    # Quick healthcare prompt chips when chat is empty
    if not st.session_state.messages:
        st.markdown("#### Try a sample healthcare question:")
        prompt_cols = st.columns(2)
        for idx, sample in enumerate(QUICK_HEALTH_PROMPTS):
            with prompt_cols[idx % 2]:
                if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = sample
                    st.rerun()

    # Render existing conversation
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("timestamp"):
                st.caption(message["timestamp"])

    # Voice-based interaction section
    with st.expander("🎙️ Voice Input (Speak your healthcare question)", expanded=False):
        voice_engine = "Gemini multimodal audio" if provider == "gemini" else "OpenAI Whisper"
        st.caption(
            f"Record your question using your microphone. Speech is transcribed via "
            f"{voice_engine} in your selected language."
        )
        audio_value = st.audio_input("Record voice message")
        if audio_value is not None:
            audio_bytes = audio_value.getvalue()
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if audio_hash != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = audio_hash
                if demo_mode or not chatbot.is_configured:
                    st.warning(
                        "Voice transcription requires an active API key and "
                        "Offline Demo Mode turned off."
                    )
                else:
                    try:
                        with st.spinner("Transcribing voice input..."):
                            spoken_text = chatbot.transcribe_audio(
                                audio_bytes=audio_bytes,
                                language=language,
                            )
                        if spoken_text:
                            st.success(f"Transcribed: {spoken_text}")
                            st.session_state.pending_prompt = spoken_text
                            st.rerun()
                        else:
                            st.warning("Could not detect speech. Please try recording again.")
                    except ChatbotError as exc:
                        st.error(str(exc))

    # Process clicked sample prompt or voice transcript
    if st.session_state.pending_prompt:
        queued_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        handle_user_query(
            query=queued_prompt,
            chatbot=chatbot,
            history_manager=history_manager,
            language=language,
            model_name=model_name,
            demo_mode=demo_mode,
        )

    # Standard chat input box
    user_input = st.chat_input(
        f"Ask a healthcare question in {language}..."
    )
    if user_input:
        handle_user_query(
            query=user_input,
            chatbot=chatbot,
            history_manager=history_manager,
            language=language,
            model_name=model_name,
            demo_mode=demo_mode,
        )


if __name__ == "__main__":
    main()
