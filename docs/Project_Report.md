# Project Report: Design and Develop an Intelligent Healthcare Chatbot Using OpenAI API

**Institution:** Angadi Institute of Technology and Management (AITM), Belagavi  
**Department:** Department of Computer Science & Engineering  
**Course:** Artificial Intelligence (`BCS515B`) — Semester 5 (Sections A, B & C)  
**Assignment:** Assignment 1 (Marks: 25)  
**Faculty:** Prof. Pooja K  
**Student Name:** *[Enter Your Name]*  
**USN:** *[Enter Your USN]*  
**Date:** *[Enter Submission Date]*  

---

## 1. Introduction

Conversational Artificial Intelligence (AI) has transformed how users access information across industries, and healthcare is one of the highest-impact domains. Patients frequently seek immediate, easy-to-understand explanations regarding general symptoms, preventive wellness, nutrition, first-aid steps, and medical terminology before or between doctor visits.

This project presents **MedAssist AI**, an intelligent **Healthcare Domain Chatbot** built using **Python**, **Streamlit**, and the **OpenAI API**. The application accepts both text and spoken user queries, enforces healthcare-specific safety rules and emergency red-flag detection, responds in multiple languages, maintains persistent conversation history, and allows users to export transcripts.

---

## 2. Problem Statement

General-purpose search engines often return overwhelming, unverified, or technically dense medical pages when patients look up health questions. Meanwhile, non-specialized chatbots may drift off-topic, fail to maintain conversational context, lack multilingual accessibility, or omit critical medical disclaimers and emergency warnings.

There is a need for an accessible, user-friendly conversational AI application specifically tailored to the **healthcare domain** that:
- Delivers structured, empathetic, and medically responsible educational guidance using the OpenAI API.
- Supports regional and global languages as well as voice input for broader accessibility.
- Detects urgent medical red-flag phrases and displays immediate emergency advisories.
- Lets users save, revisit, clear, and download their consultation transcripts.

---

## 3. Objectives

1. **OpenAI-Compatible API Integration:** Integrate the official `openai` Python SDK configured with Google Gemini's OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`) supporting `gemini-2.5-flash` / `gemini-2.5-pro` (as well as OpenAI models and audio transcription).
2. **Healthcare Domain Specialization:** Engineer a dedicated system prompt and safety screening layer focused on healthcare awareness, preventive care, nutrition, and first aid.
3. **User-Friendly Interface:** Build an intuitive web chat interface using Streamlit with quick sample queries and clear visual disclaimers.
4. **Enhanced Functional Features:** Implement all recommended assignment enhancements:
   - Domain-specific healthcare behavior
   - Voice-based interaction
   - Multilingual support (English, Hindi, Kannada, Spanish, French, German, Tamil, Telugu, Marathi)
   - Persistent chat history storage
   - Clear / New conversation controls
   - Downloadable conversation transcripts (`.txt`, `.md`, `.json`)

---

## 4. System Architecture

The system follows a clean layered architecture separating presentation, domain logic, safety screening, AI API communication, and persistence:

```text
+-------------------------------------------------------------------+
|                   Streamlit Web UI (app.py)                       |
|  - Text Chat Input (st.chat_input)                                |
|  - Voice Recorder (st.audio_input)                                |
|  - Language, Model, Demo Mode & History Sidebar                   |
|  - Transcript Download Buttons (TXT / MD / JSON)                  |
+-------------------------------+-----------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
|               Application & Domain Layer (src/)                   |
|  +-----------------------+   +---------------------------------+  |
|  | safety.py             |   | prompts.py                      |  |
|  | Emergency Red-Flag    |   | Healthcare System Prompt &      |  |
|  | Regex Screening       |   | Multilingual Configuration      |  |
|  +-----------------------+   +---------------------------------+  |
|  +-----------------------+   +---------------------------------+  |
|  | chatbot.py            |   | history.py                      |  |
|  | HealthcareChatbot     |   | ChatHistoryManager              |  |
|  | (OpenAI + Demo Mode)  |   | (JSON Save/Load + Export)       |  |
|  +-----------+-----------+   +----------------+----------------+  |
+--------------|--------------------------------|-------------------+
               |                                |
               v                                v
+------------------------------+   +--------------------------------+
|        OpenAI API Cloud      |   |      Local JSON Storage        |
|  - Chat Completions (GPT)    |   |   chat_history/session_*.json  |
|  - Audio Transcriptions      |   +--------------------------------+
|    (Whisper: whisper-1)      |
+------------------------------+
```

### Workflow
1. User enters a text query or records a voice message in the Streamlit interface.
2. If voice input is used, audio bytes are sent to OpenAI's `whisper-1` model to transcribe speech into text.
3. `safety.py` scans the query for urgent medical keywords (e.g., chest pain, severe bleeding, difficulty breathing).
4. `prompts.py` builds a healthcare-specific system prompt instructing the model to respond in the user's chosen language without diagnosing or prescribing.
5. `chatbot.py` sends the system prompt plus recent conversation history to OpenAI's `chat.completions.create` endpoint (or generates an offline sample in Demo Mode).
6. If emergency keywords were detected, an urgent emergency alert banner is prepended to the reply.
7. `history.py` saves the updated session to `chat_history/` and makes transcripts available for download.

---

## 5. Tools and Technologies Used

| Component | Technology / Library | Purpose |
| :--- | :--- | :--- |
| Programming Language | Python 3.10+ | Core application logic and modular backend |
| AI Language Model API | OpenAI Python SDK (`openai`) + Gemini API | `OpenAI` client pointed to Gemini's OpenAI-compatible endpoint (`gemini-2.5-flash`, `gemini-2.5-pro`) or OpenAI (`gpt-4o-mini`) |
| Speech-to-Text API | Gemini Multimodal Audio / Whisper | Transcribing user voice recordings to text |
| Web UI Framework | Streamlit (`streamlit`) | Interactive chat UI, sidebar controls, audio input, downloads |
| Environment Config | `python-dotenv` | Loading `GEMINI_API_KEY` / `OPENAI_API_KEY` securely from `.env` |
| Persistence & Export | Python `json`, `pathlib`, `datetime` | Saving chat sessions and exporting TXT/MD/JSON transcripts |
| Testing | Python `unittest` & `unittest.mock` | Automated unit testing of safety, history, and API wrapper |
| IDE | Visual Studio Code (VS Code) | Code editing, virtual environment, and terminal execution |

---

## 6. Implementation Details

### 6.1 Healthcare Prompt & Multilingual Design (`src/prompts.py`)
`build_healthcare_system_prompt(language)` defines the assistant persona (**MedAssist AI**), restricts responses to health/wellness topics, prohibits prescribing or claiming clinical diagnoses, encourages consulting qualified doctors, and enforces the target language selected by the user.

### 6.2 Emergency Red-Flag Screening (`src/safety.py`)
`check_emergency_red_flags(user_message)` evaluates incoming messages against critical symptom regex patterns (`chest pain`, `difficulty breathing`, `severe bleeding`, `stroke`, `overdose`, etc.). Whenever triggered, `EMERGENCY_ALERT_MESSAGE` is prominently attached so users seek immediate medical services (112/108/911).

### 6.3 OpenAI-Compatible & Gemini API Integration (`src/chatbot.py`)
`HealthcareChatbot` initializes `OpenAI(api_key=..., base_url="https://generativelanguage.googleapis.com/v1beta/openai/")` for Google Gemini (or standard `OpenAI(api_key=...)` for OpenAI) and exposes:
- `generate_response(...)`: Sends the healthcare system prompt and up to the last 12 conversation messages to `client.chat.completions.create(...)`, with structured handling for `AuthenticationError`, `RateLimitError`, `APIConnectionError`, and `APIError`.
- `transcribe_audio(...)`: Sends base64-encoded `.wav` audio via `input_audio` in `client.chat.completions.create(...)` for Gemini, or `client.audio.transcriptions.create(model="whisper-1", ...)` for OpenAI.

### 6.4 Chat History & Transcript Export (`src/history.py`)
`ChatHistoryManager` stores each session as a JSON file (`chat_history/session_YYYYMMDD_HHMMSS.json`), extracts a short title from the first user prompt, lists recent consultations in the sidebar, supports deleting/clearing sessions, and formats downloads in `.txt`, `.md`, and `.json`.

### 6.5 User Interface (`app.py`)
The Streamlit app features:
- Sidebar controls for OpenAI API key, model selection, language selection, temperature slider, Demo Mode toggle, New/Clear Chat buttons, Download Transcript buttons, and Saved Chat History loader.
- Main chat canvas with medical disclaimer banner, clickable sample healthcare prompts, chat message history, expandable voice recorder, and chat input box.

---

## 7. Results and Screenshots

*(After running `streamlit run app.py` in VS Code, capture screenshots of the live application and insert them into the placeholders below before final PDF/Doc submission.)*

1. **Screenshot 1 — Home Screen & Medical Disclaimer:**  
   *[Insert screenshot showing the MedAssist AI interface, disclaimer banner, sidebar settings, and quick healthcare prompts]*

2. **Screenshot 2 — Healthcare Query & OpenAI Response:**  
   *[Insert screenshot showing a healthcare conversation, e.g., dehydration symptoms or blood pressure guidance]*

3. **Screenshot 3 — Multilingual & Voice Interaction:**  
   *[Insert screenshot showing a non-English response (e.g., Kannada or Hindi) and the Voice Input recorder expander]*

4. **Screenshot 4 — Emergency Red-Flag Alert & Transcript Download:**  
   *[Insert screenshot showing the urgent medical notice triggered for emergency symptoms and the TXT/MD/JSON download buttons]*

---

## 8. Short Demonstration Guide

Follow this 2-minute walkthrough during your assignment demonstration:
1. **Launch:** Run `streamlit run app.py` in VS Code terminal and show the MedAssist AI browser UI.
2. **Disclaimer & Guardrails:** Point out the medical disclaimer and click a sample healthcare prompt (e.g., *"What are common symptoms of dehydration?"*).
3. **Multilingual Switch:** Change the sidebar language to **Kannada** or **Hindi** and ask a follow-up question (e.g., *"How can I prevent it?"*) to demonstrate context retention + multilingual output.
4. **Voice Input:** Open the **Voice Input** expander, record a short spoken question, and show Whisper transcription.
5. **Emergency Safety Screening:** Type *"I am having severe chest pain"* to demonstrate the immediate emergency alert banner.
6. **History, Download & Clear:** Show the session saved in **Saved Chat History**, download the transcript as `.txt`/`.md`, and click **Clear Chat** to reset.

---

## 9. Conclusion

The **MedAssist AI** Healthcare Chatbot successfully demonstrates how OpenAI's conversational and speech-to-text models can be integrated into a reliable, domain-specific Python web application. By combining structured healthcare prompt engineering, emergency red-flag screening, voice input, multilingual support, persistent chat history, and transcript downloads, the system fulfills all core and advanced requirements of the assignment while maintaining clarity, modularity, and safety awareness.
