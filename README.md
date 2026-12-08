MedAssist AI — Healthcare Domain Chatbot (Python + OpenAI SDK / Gemini API)

An intelligent, domain-specific Healthcare AI Chatbot built with Python, Streamlit, and the OpenAI Python SDK configured for Google Gemini API (via Google's OpenAI-compatible endpoint) as well as OpenAI.

Designed for Angadi Institute of Technology and Management (AITM), Belagavi — Department of Computer Science & Engineering, Artificial Intelligence (BCS515B) Assignment 1.

Features Implemented
Healthcare Domain Specialization (src/prompts.py, src/safety.py):
Tailored clinical-awareness system prompt for symptoms awareness, preventive care, nutrition, first aid, and medical term explanations.
Persistent medical disclaimer banner and automatic Emergency Red-Flag Screening (alerts users immediately on critical symptoms like chest pain or breathing difficulty).
Gemini API Key Support via OpenAI SDK (src/chatbot.py):
Uses openai.OpenAI with Gemini's OpenAI-compatible endpoint (https://generativelanguage.googleapis.com/v1beta/openai/), supporting gemini-3.8-flash, gemini-4-hydrogen, gemini-3.5-flash-lite, and gemini-4-neon with your Gemini API key (plus a Fetch Live Models button in the sidebar).
Also supports switching to OpenAI (gpt-4o-mini, gpt-4o, gpt-3.5-turbo) in the sidebar.
Voice-Based Interaction (app.py, src/chatbot.py):
Built-in microphone recorder (st.audio_input) transcribed via Gemini multimodal audio (or OpenAI Whisper when using OpenAI).
Multilingual Support (src/prompts.py):
Switch responses across English, Hindi, Kannada, Spanish, French, German, Tamil, Telugu, and Marathi.
Persistent Chat History (src/history.py):
Conversations are saved locally in chat_history/ as JSON files and can be reloaded anytime from the sidebar.
Clear & New Conversation (app.py):
One-click New Chat and Clear Chat buttons in the sidebar.
Download Conversation (src/history.py, app.py):
Export full chat transcripts in TXT, Markdown (.md), or JSON formats.
Offline Demo Mode:
Toggleable offline preview mode to test the UI without calling any API.
VS Code Setup & Installation Commands

Open the healthcare_ai_chatbot folder in VS Code, open the integrated terminal (Ctrl + ~), and run:

1. Create and activate a virtual environment (PowerShell on Windows)
powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

(If PowerShell blocks script activation, run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once, or use Command Prompt: .venv\Scripts\activate.bat.)

2. Upgrade pip and install required libraries
powershell
python -m pip install --upgrade pip
pip install -r requirements.txt

Or install libraries directly:

powershell
pip install openai streamlit python-dotenv
3. Configure your Gemini API key

Copy .env.example to .env:

powershell
Copy-Item .env.example .env

Edit .env and paste your Gemini API key (starts with AIza...):

env
GEMINI_API_KEY=AIzaSyYourActualGeminiKeyHere

(You can also paste the Gemini API key directly into the sidebar input box when the app opens — make sure Offline Demo Mode is toggled OFF once your key is entered.)

4. Run the Healthcare Chatbot
powershell
streamlit run app.py

The browser opens automatically at http://localhost:8501.

5. Run Unit Tests
powershell
python -m unittest discover -s tests -v