# ResearchAI

ResearchAI is a web research chatbot built on the existing Gemini and LangGraph research code. It searches for current sources, answers in a conversational style, links source cards, and saves conversation history in SQLite.

## Features

- Responsive chat interface with light and dark themes.
- Gemini answers grounded in retrieved web results, with numbered citations and clickable source cards.
- Tavily search first, followed by Bing, DuckDuckGo, and Brave through `ddgs` when needed.
- Persistent conversations, follow-up context, search, load, and delete controls.
- Copy and regenerate assistant answers; stop an in-flight request.
- Markdown rendering for headings, lists, tables, links, and code blocks.
- Existing command-line research report workflow remains available.

## Requirements

- Python 3.10 or newer.
- A Gemini API key. A Tavily API key enables the first-choice search provider; DDGS backends are used as fallbacks.

## Setup (PowerShell)

```powershell
cd C:\path\to\web-research-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your credentials to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
TAVILY_API_KEY=your_tavily_api_key
```

The API keys stay on the Python server and are never sent to the browser. `.env` is excluded by `.gitignore`.

## Run the chatbot

```powershell
python -m uvicorn webapp:app --reload
```

Open <http://127.0.0.1:8000>. The API health check is at <http://127.0.0.1:8000/api/health>.

Conversations are stored in `researchai.sqlite3` beside the app. Delete that file while the server is stopped if you want to reset local chat history.

## API

- `GET /api/health` — service status.
- `POST /api/conversations` — create an empty conversation.
- `GET /api/conversations` — list conversations.
- `GET /api/conversations/{id}` — load a conversation and its messages.
- `DELETE /api/conversations/{id}` — delete a conversation.
- `POST /api/chat` — send a message or regenerate the last answer.
- `POST /api/chat/{request_id}/cancel` — request cancellation of an in-flight turn.

## Command-line report mode

The original CLI remains available and writes Markdown and plain text reports:

```powershell
python agent.py --query "Future of cloud computing in 2027"
```

## Project files

- `agent.py` — LangGraph search, Gemini synthesis, and reusable chat answering.
- `webapp.py` — FastAPI routes and SQLite conversation persistence.
- `static/` — ResearchAI browser interface.
- `researchai.sqlite3` — created automatically on first app startup.
