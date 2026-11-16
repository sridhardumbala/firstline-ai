# FirstLine AI — Customer Care Assistant 
> Empowering agents and customers with faster, smarter first-line support.


An **agentic AI** demo for Nordstrom customer care assistant built with **LangGraph + LangChain**, a lightweight **Router → Specialists** pattern, and a **Gradio** UI with optional voice input. 

 Core flow: `Router` classifies each user message → hands off to `PRODUCT`, `ORDER`, `RETURNS`, or `ESCALATE` agents. A tiny **Short‑Term Memory (STM)** tracks turns/summary/counters so the router can make safer choices over time.

---

## Features

- **Agentic routing** with LangGraph:
  - Nodes: `Router`, `PRODUCT`, `ORDER`, `RETURNS`, `ESCALATE`
  - Deterministic pre‑checks + optional LLM router (ASK/clarify support)
  - First‑turn safety (don’t escalate unless explicitly requested)
- **Short‑Term Memory (STM)**: rolling turns, route recall, unresolved/tool‑error counters, escalation markers, and an LLM‑updated summary
- **Retail tools (stubs you can swap for real backends):**
  - `search_products` – keyword + price parsing / category filters
  - `track_orders` – accepts order ids like `ORD6004`
  - `get_return_policy` – category/brand/product policy fetch
  - `azure_vectorstore` – Azure AI Studio vector store integration for RAG on returns knowledge source
- **Gradio UI**:
  - Clean chat, “Agent Flow” visualization hook, **Specialist Handoff** payload panel
  - **Hands‑free (manual) mic** → record, speak, stop → single transcript to chat
- **Voice (optional)**: Groq Whisper (`whisper-large-v3`) with smart MIME handling (works even without ffmpeg by sending `audio/webm` etc.)
- **Observability**: `RouterTrace` / `RouterDecision` logs show which rule fired and why.

---

## Architecture

### ASCII Architecture Diagram
```text
+-------------------------------------------------------------+
|                         Gradio UI                           |
|   - Chatbot, examples, Specialist Handoff panel             |
|   - Mic (non-streaming): Record → Speak → Stop              |
+-----------------------------+-------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|                       Orchestrator                          |
|  (builds inputs, calls LangGraph, updates STM)              |
+-----------------------------+-------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|                         LangGraph                           |
|                                                             |
|  [Router] --prechecks--> PRODUCT / ORDER / RETURNS          |
|     |  \__ ASK clarify                                      |
|     |                                                       |
|     +--(ESCALATE)--> Specialist Handoff payload             |
|                                                             |
|  Nodes:                                                     |
|    - PRODUCT  : search_products                             |
|    - ORDER    : track_orders / ETA summary                  |
|    - RETURNS  : get_return_policy / RAG                     |
|    - ESCALATE : compile STM snapshot for human              |
+-----------------------------+-------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|                   Short-Term Memory (STM)                   |
|  - turns (user/agent), last_route                           |
|  - summary (LLM-updated)                                    |
|  - counters: unresolved/tool_errors                         |
|  - escalation reason + confidence                           |
|  - contact hints (phone/email/preference)                   |
+-------------------------------------------------------------+

External tools/APIs:
  • Groq Whisper STT  • Azure AI Vector Store • OMS / Catalog stubs
```

```
User ──▶ Gradio UI
          │
          ▼
      Orchestrator ──▶ LangGraph
                        │
                        ├── Router ── prechecks (greetings/affirm/low-info/action/escalate)
                        │         └─ optional LLM (ASK/clarify)
                        │
                        ├── PRODUCT   (search_products → render list)
                        ├── ORDER     (track_orders → status summary)
                        ├── RETURNS   (get_return_policy / access returns knowledge source → actionable text)
                        └── ESCALATE  (handoff payload for human)
                       
            ▲
            │
       Short‑Term Memory (turns, summary, counters, last_route, escalation history)
```

Key files:
- `src/firstline_ai/graph.py` — defines the LangGraph and edges
- `src/firstline_ai/agents/router.py` — routing logic + traces, safety
- `src/firstline_ai/agents/{product,order,returns,escalation}_agent.py` — specialists
- `src/firstline_ai/tools/` — product search, orders, policies, Azure vector store, STT
- `src/firstline_ai/ui/gradio_app.py` — no‑frills UI (chat, handoff, mic)
- `src/firstline_ai/utils/stm.py` — Short‑Term Memory
- `tests/test_smoke.py` — import smoke test

---

## Quickstart

### 1) Requirements
- Python **3.11 – 3.13**
- Recommended: **Poetry** for deps (`pipx install poetry`) or use `pip`

### 2) Install
```bash
# from repo root
poetry install
# or
pip install -e .
```

### 3) Configure environment
Create a `.env` in repo root (or set these in your shell). Minimal examples:

```dotenv
# --- LLM provider ---
LLM_PROVIDER=azure
LLM_MODEL=gpt-4o-latest # For Azure: this should be the DEPLOYMENT NAME
LLM_TEMPERATURE=0.0
LLM_TIMEOUT=30    

# Azure OpenAI 
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<your>.openai.azure.com
AZURE_OPENAI_API_VERSION=2024-XX-XX
AZURE_OPENAI_DEPLOYMENT=gpt-4o-latest   # chat deployment name

# --- Speech-to-Text (Groq Whisper, optional but recommended) ---
GROQ_API_KEY=...
GROQ_WHISPER_MODEL=whisper-large-v3

# --- Optional Azure AI Studio Vector Store (used by tools/azure_vectorstore.py) ---
AZURE_OPENAI_VECTOR_STORE_ID=vs_...
AZURE_ASSISTANT_ID=asst_...               # optional reuse
```

> The project auto‑loads `.env` via `dotenv` in `config.py` and `orchestrator.py`.

### 4) Run the UI
```bash
poetry run python -m firstline_ai.ui.gradio_app
# then open the local link printed in your console
```

### 5) Try it
Type or speak any of:
- “Show me Nike sneakers under $150”
- “Track ORD6004”
- “When will my order ORD6005 be delivered?”
- “Return policy for handbags?”

You can also click the example buttons under **✨ Example Queries** to autofill the textbox.

---

## Dev Workflow

- **Tests**
  ```bash
  pytest -q
  ```
- **Code style**
  ```bash
  ruff check .
  black .
  mypy src
  ```
- **Entrypoint**
  - CLI: `poetry run firstline-ai` (see `tool.poetry.scripts`)
  - UI: `python -m firstline_ai.ui.gradio_app`


## Specialist Handoff (Human Escalation)

The **Specialist Handoff** accordion shows a JSON payload composed from STM:
- `last_route`, `summary`, `recent_transcript`
- counters (`user_turns`, `agent_turns`, `unresolved`, `tool_errors`)
- `escalation` details and `contact` hints

This is intended for easy summary to human agent (or can be passed into systems like Gladly via API integration)

---
## 📑 Demo Presentation
You can view hackathon OnePager pitch here:  
[**FirstLineAI_OnePager_Pitch.pdf**](presentation/FirstLineAI_OnePager_Pitch.pdf)

You can view the full hackathon demo powerpoint slides here:  
[**FirstLineAI_Demo_Presentation.pptx**](presentation/FirstlineAI_Demo_Presentation.pptx)

You can view the full hackathon demo pdf slides here:  
[**FirstLineAI_Demo_Presentation.pdf**](presentation/FirstlineAI_Demo_Presentation.pdf)

---

## 🙏 Credits
Built by the **FirstLineAI Hackathon Team**. Uses:
- **Python** The programming language used for development
- **LangChain** A framework for developing applications powered by Large Language Models (LLMs). It provides tools for prompt management, LLM interaction, and component chaining
- **LangGraph** Built on LangChain, it allows defining agent interactions as a graph, managing state, and creating complex, cyclical, and conditional workflows.
- **Gradio** A Python library to quickly create simple and interactive web UIs for machine learning models and AI applications.
- **AzureOpenAI** Used to access LLMs for natural language understanding and generation by the agents.
- **Groq Whisper** for STT
