# src/firstline_ai/ui/gradio_app.py
from __future__ import annotations

import re
import time
import traceback
import warnings
from typing import Any, Dict, List, Tuple
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt

from ..config import get_llm, get_llm_config
from ..graph import build_graph
from ..orchestrator import process_retail_query
from ..utils.stm import ShortTermMemory
from ..tools.stt import transcribe_file  # non-streaming only

# ----------------------- Header Branding Config ----------------------------
TITLE = "FirstLine AI – Nordstrom Customer Care Assistant"
SUBTITLE = "Empowering agents and customers with faster, smarter first-line support."
LOGO_RELATIVE_PATH = Path("assets") / "nordstrom_logo.png"
# ---------------------------------------------------------------------------

# Silence only the Chatbot 'tuples' deprecation message
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*'tuples' format for chatbot messages is deprecated.*",
)

# Initialize LLM + Graph
_llm = get_llm()
_llm_meta = get_llm_config()
_graph = build_graph(llm=_llm, llm_meta=_llm_meta)

last_query_trace = None

# -------- Helpers: specialist handoff snapshot -----------------------------
def _recent_transcript_from_stm(stm: ShortTermMemory, limit_pairs: int = 5) -> str:
    if hasattr(stm, "recent_transcript"):
        try:
            return stm.recent_transcript(limit_pairs)
        except Exception:
            pass
    try:
        turns = list(getattr(stm, "turns", []))[-(limit_pairs * 2):]
        lines = []
        for role, text in turns:
            if not text:
                continue
            prefix = "User" if role == "user" else "Agent"
            lines.append(f"{prefix}: {text}")
        return "\n".join(lines)
    except Exception:
        return ""

def _handoff_payload_from_stm(stm: ShortTermMemory) -> Dict[str, Any]:
    if not stm:
        return {"error": "STM not initialized"}
    return {
        "last_route": getattr(stm, "last_route", None),
        "summary": getattr(stm, "summary", "") or "",
        "recent_transcript": _recent_transcript_from_stm(stm, limit_pairs=6),
        "counters": {
            "user_turns": getattr(stm, "user_turns", 0),
            "agent_turns": getattr(stm, "agent_turns", 0),
            "unresolved": getattr(stm, "unresolved", getattr(stm, "unresolved_turns", 0)),
            "tool_errors": getattr(stm, "tool_errors", 0),
        },
        "escalation": {
            "count": getattr(stm, "escalations", 0),
            "last_reason": getattr(stm, "last_escalation_reason", None),
            "last_confidence": getattr(stm, "last_escalation_confidence", None),
        },
        "contact": {
            "phone": getattr(stm, "contact_phone", None),
            "email": getattr(stm, "contact_email", None),
            "preferred": getattr(stm, "contact_preference", None),
        },
    }

# --- Core callbacks --------------------------------------------------------
def respond_for_gradio(message: str, history: List[Tuple[str, str]], stm: ShortTermMemory):
    """Send a typed (or transcribed) message through the retail graph."""
    global last_query_trace
    history = history or []
    stm = stm or ShortTermMemory()
    if not message.strip():
        return "", history, stm
    try:
        updated_history, trace_data = process_retail_query(
            message, chat_history=history, graph=_graph, stm=stm
        )
        last_query_trace = trace_data
        return "", updated_history, stm
    except Exception as e:
        history.append((message, f"**[Error]** Sorry, something went wrong: {str(e)}"))
        traceback.print_exc()
        last_query_trace = None
        return "", history, stm

def transcribe_and_respond_for_gradio(audio_path, history: List[Tuple[str, str]], stm: ShortTermMemory):
    """
    Non-streaming mic: called once when recording stops.
    We use final transcription only (no partials).
    """
    history = history or []
    stm = stm or ShortTermMemory()
    final_text = ""
    try:
        final_text = transcribe_file(audio_path) or ""
    except Exception:
        final_text = ""
    if not final_text.strip():
        # nothing to send
        return "", history, stm
    # Send to chat flow
    _, updated, stm = respond_for_gradio(final_text, history, stm)
    return "", updated, stm

def clear_chat_history_for_gradio(stm: ShortTermMemory):
    global last_query_trace
    last_query_trace = None
    if stm:
        try:
            stm.reset()
        except Exception:
            pass
    return [], None, stm

def show_agent_flow_for_gradio():
    global last_query_trace
    if last_query_trace:
        try:
            from ..viz import visualize_agent_flow
            return visualize_agent_flow(last_query_trace)
        except ImportError:
            fig, ax = plt.subplots(figsize=(6, 2))
            ax.text(0.5, 0.5, "Visualization not implemented yet", ha="center", va="center")
            ax.axis("off")
            return fig
    else:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(
            0.5, 0.5,
            "No agent flow available.\nAsk a question first, then click 'Show/Refresh Agent Flow'.",
            ha='center', va='center', fontsize=9
        )
        ax.axis('off')
        return fig

def test_llm_connection_for_gradio():
    try:
        resp = _llm.invoke("Hello, test.")
        if resp and hasattr(resp, "content"):
            return f"✅ LLM connection OK. Response length: {len(resp.content)}"
        return "⚠️ LLM connection OK, but empty response."
    except Exception as e:
        return f"❌ LLM connection FAILED: {str(e)}"

def show_handoff_for_gradio(stm: ShortTermMemory):
    try:
        return _handoff_payload_from_stm(stm)
    except Exception as e:
        return {"error": f"Failed to build handoff payload: {e}"}

# --- UI --------------------------------------------------------------------
def app():
    css = """
    footer { visibility: hidden; }

    /* --- Mic label --- */
    .mic-label { font-weight: 600; font-size: 14px; margin: 8px 0 4px; display:flex; align-items:center; gap:6px;}
    .mic-label svg { width:16px; height:16px; }

    /* --- Header layout --- */
    .app-header {
        display: flex; align-items: center; gap: 14px;
        padding: 8px 4px 2px 4px; margin-bottom: 2px;
    }
    .app-header__logo {
        display:flex; align-items:center; justify-content:center;
        width: 56px; height: 56px; border-radius: 12px; overflow: hidden;
        background: transparent;
    }
    .app-header__logo img {
        max-height: 56px; max-width: 56px; object-fit: contain;
    }
    .app-header__text { line-height: 1.2; }
    .app-title {
        font-size: 24px; font-weight: 800;
        letter-spacing: 0.2px;
    }
    .app-subtitle {
        font-size: 14px; color: #555; margin-top: 2px;
    }

    /* Responsive tweak: stack on narrow widths */
    @media (max-width: 640px) {
        .app-header { flex-direction: column; align-items: flex-start; }
        .app-header__logo { width: 48px; height: 48px; }
        .app-title { font-size: 20px; }
        .app-subtitle { font-size: 13px; }
    }
    """
    with gr.Blocks(theme=gr.themes.Soft(), css=css) as demo:
        # --- Build 'file=' URL for the logo (Gradio will serve it) ---
        # 1) Resolve relative to this file's directory
        candidate = (Path(__file__).parent / LOGO_RELATIVE_PATH).resolve()
        # 2) If not found, also try CWD (e.g., when launching from repo root)
        if not candidate.exists():
            alt = (Path.cwd() / LOGO_RELATIVE_PATH).resolve()
            candidate = alt if alt.exists() else None

        # if candidate and candidate.exists():
        #     logo_html = f'<div class="app-header__logo"><img src="file={candidate}" alt="Logo"/></div>'
        # else:
        #     logo_html = ""  # No logo if file not found; header still renders cleanly
        
        logo_html = ""  # No logo if file not found; header still renders cleanly

        header_html = f"""
        <div class="app-header">
            {logo_html}
            <div class="app-header__text">
                <div class="app-title">{TITLE}</div>
                <div class="app-subtitle">{SUBTITLE}</div>
            </div>
        </div>
        """
        gr.HTML(header_html)

        # LLM provider line remains as-is for diagnostics
        gr.Markdown(
            f"**LLM Provider:** {_llm_meta['provider'].upper()} — {_llm_meta['model']} "
            f"(T={_llm_meta['temperature']})"
        )

        stm_state = gr.State(ShortTermMemory())

        with gr.Row():
            with gr.Column(scale=2):
                chatbot_display = gr.Chatbot(
                    value=[], elem_id="chatbot", height=500, label="Conversation",
                    type="tuples"  # keep your existing tuple history format
                )

                message_input = gr.Textbox(
                    placeholder="Type or use the mic… e.g., 'Track ORD1234', 'Return policy for handbags?'",
                    show_label=False, lines=3
                )
                with gr.Row():
                    submit_button = gr.Button("💬 Send", variant="primary", scale=3)
                    clear_button = gr.Button("🗑️ Clear", scale=1)

            with gr.Column(scale=1):
                gr.Markdown("**Agent Flow - System Diagnostics - Specialist Handoff**")
                with gr.Accordion("🕵️ Agent Flow (Last Query)", open=False):
                    show_flow_button = gr.Button("📊 Show/Refresh Agent Flow")
                    agent_flow_plot = gr.Plot(show_label=False)

                with gr.Accordion("⚙️ System Diagnostics", open=False):
                    test_llm_button = gr.Button("📡 Test LLM Connection")
                    llm_status_output = gr.Textbox(
                        label="LLM Status",
                        interactive=False,
                        value="Click 'Test LLM' to check."
                    )

                with gr.Accordion("🤝 Specialist Handoff", open=False):
                    show_handoff_button = gr.Button("📨 Show/Refresh Handoff Info")
                    handoff_json = gr.JSON(label="Handoff payload for human review", value={})

                # 🎙️ Single non-streaming mic
                with gr.Accordion("🎙️ Speak", open=False):
                    gr.HTML("""
                    <div class="mic-label">
                      <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                        <path d="M12 14a3 3 0 0 0 3-3V6a3 3 0 1 0-6 0v5a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 14 0h-2zM11 19.93V22h2v-2.07a8.001 8.001 0 0 0 6.938-6.938L18 13a6 6 0 0 1-12 0l-1.938-.008A8.001 8.001 0 0 0 11 19.93z"/>
                      </svg>
                      Hands-free (manual): Click Record, talk, then Stop
                    </div>
                    """)
                    voice_input = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        label=None,
                        interactive=True,
                        streaming=False,  # one final transcript per utterance
                    )

        # --- Example buttons (stable across older Gradio) -------------------
        example_texts = [
            "Show me cozy boots under 300$",
            "Mens sneakers under $200",
            "What's the status of order ORD6002?",
            "When will my order ORD6005 be delivered?",
            "What's your return policy for handbags?",
        ]
        gr.Markdown("### ✨ Example Queries")
        with gr.Row():
            ex_buttons = []
            for txt in example_texts:
                ex_buttons.append(gr.Button(txt, variant="secondary", scale=1))
        for btn, txt in zip(ex_buttons, example_texts):
            btn.click(lambda t=txt: t, inputs=None, outputs=message_input, queue=False, show_progress=False, api_name=False)

        # --- Text send (button + Enter)
        submit_button.click(
            respond_for_gradio,
            [message_input, chatbot_display, stm_state],
            [message_input, chatbot_display, stm_state],
            queue=False, show_progress=False, api_name=False
        )
        message_input.submit(
            respond_for_gradio,
            [message_input, chatbot_display, stm_state],
            [message_input, chatbot_display, stm_state],
            queue=False, show_progress=False, api_name=False
        )

        # --- Voice: finalize on change (non-streaming)
        voice_input.change(
            transcribe_and_respond_for_gradio,
            [voice_input, chatbot_display, stm_state],
            [message_input, chatbot_display, stm_state],
            queue=False, show_progress=False, api_name=False
        )

        # --- Clear / diagnostics
        clear_button.click(
            clear_chat_history_for_gradio,
            [stm_state],
            [chatbot_display, agent_flow_plot, stm_state],
            queue=False, show_progress=False, api_name=False
        )
        show_flow_button.click(show_agent_flow_for_gradio, [], agent_flow_plot, queue=False, show_progress=False, api_name=False)
        test_llm_button.click(test_llm_connection_for_gradio, [], llm_status_output, queue=False, show_progress=False, api_name=False)
        show_handoff_button.click(show_handoff_for_gradio, [stm_state], [handoff_json], queue=False, show_progress=False, api_name=False)

    return demo

if __name__ == "__main__":
    app().launch(share=False, debug=True)
