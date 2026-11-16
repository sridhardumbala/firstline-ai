# src/firstline_ai/tools/azure_vectorstore.py
from __future__ import annotations
import os
import json
import time
from typing import Any, Dict, List, Optional
import requests

from firstline_ai.utils.debug import debug_print

# Normalized return:
# {"ok": bool, "answer": str, "citations": [..], "raw": dict|None, "error": str|None}

# --------------------------------------------------------------------------------------
# Env expected (AI Studio):
#   AZURE_OPENAI_ENDPOINT=https://aistudioinstance.openai.azure.com
#   AZURE_OPENAI_API_KEY=***
#   AZURE_OPENAI_API_VERSION=2025-04-01-preview
#   AZURE_OPENAI_DEPLOYMENT=gpt-4o-latest          # model id used for Assistants
#   AZURE_OPENAI_VECTOR_STORE_ID=vs_...
#   (OPTIONAL) AZURE_ASSISTANT_ID=asst_xxx         # reuse an existing assistant; else we'll create one
# --------------------------------------------------------------------------------------

# ======= Env helpers =======================================================

def _env(name: str, required: bool = False, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(name, default)
    if required and not v:
        raise RuntimeError(f"Missing env: {name}")
    return v

def _endpoint() -> str:
    return _env("AZURE_OPENAI_ENDPOINT", required=True).rstrip("/")

def _api_version() -> str:
    return _env("AZURE_OPENAI_API_VERSION", default="2025-04-01-preview")

def _deployment() -> str:
    return _env("AZURE_OPENAI_DEPLOYMENT", required=True)

def _headers() -> Dict[str, str]:
    key = _env("AZURE_OPENAI_API_KEY", required=True)
    return {"api-key": key, "Content-Type": "application/json", "Accept": "application/json"}

# ======= Parsing helpers (Assistants shapes only) ==========================

def _extract_output_text_from_messages(resp_json: Dict[str, Any]) -> str:
    """
    Pull assistant text from Assistants `messages.list` response.
    """
    try:
        data = resp_json.get("data", [])
        for msg in data or []:
            if msg.get("role") != "assistant":
                continue
            parts: List[str] = []
            for blk in msg.get("content", []) or []:
                ttype = blk.get("type")
                if ttype == "text":
                    txt = blk.get("text")
                    if isinstance(txt, dict):  # some shapes are {"value": "..."}
                        txt = txt.get("value")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
            if parts:
                return "\n".join(parts).strip()
    except Exception:
        pass
    return ""

def _extract_file_search_annotations(resp_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract citations from assistant message annotations (file_search).
    """
    anns: List[Dict[str, Any]] = []
    try:
        data = resp_json.get("data", [])
        for msg in data or []:
            if msg.get("role") != "assistant":
                continue
            for blk in msg.get("content", []) or []:
                for ann in blk.get("annotations", []) or []:
                    if isinstance(ann, dict) and ann.get("type") in ("file_citation", "file_path"):
                        anns.append({
                            "type": ann.get("type"),
                            "file_id": ann.get("file_id") or ann.get("id"),
                            "vector_store_id": ann.get("vector_store_id"),
                            "quote": ann.get("quote") or ann.get("text"),
                        })
    except Exception:
        pass
    return anns

# ======= Assistants + file_search ==========================================

def _assistants_create_if_needed(vector_store_id: str, instructions: Optional[str]) -> str:
    """
    Reuse AZURE_ASSISTANT_ID if provided; else create a minimal assistant bound to VS id.
    """
    ep, api, model = _endpoint(), _api_version(), _deployment()
    existing = os.getenv("AZURE_ASSISTANT_ID")
    if existing:
        debug_print(f"[VectorStore] Using existing assistant: {existing}", level="INFO")
        return existing

    url = f"{ep}/openai/assistants?api-version={api}"
    body = {
        "model": model,
        "tools": [{"type": "file_search"}],
        "tool_resources": {"file_search": {"vector_store_ids": [vector_store_id]}},
    }
    if instructions:
        body["instructions"] = instructions

    debug_print(f"[VectorStore] Creating assistant model={model} vs={vector_store_id}", level="INFO")
    r = requests.post(url, headers=_headers(), data=json.dumps(body), timeout=60)
    r.raise_for_status()
    data = r.json()
    asst_id = data.get("id")
    debug_print(f"[VectorStore] Assistant created: {asst_id}", level="INFO")
    if not asst_id:
        raise RuntimeError("Assistant creation returned no id")
    return asst_id

def _assistants_thread_create(messages: List[Dict[str, str]]) -> str:
    ep, api = _endpoint(), _api_version()
    url = f"{ep}/openai/threads?api-version={api}"

    # AI Studio Assistants expects 'text' blocks
    msg_blocks: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        text = (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not text:
            continue
        msg_blocks.append({"role": role, "content": [{"type": "text", "text": text}]})

    debug_print(f"[VectorStore] Creating thread with {len(msg_blocks)} message(s)", level="INFO")
    r = requests.post(url, headers=_headers(), data=json.dumps({"messages": msg_blocks}), timeout=60)
    r.raise_for_status()
    data = r.json()
    tid = data.get("id")
    debug_print(f"[VectorStore] Thread created: {tid}", level="INFO")
    if not tid:
        raise RuntimeError("Thread creation returned no id")
    return tid

def _assistants_run(thread_id: str, assistant_id: str) -> str:
    ep, api = _endpoint(), _api_version()
    url = f"{ep}/openai/threads/{thread_id}/runs?api-version={api}"
    debug_print(f"[VectorStore] Starting run: thread={thread_id} assistant={assistant_id}", level="INFO")
    r = requests.post(url, headers=_headers(), data=json.dumps({"assistant_id": assistant_id}), timeout=60)
    r.raise_for_status()
    rid = r.json().get("id")
    debug_print(f"[VectorStore] Run started: {rid}", level="INFO")
    if not rid:
        raise RuntimeError("Run creation returned no id")
    return rid

def _assistants_poll(thread_id: str, run_id: str, timeout_s: float = 25.0, interval_s: float = 0.5) -> Dict[str, Any]:
    ep, api = _endpoint(), _api_version()
    url = f"{ep}/openai/threads/{thread_id}/runs/{run_id}?api-version={api}"
    start = time.time()
    debug_print(f"[VectorStore] Polling run status: run={run_id}", level="INFO")
    deadline = start + timeout_s
    last_status = None
    while time.time() < deadline:
        r = requests.get(url, headers=_headers(), timeout=60)
        r.raise_for_status()
        data = r.json()
        st = data.get("status")
        if st != last_status:
            debug_print(f"[VectorStore] Run status: {st}", level="INFO")
            last_status = st
        if st in ("completed", "failed", "cancelled", "expired"):
            elapsed = time.time() - start
            debug_print(f"[VectorStore] Run finished: status={st} elapsed={elapsed:.2f}s", level="INFO")
            return data
        time.sleep(interval_s)
    debug_print(f"[VectorStore] Run poll timeout after {timeout_s:.1f}s", level="WARN")
    return {"status": "timeout"}

def _assistants_messages(thread_id: str, limit: int = 8) -> Dict[str, Any]:
    ep, api = _endpoint(), _api_version()
    url = f"{ep}/openai/threads/{thread_id}/messages?api-version={api}&limit={limit}&order=desc"
    r = requests.get(url, headers=_headers(), timeout=60)
    r.raise_for_status()
    data = r.json()
    total = len(data.get("data", []) or [])
    debug_print(f"[VectorStore] Retrieved {total} message(s) from thread={thread_id}", level="INFO")
    return data

def _assistants_file_search(
    query: str,
    vector_store_id: str,
    *,
    instructions: Optional[str],
    extra_messages: Optional[List[Dict[str, str]]],
) -> Dict[str, Any]:
    """
    Create (or reuse) an Assistant bound to VS id; run on a fresh thread; fetch latest assistant message.
    """
    debug_print(f"[VectorStore] Assistants+file_search vs={vector_store_id}", level="INFO")
    # Build minimal message history (prior crumbs + current user query)
    msgs: List[Dict[str, str]] = []
    for m in (extra_messages or []):
        role = m.get("role")
        text = (m.get("content") or "").strip()
        if role in ("user", "assistant") and text:
            msgs.append({"role": role, "content": text})
    msgs.append({"role": "user", "content": query})

    try:
        asst_id = _assistants_create_if_needed(vector_store_id, instructions)
        thread_id = _assistants_thread_create(msgs)
        run_id = _assistants_run(thread_id, asst_id)
        run = _assistants_poll(thread_id, run_id)
        if run.get("status") != "completed":
            debug_print(f"[VectorStore] Run not completed (status={run.get('status')})", level="WARN")
            return {"ok": False, "answer": "", "citations": [], "raw": run, "error": f"run_{run.get('status')}"}
        # Fetch messages
        mjson = _assistants_messages(thread_id, limit=10)
        answer = _extract_output_text_from_messages(mjson) or ""
        cits = _extract_file_search_annotations(mjson)
        debug_print(
            f"[VectorStore] Assistants result ok={bool(answer)} ans_len={len(answer)} citations={len(cits)}",
            level="INFO",
        )
        debug_print(f"[VectorStore] Answer:\n{answer}", level="INFO")
        if not answer:
            return {"ok": False, "answer": "", "citations": cits, "raw": mjson, "error": "empty_answer"}
        return {"ok": True, "answer": answer, "citations": cits, "raw": mjson, "error": None}

    except requests.HTTPError as e:
        try:
            debug_print(f"[VectorStore] Assistants HTTP {e.response.status_code}: {e.response.text[:600]}", level="WARN")
        except Exception:
            debug_print(f"[VectorStore] Assistants HTTP error: {e}", level="WARN")
        return {"ok": False, "answer": "", "citations": [], "raw": None, "error": str(e)}
    except Exception as e:
        debug_print(f"[VectorStore] Assistants error: {e}", level="WARN")
        return {"ok": False, "answer": "", "citations": [], "raw": None, "error": str(e)}

# ======= Public entrypoint (keeps existing signature) ======================

def search_with_responses_file_search(
    query: str,
    vector_store_id: str,
    *,
    max_output_tokens: int = 500,          # kept for API-compat; unused by Assistants
    temperature: float = 0.0,              # kept for API-compat; unused by Assistants
    system_instruction: Optional[str] = None,
    extra_messages: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Assistants-only implementation (cleaned).
    Kept the old name so callers don't change. Ignores responses/attachments.
    """
    return _assistants_file_search(
        query=query,
        vector_store_id=vector_store_id,
        instructions=system_instruction,
        extra_messages=extra_messages,
    )
