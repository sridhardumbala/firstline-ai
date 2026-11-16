# src/firstline_ai/tools/stt.py
from __future__ import annotations

import os
import uuid
import tempfile
import subprocess
import mimetypes
from typing import Optional, TYPE_CHECKING, Any, Tuple

if TYPE_CHECKING:
    from groq import Groq as GroqClient
else:
    GroqClient = Any

try:
    from groq import Groq
except Exception:
    Groq = None  # type: ignore[assignment]

_DEFAULT_LANGUAGE = (os.getenv("STT_LANGUAGE") or "en").strip()
_GROQ_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")
_GROQ_KEY = os.getenv("GROQ_API_KEY")

_groq_client: Optional[GroqClient] = None

# conservative fillers we don't want to post
_FILLER_TOKENS = {"ok", "okay", "thanks", "thank you", "hmm", "uh", "um", "alright", "yeah", "yep"}

def _looks_like_filler(s: str) -> bool:
    t = (s or "").strip().lower()
    if not t:
        return True
    if t in _FILLER_TOKENS:
        return True
    if len(t) < 5 or len(t.split()) < 2:
        return True
    return False

def _get_groq() -> Optional[GroqClient]:
    global _groq_client
    if _groq_client is not None:
        return _groq_client
    if Groq is None or not _GROQ_KEY:
        return None
    _groq_client = Groq(api_key=_GROQ_KEY)  # type: ignore[call-arg]
    return _groq_client

def _ensure_wav_16k(src_path: str) -> Tuple[str, str]:
    """
    Try to normalize to mono 16k WAV. If ffmpeg fails/missing, return original
    path with a best-effort MIME guess so Groq gets the correct content-type.
    Returns: (path, mime)
    """
    out_path = os.path.join(tempfile.gettempdir(), f"stt_{uuid.uuid4().hex}.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", src_path, "-ac", "1", "-ar", "16000", out_path],
            check=True,
        )
        return out_path, "audio/wav"
    except Exception:
        # fall back to original and detect via extension
        mime, _ = mimetypes.guess_type(src_path)
        # sensible defaults for browser recordings
        if not mime:
            # try to sniff common containers
            if src_path.lower().endswith(".webm"):
                mime = "audio/webm"
            elif src_path.lower().endswith(".ogg") or src_path.lower().endswith(".oga"):
                mime = "audio/ogg"
            elif src_path.lower().endswith(".mp3"):
                mime = "audio/mpeg"
            elif src_path.lower().endswith(".m4a") or src_path.lower().endswith(".mp4"):
                mime = "audio/mp4"
            else:
                mime = "application/octet-stream"
        return src_path, mime

def _filename_for_mime(mime: str) -> str:
    # give Groq a consistent name matching the mime
    if mime == "audio/wav":
        return "audio.wav"
    if mime == "audio/webm":
        return "audio.webm"
    if mime == "audio/ogg":
        return "audio.ogg"
    if mime == "audio/mpeg":
        return "audio.mp3"
    if mime == "audio/mp4":
        return "audio.m4a"
    return "audio.bin"

def _groq_transcribe_file(path: str, language: str) -> str:
    client = _get_groq()
    if client is None:
        raise RuntimeError("Groq client not initialized. Set GROQ_API_KEY and install `groq`.")
    norm_path, mime = _ensure_wav_16k(path)
    filename = _filename_for_mime(mime)
    with open(norm_path, "rb") as f:
        resp = client.audio.transcriptions.create(  # type: ignore[attr-defined]
            file=(filename, f, mime),
            model=_GROQ_MODEL,
            language=language or _DEFAULT_LANGUAGE,
            temperature=0.0,
            prompt=(
                "English retail customer-care conversation. Keywords: Nordstrom, order, ORD numbers, track, status, return, size, color."
            ),
            response_format="json",
            # task="transcribe",  # include if your SDK supports it
        )
    text = getattr(resp, "text", "") or ""
    return text.strip()

def transcribe_file(audio_path: str, language: str = _DEFAULT_LANGUAGE) -> str:
    try:
        text = _groq_transcribe_file(audio_path, language=language)
        if _looks_like_filler(text):
            return ""
        return text
    except Exception:
        return ""

def transcribe_chunk(
    audio_path: str,
    previous_text: str = "",
    language: str = _DEFAULT_LANGUAGE,
) -> str:
    try:
        chunk_txt = _groq_transcribe_file(audio_path, language=language)
    except Exception:
        chunk_txt = ""

    if not chunk_txt or _looks_like_filler(chunk_txt):
        return previous_text or ""

    # monotonic growth
    if previous_text and chunk_txt.startswith(previous_text):
        return chunk_txt
    if previous_text and (chunk_txt in previous_text):
        return previous_text
    if len(chunk_txt) > len(previous_text):
        return chunk_txt
    return previous_text
