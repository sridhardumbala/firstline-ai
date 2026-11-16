# src/firstline_ai/utils/audio.py
import shutil, subprocess, tempfile
from pathlib import Path

class FFmpegNotFound(RuntimeError): pass

def _which_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegNotFound(
            "ffmpeg not found on PATH. Install it (brew install ffmpeg / sudo apt install ffmpeg / choco install ffmpeg)."
        )
    return path

def to_wav_mono_16k(in_path: str, *, trim_silence: bool = True) -> str:
    """
    Convert any input (webm/opus, m4a, wav, etc.) to a Whisper-friendly
    WAV, mono, 16kHz, PCM16. Returns a temp output path.
    """
    ffmpeg = _which_ffmpeg()
    tmpdir = tempfile.mkdtemp(prefix="firstlineai_audio_")
    out_wav = str(Path(tmpdir) / "audio_norm.wav")

    # Convert codec/channels/rate
    cmd = [ffmpeg, "-y", "-i", in_path, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_wav]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if not trim_silence:
        return out_wav

    # Optional: trim start/end silence for snappier STT
    trimmed_wav = str(Path(tmpdir) / "audio_trimmed.wav")
    cmd = [
        ffmpeg, "-y", "-i", out_wav,
        "-af", "silenceremove=start_periods=1:start_silence=0.2:start_threshold=-40dB:"
               "stop_periods=1:stop_silence=0.3:stop_threshold=-40dB",
        trimmed_wav
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return trimmed_wav
