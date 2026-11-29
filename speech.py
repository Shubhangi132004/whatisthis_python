"""Turns a word into spoken audio so users can hear how to say it."""
import io

from gtts import gTTS


def speak(text: str, lang: str = "en"):
    """Return MP3 bytes for the given text, or None if audio is not available."""
    if not text or not text.strip():
        return None
    try:
        buffer = io.BytesIO()
        gTTS(text=text, lang=lang, timeout=10).write_to_fp(buffer)
        return buffer.getvalue()
    except Exception:
        return None  # audio is a bonus; the app still works without it
