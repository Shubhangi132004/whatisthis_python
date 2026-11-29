"""What's This Called? - pure Python version (Streamlit).

Run locally:   streamlit run app.py
"""
import html
import os
from pathlib import Path

import streamlit as st

from ai_client import DEFAULT_MODEL, LANGUAGES, AIError, identify_image
from speech import speak

st.set_page_config(page_title="What's This Called?", page_icon="📷", layout="centered")

esc = html.escape  # the AI's text is escaped before it goes into HTML


def load_css() -> None:
    css = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def get_setting(name: str, default: str = "") -> str:
    """Read a secret from Streamlit secrets, or from an environment variable."""
    try:
        return str(st.secrets[name])
    except Exception:
        return os.environ.get(name, default)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_identify(image_bytes: bytes, language: str) -> dict:
    """Same photo + same language = reuse the answer (saves free quota)."""
    return identify_image(
        image_bytes,
        api_key=get_setting("GEMINI_API_KEY"),
        language=language,
        model=get_setting("GEMINI_MODEL", DEFAULT_MODEL),
    )


@st.cache_data(show_spinner=False)
def cached_speak(text: str):
    return speak(text)


def chips(items, subtle: bool = False) -> str:
    css_class = "chip subtle" if subtle else "chip"
    return "".join(f'<span class="{css_class}">{esc(str(i))}</span>' for i in items if i)


def show_result(d: dict) -> None:
    name = d.get("name", "")
    native = d.get("nameInChosenLanguage", "")
    confidence = f'{d.get("confidence", "")} confidence'

    with st.container(border=True):
        top = [
            f'<div class="tagline">{chips([d.get("category", "").title()])}{chips([confidence], subtle=True)}</div>',
            f'<h2 class="name">{esc(name.title())}</h2>',
        ]
        if native and native.lower() != name.lower():
            top.append(f'<p class="native">{esc(native)}</p>')
        if d.get("pronunciation"):
            top.append(f'<p class="pron">Say it: {esc(d["pronunciation"])}</p>')
        st.markdown("".join(top), unsafe_allow_html=True)

        audio = cached_speak(name)
        if audio:
            st.audio(audio, format="audio/mp3")

        body = ['<div class="label">What is it?</div>', f'<p>{esc(d.get("explanation", ""))}</p>']
        if d.get("whereYouSeeIt"):
            body.append(f'<p class="muted">{esc(d["whereYouSeeIt"])}</p>')
        if d.get("alsoCalled"):
            body.append('<div class="label">Also called</div>' + chips(d["alsoCalled"]))
        body.append('<div class="label">Use it in a sentence</div>')
        st.markdown("".join(body), unsafe_allow_html=True)

        translations = d.get("exampleTranslations", [])
        for i, sentence in enumerate(d.get("exampleSentences", [])):
            st.code(sentence, language=None, wrap_lines=True)  # has a built-in copy button
            if i < len(translations) and translations[i]:
                st.caption(translations[i])

        bottom = []
        if d.get("relatedWords"):
            bottom.append('<div class="label">Related words to learn</div>' + chips(d["relatedWords"]))
        if d.get("note"):
            bottom.append(f'<div class="note">{esc(d["note"])}</div>')
        if bottom:
            st.markdown("".join(bottom), unsafe_allow_html=True)


load_css()
st.markdown(
    '<div class="hero"><h1>What\'s this called?</h1>'
    "<p>Snap or upload a photo. Learn the name, the meaning, and how to say it in a sentence.</p></div>",
    unsafe_allow_html=True,
)

if not get_setting("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set. See the README to add your key.")
    st.stop()

with st.container(border=True):
    language = st.selectbox(
        "Explain in",
        options=list(LANGUAGES),
        format_func=lambda code: {"en": "English", "hi": "हिन्दी (Hindi)", "mr": "मराठी (Marathi)"}[code],
    )
    tab_upload, tab_camera = st.tabs(["Upload a photo", "Use camera"])
    with tab_upload:
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    with tab_camera:
        snapped = st.camera_input("Take a photo")

    photo = snapped or uploaded
    clicked = False
    if photo is not None:
        image_bytes = photo.getvalue()
        st.image(image_bytes)
        clicked = st.button("Tell me what it is", type="primary", use_container_width=True)

if photo is None:
    st.session_state.pop("result", None)
elif clicked:
    with st.spinner("Looking closely…"):
        try:
            st.session_state["result"] = cached_identify(image_bytes, language)
        except AIError as err:
            st.session_state.pop("result", None)
            st.error(str(err))

if "result" in st.session_state:
    show_result(st.session_state["result"])

st.markdown(
    '<p class="footer-note">AI can make mistakes — double-check important things. '
    "Photos are sent to Google's Gemini API to identify them and are not stored by this app.</p>",
    unsafe_allow_html=True,
)
