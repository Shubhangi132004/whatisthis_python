"""Talks to the Google Gemini API.

Sends a photo and gets back structured JSON: the name of the thing,
a simple explanation, and example sentences.
"""
import base64
import io
import json
import time

import requests
from PIL import Image, ImageOps

DEFAULT_MODEL = "gemini-3.5-flash-lite"
LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}


class AIError(Exception):
    """An error whose message is safe and friendly to show to the user."""


# The shape of the answer we want back. Gemini is forced to follow this
# (called "structured output"), so we always get clean JSON, not free text.
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "name": {"type": "STRING", "description": "Most common English name of the main subject"},
        "category": {"type": "STRING", "description": "object, animal, plant, food, place, landmark, vehicle, clothing, activity, art, other"},
        "alsoCalled": {"type": "ARRAY", "items": {"type": "STRING"}},
        "nameInChosenLanguage": {"type": "STRING"},
        "pronunciation": {"type": "STRING", "description": "Easy pronunciation hint, e.g. MEH-doh"},
        "explanation": {"type": "STRING", "description": "1-2 simple sentences, in the chosen language"},
        "whereYouSeeIt": {"type": "STRING"},
        "exampleSentences": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "3 natural English sentences using the name"},
        "exampleTranslations": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Translations of the 3 sentences (empty if English)"},
        "relatedWords": {"type": "ARRAY", "items": {"type": "STRING"}},
        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
        "note": {"type": "STRING"},
    },
    "required": [
        "name", "category", "alsoCalled", "nameInChosenLanguage", "pronunciation",
        "explanation", "whereYouSeeIt", "exampleSentences", "exampleTranslations",
        "relatedWords", "confidence", "note",
    ],
}


def prepare_image(raw_bytes: bytes, max_side: int = 1024) -> bytes:
    """Fix rotation, shrink the photo and convert it to JPEG.

    Smaller images upload faster and use less of the free quota.
    """
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img)  # phone photos can be stored sideways
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=85)
    return out.getvalue()


def build_prompt(language_name: str) -> str:
    return f"""You are a friendly vocabulary helper. Look at the image and identify the MAIN subject
(an object, animal, plant, food, place, landmark, artwork, activity, etc.).
Help someone who does not know what it is called and wants to talk about it confidently.

Rules:
- Give the most common everyday English name first.
- Explanation language: {language_name}. Keep all example sentences in English.
- If the language is English, set exampleTranslations to an empty list.
- Example sentences must be natural, different from each other, and use the name.
- If the image shows a real person, do NOT name or guess who they are.
  Describe the role or activity instead.
- If you are unsure, set confidence to "low" and mention best guesses in "note".
- Never include harmful or explicit descriptions."""


def identify_image(image_bytes: bytes, api_key: str, language: str = "en",
                   model: str = DEFAULT_MODEL) -> dict:
    """Send the photo to Gemini and return the parsed answer as a dict."""
    if not api_key:
        raise AIError("The GEMINI_API_KEY is missing.")

    jpeg = prepare_image(image_bytes)
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": build_prompt(LANGUAGES.get(language, "English"))},
                {"inline_data": {"mime_type": "image/jpeg",
                                 "data": base64.b64encode(jpeg).decode("ascii")}},
            ],
        }],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    # Try up to 3 times: the free AI servers are sometimes busy (503) or slow.
    response = None
    for attempt in (1, 2, 3):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=25)
        except requests.Timeout:
            if attempt == 3:
                raise AIError("The AI took too long to answer. Please try again.")
            continue
        except requests.RequestException:
            raise AIError("Could not reach the AI service. Check your internet connection.")

        if response.status_code in (429, 503) and attempt < 3:
            time.sleep(2 * attempt)  # wait a little longer each time
            continue
        break

    if response.status_code == 429:
        raise AIError("Free limit reached for now. Please try again in a minute.")
    if response.status_code == 503:
        raise AIError("The AI is very busy right now. Please try again in a minute.")
    if response.status_code != 200:
        raise AIError(f"The AI service had a problem (code {response.status_code}).")

    try:
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except (KeyError, IndexError, ValueError):
        raise AIError("The AI could not describe this image. Try a different photo.")
