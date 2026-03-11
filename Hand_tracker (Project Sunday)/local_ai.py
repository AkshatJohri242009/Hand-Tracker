"""
Small local AI for voice assistant — no internet required.
Edit RESPONSES and INTENTS in this file to add your own replies.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime
# ——— Add your own intents and responses here ———

# Keywords (lowercase) -> list of possible replies
INTENTS: dict[str, list[str]] = {
    "joke": [
        "Why did the scarecrow win an award? He was outstanding in his field.",
        "What do you call a bear with no teeth? A gummy bear.",
        "Why don't scientists trust atoms? Because they make up everything.",
        "What did the ocean say to the beach? Nothing, it just waved.",
        "Why did the bicycle fall over? Because it was two tired.",
    ],
    "hello": [
        "Hello! How can I help you?",
        "Hi there! What can I do for you?",
        "Hey! Ready when you are.",
    ],
    "time": [],  # filled by code
    "date": [],
    "thanks": [
        "You're welcome!",
        "Happy to help!",
        "Anytime!",
    ],
    "help": [
        "You can ask me for a joke, the time, say hello, or ask anything. I'm a small local AI — add more in local_ai.py!",
    ],
    "who are you": [
        "I'm your local voice assistant. I run on this computer and don't need the internet. You can customize my replies in local_ai.py.",
    ],
    "default": [
        "I'm not sure how to answer that. Try asking for a joke, the time, or say hello. You can teach me more by editing local_ai.py.",
    ],
}

# Phrases that trigger each intent (lowercase)
TRIGGERS: dict[str, list[str]] = {
    "joke": ["joke", "tell me a joke", "make me laugh", "something funny"],
    "hello": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"],
    "time": ["time", "what time", "whats the time", "what is the time", "current time"],
    "date": ["date", "what date", "whats the date", "what day", "today"],
    "thanks": ["thanks", "thank you", "thank you so much", "thx"],
    "help": ["help", "what can you do", "how does this work"],
    "who are you": ["who are you", "what are you", "your name"],
}


@dataclass(frozen=True)
class LocalAiResult:
    ok: bool
    text: str
    message: str


def _get_time_response() -> str:
    now = datetime.now()
    return f"The time is {now.strftime('%I %M %p').lstrip('0')}."


def _get_date_response() -> str:
    now = datetime.now()
    return f"Today is {now.strftime('%A, %B %d, %Y')}."


def _match_intent(prompt: str) -> str:
    p = prompt.lower().strip()
    for intent, phrases in TRIGGERS.items():
        for phrase in phrases:
            if phrase in p or p in phrase:
                return intent
    return "default"


def local_response(prompt: str) -> LocalAiResult:
    """
    Get a response from the local AI. No internet required.
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return LocalAiResult(ok=False, text="", message="Empty prompt")

    intent = _match_intent(prompt)
    choices = list(INTENTS.get(intent, INTENTS["default"]))

    if intent == "time":
        choices = [_get_time_response()]
    elif intent == "date":
        choices = [_get_date_response()]

    if not choices:
        choices = INTENTS["default"]

    text = random.choice(choices)
    return LocalAiResult(ok=True, text=text, message="OK (local AI)")
