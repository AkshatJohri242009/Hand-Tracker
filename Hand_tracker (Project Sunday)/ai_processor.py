from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

# "openai" = use ChatGPT only (needs internet + OPENAI_API_KEY)
# "local"  = use local_ai only (no internet)
# "auto"   = use ChatGPT if key set, else local_ai
AiMode = Literal["openai", "local", "auto"]


@dataclass(frozen=True)
class AiResult:
    ok: bool
    text: str
    message: str


def generate_response(
    prompt: str,
    *,
    mode: AiMode = "auto",
    system_prompt: str = "You are a helpful voice assistant.",
) -> AiResult:
    """
    Uses ChatGPT (internet) or local_ai based on mode.
    mode: "openai" = ChatGPT only, "local" = local_ai only, "auto" = ChatGPT if key set else local_ai.
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return AiResult(ok=False, text="", message="Empty prompt")

    use_openai = False
    if mode == "openai":
        use_openai = True
    elif mode == "local":
        use_openai = False
    else:  # auto
        use_openai = bool(os.getenv("OPENAI_API_KEY"))

    from local_ai import local_response

    if use_openai:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            r = local_response(prompt)
            return AiResult(r.ok, r.text, "No API key; used local AI")
        try:
            from openai import OpenAI  # type: ignore
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                return AiResult(ok=False, text="", message="Empty response from model")
            return AiResult(ok=True, text=text, message="OK (ChatGPT)")
        except Exception as e:
            r = local_response(prompt)
            return AiResult(r.ok, r.text, f"ChatGPT failed; used local: {e}")
    else:
        r = local_response(prompt)
        return AiResult(r.ok, r.text, r.message)

