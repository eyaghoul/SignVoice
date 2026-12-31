"""Natural sentence construction from recognized sign glosses."""

from __future__ import annotations

import re

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    ollama = None
    OLLAMA_AVAILABLE = False

try:
    from .config import OLLAMA_MODEL, OLLAMA_TIMEOUT_SECONDS
except ImportError:
    from config import OLLAMA_MODEL, OLLAMA_TIMEOUT_SECONDS


SYSTEM_PROMPT = (
    "You are a sign-language gloss-to-English assistant. "
    "Arrange ONLY the provided sign glosses into one natural English sentence. "
    "Do not add information that is not present in the signs. "
    "Return only the final sentence."
)
QUESTION_WORDS = {"who", "what", "where", "why", "how", "when"}
COPULA_ADJECTIVES = {
    "good", "bad", "happy", "sad", "cold", "hot", "hungry",
    "thirsty", "sick", "deaf",
}


def clean_signs(signs: list[str] | tuple[str, ...]) -> list[str]:
    return [str(sign).strip().lower() for sign in signs if str(sign).strip()]


def rule_based_sentence(signs: list[str] | tuple[str, ...]) -> str:
    words = clean_signs(signs)
    if not words:
        return ""
    if len(words) == 1:
        punctuation = "?" if words[0] in QUESTION_WORDS else "."
        return words[0].capitalize() + punctuation

    result = []
    subject_seen = False
    for word in words:
        if word in COPULA_ADJECTIVES and subject_seen:
            if not result or result[-1] not in {"is", "are", "am"}:
                result.append("is")
        else:
            subject_seen = bool(result)
        result.append(word)

    question = any(word in QUESTION_WORDS for word in result)
    sentence = " ".join(result)
    sentence = sentence[0].upper() + sentence[1:]
    return sentence + ("?" if question else ".")


class SentenceBuilder:
    def __init__(
        self,
        use_llm: bool = True,
        model: str = OLLAMA_MODEL,
        timeout: float = OLLAMA_TIMEOUT_SECONDS,
    ) -> None:
        self.use_llm = use_llm
        self.model = model
        self.timeout = timeout
        self._llm_status: bool | None = None

    def ollama_available(self) -> bool:
        if not OLLAMA_AVAILABLE or ollama is None:
            return False
        try:
            ollama.list()
            return True
        except Exception:
            return False

    def status(self) -> str:
        if not self.use_llm:
            return "Rule-based fallback"
        if self._llm_status is None:
            return "Ollama status not checked"
        if self._llm_status:
            return f"Ollama active: {self.model}"
        return "Ollama unavailable; rule-based fallback"

    def build(self, signs: list[str] | tuple[str, ...]) -> str:
        words = clean_signs(signs)
        if not words:
            return ""

        if self.use_llm:
            if self._llm_status is None:
                self._llm_status = self.ollama_available()
            if self._llm_status:
                try:
                    response = ollama.chat(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": "Sign glosses: " + ", ".join(words)},
                        ],
                        options={"num_predict": 80, "temperature": 0.1},
                    )
                    generated = re.sub(
                        r"\s+",
                        " ",
                        response["message"]["content"].strip(),
                    )
                    if generated and len(generated) <= max(120, len(words) * 30):
                        return generated
                except Exception:
                    pass
                self._llm_status = False

        return rule_based_sentence(words)
