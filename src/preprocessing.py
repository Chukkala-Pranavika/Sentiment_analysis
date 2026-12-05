"""Text preprocessing utilities shared between training and the Streamlit app."""

import re
from typing import Iterable

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer


def _ensure_nltk_resources() -> None:
    """Download required NLTK corpora only if not already available locally."""
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    try:
        wordnet.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        # Preload WordNet on startup so it doesn't lazily fail inside Streamlit's thread.
        wordnet.ensure_loaded()


_ensure_nltk_resources()

_LEMMATIZER = WordNetLemmatizer()
_NEGATIONS = {"not", "no", "nor", "never"}
# Keep negation words so phrases like "not bad" preserve their polarity.
_STOP_WORDS = set(stopwords.words("english")) - _NEGATIONS


def _mark_negation(words: list[str]) -> list[str]:
    """Join a negation word with the next token (e.g., ['not', 'bad'] -> ['not_bad'])."""
    marked: list[str] = []
    i = 0
    while i < len(words):
        if (
            words[i] in _NEGATIONS
            and i + 1 < len(words)
            and words[i + 1] not in _NEGATIONS
        ):
            marked.append(f"{words[i]}_{words[i + 1]}")
            i += 2
        else:
            marked.append(words[i])
            i += 1
    return marked


def clean_text(text: str) -> str:
    """Normalize, clean, lemmatize, and mark negations in a single text string."""
    normalized = str(text).lower()
    normalized = re.sub(r"http\S+", "", normalized)
    normalized = re.sub(r"[^a-z\s]", "", normalized)

    words = [w for w in normalized.split() if w not in _STOP_WORDS]
    # Skip lemmatizing words ending in "ss" (prevents "boss" -> "bos").
    words = [w if w.endswith("ss") else _LEMMATIZER.lemmatize(w) for w in words]
    words = _mark_negation(words)
    return " ".join(words)


def clean_batch(texts: Iterable[str]) -> list[str]:
    """Apply `clean_text` across an iterable of texts for sklearn Pipeline."""
    return [clean_text(t) for t in texts]
