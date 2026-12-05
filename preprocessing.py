import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

wordnet.ensure_loaded()   # NEW: load WordNet now, so it doesn't fail inside Streamlit's thread

_lemmatizer = WordNetLemmatizer()
_NEGATIONS = {"not", "no", "nor", "never"}
# keep negation words, because removing them breaks phrases like "not bad"
_stop_words = set(stopwords.words('english')) - _NEGATIONS

def _mark_negation(words):
    """Join a negation word with the next word: ['not','bad'] -> ['not_bad']"""
    out, i = [], 0
    while i < len(words):
        if words[i] in _NEGATIONS and i + 1 < len(words) and words[i + 1] not in _NEGATIONS:
            out.append(words[i] + "_" + words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if w not in _stop_words]
    # skip lemmatizing words ending in "ss" (fixes "boss" -> "bos")
    words = [w if w.endswith("ss") else _lemmatizer.lemmatize(w) for w in words]
    words = _mark_negation(words)
    return " ".join(words)

def clean_batch(texts):
    return [clean_text(t) for t in texts]
