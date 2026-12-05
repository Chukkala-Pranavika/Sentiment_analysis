import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

_lemmatizer = WordNetLemmatizer()
# keep negation words, because removing them breaks phrases like "not bad"
_stop_words = set(stopwords.words('english')) - {"not", "no", "nor", "never"}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if w not in _stop_words]
    # skip lemmatizing words ending in "ss" (fixes "boss" -> "bos")
    words = [w if w.endswith("ss") else _lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

def clean_batch(texts):
    return [clean_text(t) for t in texts]
