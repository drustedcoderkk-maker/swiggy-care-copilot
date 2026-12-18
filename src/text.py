import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(s):
    """Lowercase, remove URLs, @mentions, #hashtags, order references, punctuation and digits; return a list of words."""
    s = s.lower()
    s = re.sub(r"order\s*#?\s*ord\d+", " ", s)        # order #ORD000123 or ord000123
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"#\w+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)                    # removes punctuation AND digits
    return s.split()  


def preprocess(s):
    """clean_text, then remove stop words, then stem or lemmatize."""
    words = [w for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]
    return words  


from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()


def preprocess(s):
    """clean_text, then remove stop words, then Porter-stem."""
    words = [w for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]
    return [_stemmer.stem(w) for w in words]