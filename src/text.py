import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase, remove URLs, @mentions, #hashtags, order references, punctuation and digits; return a list of words."""
    s = s.lower()
    s = re.sub(r"order\s*#?\s*ord\d+", " ", s)        # order #ORD000123 or ord000123
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"#\w+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)                    # removes punctuation AND digits
    return s.split()  


_cache = {}
LABELS = ["app_or_account", "food_quality", "late_delivery",
          "payment_failure", "refund_status", "wrong_or_missing_item"]


def preprocess(s):
    """clean_text, then remove stop words, then Porter-stem."""
    words = [w for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]
    return [_stemmer.stem(w) for w in words]


def classify_ticket(text):
    """Return (category, confidence) using the embedding + PyTorch classifier."""
    import torch
    from sentence_transformers import SentenceTransformer
    from torch import nn

    if "model" not in _cache:
        net = nn.Sequential(nn.Linear(384, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 6))
        net.load_state_dict(torch.load("models/ticket_mlp_v1.pt"))
        net.eval()
        _cache["model"] = (SentenceTransformer("all-MiniLM-L6-v2"), net)
    enc, net = _cache["model"]
    emb = enc.encode([" ".join(clean_text(text))])
    with torch.no_grad():
        probs = torch.softmax(net(torch.tensor(emb, dtype=torch.float32)), dim=1)[0]
    i = int(probs.argmax())
    return LABELS[i], float(probs[i])
