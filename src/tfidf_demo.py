import math

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from text import preprocess


def tfidf_manual(corpus, doc_index, term):
    """corpus is a list of token lists. TF = count in doc / words in doc; IDF = ln(N / docs containing term)."""
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if len(doc) > 0 else 0
    n_docs_with_term = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / n_docs_with_term) if n_docs_with_term > 0 else 0
    return tf * idf


if __name__ == "__main__":
    t = pd.read_csv("data/raw/tickets.csv")
    corpus = [preprocess(x) for x in t.ticket_text]
    joined = [" ".join(c) for c in corpus]

    bow = CountVectorizer().fit_transform(joined)
    tfidf = TfidfVectorizer().fit_transform(joined)
    for name, m in [("BoW", bow), ("TF-IDF", tfidf)]:
        zero_pct = 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))
        print(name, "shape", m.shape, "zero cells %", round(zero_pct, 2))
    print("Counts per category:\n", t.category.value_counts())