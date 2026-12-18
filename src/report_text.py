import math

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from tfidf_demo import tfidf_manual
from text import clean_text, preprocess

t = pd.read_csv("data/raw/tickets.csv")
sample = t.sample(5, random_state=42)

with open("docs/text_report.md", "w", encoding="utf-8") as f:
    f.write("# Part C: Ticket text report\n\n## Five tickets before and after cleaning\n\n")
    f.write("| original | after preprocess |\n|:--|:--|\n")
    for text in sample.ticket_text:
        f.write(f"| {text} | {' '.join(preprocess(text))} |\n")
    f.write("\n## Stemming vs lemmatization\n\n")
    f.write("I chose stemming (Porter). On three words from this corpus the two techniques differ: "
            "'goes' becomes 'goe' under stemming but 'go' under lemmatization, 'does' becomes 'doe' "
            "but 'do', and 'delivery' becomes 'deliveri' but stays 'delivery'. "
            "The stems are not real words, but that does not matter for routing: the classifier only needs "
            "related forms of a word (for example deliver and delivered, which both become 'deliv') "
            "to map to the same feature, and stemming does this quickly without needing a dictionary download.\n")

    corpus = [preprocess(x) for x in t.ticket_text]
    joined = [" ".join(c) for c in corpus]
    cv = CountVectorizer().fit(joined)
    bow = cv.transform(joined)
    tf_m = TfidfVectorizer().fit_transform(joined)

    f.write("\n## Bag of Words and TF-IDF\n\n")
    f.write(f"Vocabulary size: {len(cv.vocabulary_)}\n\n")
    f.write("| matrix | shape | zero cells (%) |\n|:--|:--|--:|\n")
    for name, m in [("Bag of Words", bow), ("TF-IDF", tf_m)]:
        zero = 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))
        f.write(f"| {name} | {m.shape[0]} x {m.shape[1]} | {zero:.2f} |\n")

    f.write("\n## Class balance\n\n" + t.category.value_counts().to_markdown() + "\n")

    # Manual TF-IDF for the first ticket that contains the stemmed term 'refund'
    term = "refund"
    d = next(i for i, c in enumerate(corpus) if term in c)
    doc = corpus[d]
    n_with = sum(term in c for c in corpus)
    tf = doc.count(term) / len(doc)
    idf = math.log(len(corpus) / n_with)
    f.write(f'\n## Manual TF-IDF\n\nTicket index {d}: "{t.ticket_text[d]}"\n\n')
    f.write(f"Preprocessed words ({len(doc)}): {' '.join(doc)}\n\n")
    f.write(f"- Count of '{term}' in this ticket: {doc.count(term)}\n")
    f.write(f"- TF = {doc.count(term)} / {len(doc)} = {tf:.4f}\n")
    f.write(f"- Tickets containing '{term}': {n_with} of {len(corpus)}\n")
    f.write(f"- IDF = ln({len(corpus)} / {n_with}) = {idf:.4f} (natural log)\n")
    f.write(f"- TF-IDF = {tf:.4f} x {idf:.4f} = {tfidf_manual(corpus, d, term):.4f}\n\n")
    top = sorted(set(doc), key=lambda w: tfidf_manual(corpus, d, w), reverse=True)[:5]
    f.write("Five highest-scoring terms in this ticket:\n\n| term | TF-IDF |\n|:--|--:|\n")
    for w in top:
        f.write(f"| {w} | {tfidf_manual(corpus, d, w):.4f} |\n")
