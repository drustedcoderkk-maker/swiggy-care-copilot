import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from text import preprocess


def load_split():
    """80/20 stratified split of the tickets, with a 'clean' column of preprocessed text."""
    t = pd.read_csv("data/raw/tickets.csv")
    t["clean"] = [" ".join(preprocess(x)) for x in t.ticket_text]
    return train_test_split(t, test_size=0.2, stratify=t["category"], random_state=42)


if __name__ == "__main__":
    train, test = load_split()
    pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000, random_state=42))
    pipe.fit(train["clean"], train["category"])
    pred = pipe.predict(test["clean"])

    print(classification_report(test["category"], pred, digits=3))
    print("macro-F1:", f1_score(test["category"], pred, average="macro"))
    labels = sorted(train["category"].unique())
    cm = pd.DataFrame(confusion_matrix(test["category"], pred, labels=labels),
                      index=labels, columns=labels)
    print(cm.to_markdown())
    joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")


    rep = pd.DataFrame(classification_report(test["category"], pred, output_dict=True)).T
    per_class = rep.loc[labels + ["macro avg"], ["precision", "recall", "f1-score", "support"]]
    with open("docs/text_clf1_tfidf.md", "w", encoding="utf-8") as f:
        f.write("## Classifier 1: TF-IDF + logistic regression\n\n")
        f.write("Vectoriser fitted on the 720 training tickets only; test set = 180 tickets (30 per class).\n\n")
        f.write(per_class.round(3).to_markdown() + "\n\n")
        f.write("### Confusion matrix (rows = true, columns = predicted)\n\n" + cm.to_markdown() + "\n")
    out = test[["ticket_id", "ticket_text", "category"]].copy()
    out["pred_tfidf"] = pred
    out.to_csv("data/processed/ticket_test_tfidf.csv", index=False)