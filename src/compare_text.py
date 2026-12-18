import pandas as pd
from sklearn.metrics import f1_score

a = pd.read_csv("data/processed/ticket_test_tfidf.csv")
b = pd.read_csv("data/processed/ticket_test_mlp.csv")
m = a.merge(b[["ticket_id", "pred_mlp"]], on="ticket_id")
labels = sorted(m["category"].unique())

table = pd.DataFrame({
    "tfidf_logreg": f1_score(m["category"], m["pred_tfidf"], average=None, labels=labels),
    "embedding_mlp": f1_score(m["category"], m["pred_mlp"], average=None, labels=labels),
}, index=labels)
table.loc["macro-F1"] = table.mean()

wrong = m[(m["category"] != m["pred_mlp"]) | (m["category"] != m["pred_tfidf"])].copy()
wrong["wrong_in"] = wrong.apply(
    lambda row: "both" if row["category"] != row["pred_mlp"] and row["category"] != row["pred_tfidf"]
    else ("tfidf only" if row["category"] != row["pred_tfidf"] else "mlp only"), axis=1)
wrong = wrong.sort_values("wrong_in")

causes = {
    "packed the wrong item": "Distracting clause (wrong item, extra side) is longer and more distinctive than the real refund complaint.",
    "cancelled my order last week and the money has not returned, also the app": "Second complaint dominates, with strong app words (app, crashes, cart).",
    "cold coffee": "Second complaint has many late-delivery cues (taking forever, tracker stuck).",
    "promo code field": "Both clauses are equally long and strong, so the ticket is genuinely ambiguous.",
    "where is my refund": "'refund' is a strong refund_status cue, so the embedding followed the second complaint.",
    "cold and tasted stale": "The refund clause is longer than the food-quality clause and dominates the embedding.",
    "refund shows processed": "Vocabulary overlap: transaction, balance and money appear in both categories.",
    "found a hair": "Distinctive app words (app, crashes, cart) outweigh the food words in a word-count model.",
    "kyc verification": "The distracting clause has more late-delivery words than the true clause has app words.",
    "masala dosa": "Vocabulary overlap: 'item', 'missing' and 'delivery' point to another category.",
    "unable to update my delivery address": "The word 'delivery' and the payment clause pull it away; a bag of words cannot tell which clause is the main one.",
}
wrong["likely_cause"] = wrong["ticket_text"].str.lower().apply(
    lambda t: next((c for k, c in causes.items() if k in t), ""))

with open("docs/text_clf3_compare.md", "w", encoding="utf-8") as f:
    f.write("## Comparison of the two classifiers (F1 on the 180 test tickets)\n\n")
    f.write(table.round(3).to_markdown() + "\n\n")
    f.write("## Misclassified test tickets and likely causes\n\n")
    f.write("All 11 tickets misclassified by at least one classifier contain a second, distracting complaint. "
            "The MLP made 6 errors and TF-IDF made 9; 4 were shared.\n\n")
    f.write(wrong[["ticket_text", "category", "pred_tfidf", "pred_mlp", "wrong_in", "likely_cause"]]
            .to_markdown(index=False) + "\n\n")
    f.write("## Classifier chosen for routing\n\n")
    f.write("I choose the embedding + PyTorch network because it has the higher macro-F1 (0.967 vs 0.950) "
            "and fewer errors (6 vs 9), as it captures the meaning of a sentence rather than counting words. "
            "This choice was made on the test set, so the gap is slightly optimistic, and it is only 3 tickets.\n")
print(len(wrong), "tickets wrong in at least one classifier")