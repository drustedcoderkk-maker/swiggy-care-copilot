overfit = (
    "### Overfitting check\n\n"
    "The training loss falls steadily from 1.73 to 0.22 and was still decreasing at epoch 150, so the network "
    "is not overfitting yet. Training accuracy (0.961) is no higher than test accuracy (0.967), so the model "
    "generalises, helped by dropout (0.3) and weight decay (1e-4), which stop the network relying on single "
    "features and keep its weights small."
)

parts = [
    open("docs/text_part1.md", encoding="utf-8").read().strip(),
    open("docs/text_clf1_tfidf.md", encoding="utf-8").read().strip(),
    open("docs/text_clf2_mlp.md", encoding="utf-8").read().strip(),
    overfit,
    open("docs/text_clf3_compare.md", encoding="utf-8").read().strip(),
]

with open("docs/text_report.md", "w", encoding="utf-8") as f:
    f.write("\n\n".join(parts) + "\n")