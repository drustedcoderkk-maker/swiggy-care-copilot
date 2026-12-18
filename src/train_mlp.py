import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn

from text import clean_text
from train_text import load_split

torch.manual_seed(42)
train, test = load_split()
labels = sorted(train["category"].unique())
lab2id = {l: i for i, l in enumerate(labels)}


def embed(texts):
    enc = SentenceTransformer("all-MiniLM-L6-v2")
    emb = enc.encode([" ".join(clean_text(x)) for x in texts])   # lightly cleaned, not stemmed
    assert emb.shape[1] == 384
    return emb


if __name__ == "__main__":
    Xtr = torch.tensor(embed(train.ticket_text), dtype=torch.float32)
    Xte = torch.tensor(embed(test.ticket_text), dtype=torch.float32)
    ytr = torch.tensor(train.category.map(lab2id).values)
    yte = test.category.map(lab2id).values

    model = nn.Sequential(nn.Linear(384, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 6))
    loss_fn = nn.CrossEntropyLoss()                     # takes raw logits and integer labels
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    log = []
    for epoch in range(1, 151):
        model.train()
        # the five steps, in this order:
        # 1. clear gradients      -> opt.zero_grad()
        # 2. forward pass         -> logits = model(Xtr)
        # 3. loss                 -> loss = loss_fn(logits, ytr)
        # 4. backward pass        -> loss.backward()
        # 5. parameter update     -> opt.step()
        opt.zero_grad()
        logits = model(Xtr)
        loss = loss_fn(logits, ytr)
        loss.backward()
        opt.step()
        if epoch % 10 == 0:
            log.append({"epoch": epoch, "train_loss": round(loss.item(), 4)})

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1).numpy()
        train_acc = (model(Xtr).argmax(dim=1) == ytr).float().mean().item()

    print("train accuracy:", train_acc)
    print(pd.DataFrame(log).to_markdown(index=False))
    print(classification_report(yte, pred, target_names=labels, digits=3))
    print("macro-F1:", f1_score(yte, pred, average="macro"))
    print(pd.DataFrame(confusion_matrix(yte, pred), index=labels, columns=labels).to_markdown())
    torch.save(model.state_dict(), "models/ticket_mlp_v1.pt")


    rep = pd.DataFrame(classification_report(yte, pred, target_names=labels, output_dict=True)).T
    per_class = rep.loc[labels + ["macro avg"], ["precision", "recall", "f1-score", "support"]]
    cm = pd.DataFrame(confusion_matrix(yte, pred), index=labels, columns=labels)
    with open("docs/text_clf2_mlp.md", "w", encoding="utf-8") as f:
        f.write("## Classifier 2: sentence embeddings + PyTorch network\n\n")
        f.write("Architecture: Linear(384, 64), ReLU, Dropout(0.3), Linear(64, 6). Adam, learning rate 0.001, "
                "weight decay 1e-4, 150 epochs, full batch.\n\n")
        f.write("### Training loss every 10 epochs\n\n" + pd.DataFrame(log).to_markdown(index=False) + "\n\n")
        f.write("### Test results\n\n" + per_class.round(3).to_markdown() + "\n\n")
        f.write(f"Training accuracy: {train_acc:.3f}; test accuracy: {(pred == yte).mean():.3f}.\n\n")
        f.write("### Confusion matrix (rows = true, columns = predicted)\n\n" + cm.to_markdown() + "\n")
    out = test[["ticket_id", "ticket_text", "category"]].copy()
    out["pred_mlp"] = [labels[i] for i in pred]
    out.to_csv("data/processed/ticket_test_mlp.csv", index=False)
