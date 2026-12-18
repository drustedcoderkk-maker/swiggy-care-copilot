import pandas as pd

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