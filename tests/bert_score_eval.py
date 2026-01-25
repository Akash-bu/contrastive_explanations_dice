from bert_score import score 
import json


preds, refs = [], []

with open("tests/eval_data.jsonl") as f:
    for line in f:
        row = json.loads(line)
        preds.append(row["prediction"])
        refs.append(row["reference"])

def bert_score_eval(preds, refs):
    P, R, F1 = score(
        preds, refs,
        lang = "en",
        verbose  = True
    )
    return F1.mean().item()

print(bert_score_eval(preds, refs))