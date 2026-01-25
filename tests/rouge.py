from rouge_score import rouge_scorer
import json  

preds, refs = [], []

with open("tests/eval_data.jsonl") as f:
    for line in f:
        row = json.loads(line)
        preds.append(row["prediction"])
        refs.append(row["reference"])

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)

def rouge_eval(preds, refs):
    scores = {"r1": [], "r2": [], "rL": []}

    for p, r in zip(preds, refs):
        s = scorer.score(r, p)
        scores["r1"].append(s["rouge1"].fmeasure)
        scores["r2"].append(s["rouge2"].fmeasure)
        scores["rL"].append(s["rougeL"].fmeasure)

    return {k: sum(v) / len(v) for k, v in scores.items()}


print(rouge_eval(preds, refs))