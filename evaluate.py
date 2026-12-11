"""python evaluate.py docs/LICENSE-2.0.pdf [eval_questions.json]
Hallucination = an UNANSWERABLE question that got an answer instead of 'not found'.
Edit the questions/'expect' keywords to match YOUR documents."""
import sys, json, csv
from rag.core import Index, answer

pdf = sys.argv[1]
qs = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "eval_questions.json"))
idx = Index()
idx.add_pdf(pdf, pdf)

rows, halluc, declined, correct = [], 0, 0, 0
n_un = sum(not q["answerable"] for q in qs)
n_an = len(qs) - n_un
for q in qs:
    r = answer(idx, q["q"])
    if q["answerable"]:
        ok = r["found"] and any(k.lower() in r["answer"].lower() for k in q["expect"])
        correct += ok
        verdict = "correct" if ok else "wrong/missed"
    else:
        if r["found"]:
            halluc += 1; verdict = "HALLUCINATED"
        else:
            declined += 1; verdict = "correctly declined"
    rows.append([q["q"], q["answerable"], r["answer"][:150].replace("\n", " "), verdict])
    print(f"{verdict:20} | {q['q']}")

print(f"\nAnswerable correct: {correct}/{n_an}")
print(f"Unanswerable correctly declined: {declined}/{n_un}")
print(f"Hallucination rate: {halluc}/{n_un} = {100*halluc/max(n_un,1):.0f}%")
with open("eval_results.csv", "w", newline="") as f:
    csv.writer(f).writerows([["question", "answerable", "answer", "verdict"], *rows])
