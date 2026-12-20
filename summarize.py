"""Collect the A4D AUROCs written by run_all.sh into one table (like Table 3 of the paper).

    python summarize.py            -> prints a markdown table, writes results/summary.csv
"""
import glob
import os

import pandas as pd

ORDER = ["fgsm", "pgd", "autoattack", "bim", "cw", "deepfool", "square"]
rows = []
for f in glob.glob("results/*/*/results_pca_*.xlsx"):
    dataset = f.split(os.sep)[1]
    last = pd.read_excel(f).iloc[-1]
    rows.append({"dataset": dataset, "attack": last["run_name"], "auc": 100 * last["auc"],
                 "auc_succeeded": 100 * last["auc_succeeded"],
                 "attack_success": 100 * last["attack_success_rate"]})
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("No results found under results/<dataset>/<attack>/")
df.to_csv("results/summary.csv", index=False)
for metric in ["auc", "auc_succeeded", "attack_success"]:
    t = df.pivot(index="dataset", columns="attack", values=metric)
    t = t[[a for a in ORDER if a in t.columns]]
    t["Avg."] = t.mean(axis=1)
    print(f"\n### {metric}\n")
    print(t.round(2).to_string())
