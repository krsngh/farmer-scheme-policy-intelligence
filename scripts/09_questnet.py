"""QUEST-Net (own model): design search, ablation, interpretation and comparison with the benchmark.

Protocol (the test set is never used to make a design decision; test respondents' ratings are never used):
  Stage A  design search by 5-fold cross-validation on the 400 training responses:
           fusion {concat, gated, attention} x closed-to-open auxiliary weight lambda {0, 0.5, 1.0}.
           The best mean cross-validated macro-F1 defines the proposed QUEST-Net.
  Stage B  ablation of the proposed configuration (cross-validated): remove the questionnaire fields,
           the agricultural cues, the answer status, or the auxiliary rating supervision; plus a
           reference logistic regression on the same merged-text embedding.
  Test     every configuration trained on all 400 responses (5 seeds), scored once on 243 test responses.
  Explain  field occlusion of the proposed model.
Outputs: output/questnet_results.xlsx, output/questnet_test_predictions.json, results/questnet_summary.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src import model_comparison as mc
from src.config import MASTER_FILE, MASTER_SHEET, OUTPUT_DIR
from src.evaluation import LABELS, confusion, macro_f1, per_class, read_worksheet
from src.excel_style import save_workbook
from src.proposed import to_labels
from src.questnet import AUX_COLS, CUES, FIELD_NAMES, QUESTNetClassifier, build_features

ROOT = Path(__file__).resolve().parent.parent
ENCODER = "sentence-transformers/all-mpnet-base-v2"
FUSIONS, LAMBDAS = ["concat", "gated", "attention"], [0.0, 0.5, 1.0]


def features(master, rows):
    cache = OUTPUT_DIR / "questnet_features.npz"
    if cache.exists():
        data = np.load(cache)
        if list(data["rows"]) == list(rows):
            return {k: data[k] for k in ("emb", "status", "cues", "merged_emb", "aux")}
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ENCODER, device="cpu")
    t0 = time.time()
    feats = build_features(master.loc[np.asarray(rows) - 2], lambda t: enc.encode(t, batch_size=64, normalize_embeddings=True, show_progress_bar=False))
    print(f"  embedded {len(rows)} respondents in {time.time() - t0:.0f}s")
    np.savez_compressed(cache, rows=np.asarray(rows), **feats)
    return feats


def main(args):
    master = pd.read_excel(MASTER_FILE, sheet_name=MASTER_SHEET)
    load = lambda n: (lambda s: s[s["Human_Label"].notna()].reset_index(drop=True))(read_worksheet(OUTPUT_DIR / n, ["Human_Label"])[0])
    train, test = load("Training_Worksheet.xlsx"), load("Annotation_Worksheet.xlsx")
    fb_rows = (master.index[master["scheme_feedback_text"].notna()] + 2).to_numpy()
    pos = {r: i for i, r in enumerate(fb_rows)}
    feats = features(master, fb_rows)
    tr = np.array([pos[r] for r in train["Source_Excel_Row"]]); te = np.array([pos[r] for r in test["Source_Excel_Row"]])
    y_tr, y_te = train["Human_Label"].astype(str).to_numpy(), test["Human_Label"].astype(str).to_numpy()
    non_test = np.setdiff1d(np.arange(len(fb_rows)), te)
    print(f"train {len(tr)}, test {len(te)}, respondents usable for auxiliary rating supervision {len(non_test)}")

    configs = {f"{f}|{l}": (f"QUEST-Net, {f} fusion, lambda={l}", {"fusion": f}, l) for f in FUSIONS for l in LAMBDAS}

    def fit_predict(key, fit_idx, fit_y, eval_idx, seed, exclude):
        _, arch, lam = configs[key]
        clf = QUESTNetClassifier(seed=seed, epochs=args.epochs, aux_weight=lam, **arch)
        return clf.fit(feats, fit_idx, fit_y, aux_idx=np.setdiff1d(non_test, exclude)).predict_proba(feats, eval_idx)

    def logreg(fit_idx, fit_y, eval_idx):
        return LogisticRegression(max_iter=2000, class_weight="balanced").fit(feats["merged_emb"][fit_idx], fit_y).predict(feats["merged_emb"][eval_idx])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    cv_cache_path = OUTPUT_DIR / "questnet_cv_cache.json"
    cv_cache = json.loads(cv_cache_path.read_text()) if cv_cache_path.exists() else {}

    def cross_validate(key, stage):
        desc = configs[key][0] if key in configs else "Logistic regression on the merged-text embedding"
        tag = f"{key}|cv_seeds={args.cv_seeds}|epochs={args.epochs}"
        if tag in cv_cache:   # resume an interrupted run
            mean, sd = cv_cache[tag]
            cv_rows.append({"stage": stage, "variant": key, "description": desc, "cv_macro_f1_mean": mean, "cv_macro_f1_sd": sd})
            print(f"  {key:16s} CV macro-F1 {mean:.3f} ± {sd:.3f} (cached)", flush=True)
            return mean
        f1s = []
        for a, b in skf.split(tr, y_tr):
            if key == "logreg":
                f1s.append(macro_f1(y_tr[b], logreg(tr[a], y_tr[a], tr[b])))
            else:   # ratings of the validation fold are withheld, as for the test set
                f1s += [macro_f1(y_tr[b], to_labels(fit_predict(key, tr[a], y_tr[a], tr[b], s, tr[b]))) for s in range(args.cv_seeds)]
        cv_rows.append({"stage": stage, "variant": key, "description": desc, "cv_macro_f1_mean": round(np.mean(f1s), 3), "cv_macro_f1_sd": round(np.std(f1s, ddof=1), 3)})
        cv_cache[tag] = [round(float(np.mean(f1s)), 4), round(float(np.std(f1s, ddof=1)), 4)]
        cv_cache_path.write_text(json.dumps(cv_cache, indent=1))
        print(f"  {key:16s} CV macro-F1 {np.mean(f1s):.3f} ± {np.std(f1s, ddof=1):.3f}", flush=True)
        return np.mean(f1s)

    print("Stage A: design search")
    scores = {k: cross_validate(k, "A: design search") for k in list(configs)}
    chosen = max(scores, key=scores.get)
    _, c_arch, c_lam = configs[chosen]
    print(f"Proposed QUEST-Net (by CV): {configs[chosen][0]}")
    ablations = {"-fields": ("without questionnaire fields (merged text)", {"use_fields": False}, c_lam),
                 "-cues": ("without agricultural cues", {"use_cues": False}, c_lam),
                 "-status": ("without answer status", {"use_status": False}, c_lam)}
    if c_lam > 0:
        ablations["-ctoa"] = ("without auxiliary rating supervision", {}, 0.0)
    for k, (d, change, lam) in ablations.items():
        configs[k] = (f"QUEST-Net {d}", {**c_arch, **change}, lam)
    print("Stage B: ablation")
    for k in ablations:
        cross_validate(k, "B: ablation")
    cross_validate("logreg", "B: reference")
    cv = pd.DataFrame(cv_rows)

    print("Held-out test evaluation")
    rows, preds = [], {}
    for key in [chosen] + list(ablations) + [k for k in scores if k != chosen]:
        probs = [fit_predict(key, tr, y_tr, te, s, te) for s in range(args.seeds)]
        row, pred = mc.method_row(configs[key][0], "own model", y_te, [to_labels(p) for p in probs])
        rows.append({"variant": key, "proposed": key == chosen, **row}); preds[key] = pred
        print(f"  {key:16s} test macro-F1 {row['macro_f1']:.3f} (seeds {row.get('macro_f1_seed_mean_sd')})", flush=True)
    lr_row, lr_pred = mc.method_row("Logistic regression on the merged-text embedding", "reference", y_te, [logreg(tr, y_tr, te)])
    rows.append({"variant": "logreg", "proposed": False, **lr_row}); preds["logreg"] = lr_pred
    test_table = pd.DataFrame(rows)

    # field occlusion of the proposed model
    occ = np.mean([QUESTNetClassifier(seed=s, epochs=args.epochs, aux_weight=c_lam, **c_arch).fit(feats, tr, y_tr, aux_idx=non_test).field_occlusion(feats, te)
                   for s in range(args.seeds)], 0)
    occ_frame = pd.DataFrame(occ, columns=FIELD_NAMES).assign(predicted=preds[chosen], human=y_te)
    occ_summary = occ_frame.groupby("predicted")[FIELD_NAMES].mean().round(3).reset_index()
    print("Field importance (occlusion):"); print(occ_summary.to_string(index=False))

    # comparison with every benchmarked model
    bench = json.loads((OUTPUT_DIR / "model_predictions.json").read_text())["methods"]
    mine, comp = preds[chosen], []
    for name, entry in bench.items():
        if name.startswith("__"):
            continue
        r = [np.array(x) for x in entry["runs"]]
        p = r[0] if len(r) == 1 else mc.majority_vote(r)
        if len(p) == len(y_te):
            b, c, pv = mc.mcnemar(y_te, mine, p)
            comp.append({"compared_with": name, "macro_f1": round(macro_f1(y_te, p), 3), "questnet_correct_only": b, "other_correct_only": c, "mcnemar_exact_p": pv})
    claude = pd.read_csv(OUTPUT_DIR / "claude_test_predictions.csv").set_index("Source_Excel_Row")["label"].astype(str)
    cp = test["Source_Excel_Row"].map(claude).to_numpy()
    b, c, pv = mc.mcnemar(y_te, mine, cp)
    comp.append({"compared_with": "Claude Opus 5.5 (zero-shot)", "macro_f1": round(macro_f1(y_te, cp), 3), "questnet_correct_only": b, "other_correct_only": c, "mcnemar_exact_p": pv})
    comp = pd.DataFrame(comp).sort_values("macro_f1", ascending=False)
    print(comp.to_string(index=False))

    clf = QUESTNetClassifier(epochs=1, aux_weight=c_lam, **c_arch).fit(feats, tr[:8], y_tr[:8])
    n_params = sum(p.numel() for p in clf.model.parameters())
    final = {(configs[k][0] if k in configs else "Logistic regression (embedding)"): p for k, p in preds.items()}
    save_workbook(OUTPUT_DIR / "questnet_results.xlsx", {
        "Summary": pd.DataFrame([{"proposed": configs[chosen][0], "fusion": c_arch["fusion"], "aux_weight": c_lam,
                                  "test_macro_f1": test_table.set_index("variant").loc[chosen, "macro_f1"], "trainable_parameters": n_params,
                                  "encoder": ENCODER + " (frozen)", "epochs": args.epochs, "cues": ", ".join(CUES), "aux_targets": ", ".join(AUX_COLS),
                                  "aux_respondents": len(non_test)}]),
        "Cross-Validation": cv, "Test": test_table, "Comparison": comp, "Field Occlusion": occ_summary,
        "Per Class": pd.concat([per_class(y_te, p).assign(method=n) for n, p in final.items()], ignore_index=True),
        "Confusion": pd.concat([confusion(y_te, p).assign(method=n) for n, p in final.items()], ignore_index=True),
    })
    json.dump({"proposed": chosen, "rows": list(map(int, test["Source_Excel_Row"])), "pred": list(mine), "occlusion": occ.round(4).tolist()},
              open(OUTPUT_DIR / "questnet_test_predictions.json", "w"))
    (ROOT / "results").mkdir(exist_ok=True)
    test_table[["variant", "proposed", "method", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_f1_ci95", "macro_f1_seed_mean_sd", "cohen_kappa"]].merge(
        cv[["variant", "cv_macro_f1_mean", "cv_macro_f1_sd"]], on="variant", how="left").to_csv(ROOT / "results" / "questnet_summary.csv", index=False)
    print(f"QUEST-Net trainable parameters: {n_params:,}. Saved output/questnet_results.xlsx and results/questnet_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cv-seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    main(ap.parse_args())
