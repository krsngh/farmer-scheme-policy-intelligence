"""Proposed model: development, ablation and comparison with the benchmarked models.

Protocol (the test set is never used to make a design decision):
  1. Farmer-language adaptive pretraining (FLAP) of ModernBERT on all open-ended survey answers,
     test respondents excluded.
  2. Five variants are compared by 5-fold cross-validation on the 400 training responses:
       text        merged feedback text (the benchmark's ModernBERT setting)
       qsi         questionnaire-structured input
       qsi+flap    QSI on the farmer-adapted encoder
       qsi+cfst    QSI with confidence-filtered self-training
       full        QSI + FLAP + CFST
     The variant with the best mean cross-validated macro-F1 becomes the proposed model.
  3. Every variant is then trained on all 400 responses (5 seeds) and scored once on the 243 held-out
     test responses, and the proposed model is compared with every benchmarked model (exact McNemar).

Predictions are cached in output/proposed_predictions.json so an interrupted run resumes.
Outputs: output/proposed_model_results.xlsx, results/proposed_model_summary.csv
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import model_comparison as mc
from src import proposed as pm
from src.config import MASTER_FILE, MASTER_SHEET, OUTPUT_DIR
from src.evaluation import LABELS, bootstrap_ci, confusion, macro_f1, per_class, read_worksheet
from src.excel_style import save_workbook

ROOT = Path(__file__).resolve().parent.parent
BACKBONE = "answerdotai/ModernBERT-base"
FLAP_DIR = ROOT / "models" / "modernbert-farmer"
VARIANTS = {"text": "Merged text (baseline input)", "qsi": "Questionnaire-structured input (QSI)", "qsi+flap": "QSI + farmer-language pretraining (FLAP)",
            "qsi+cfst": "QSI + confidence-filtered self-training (CFST)", "full": "QSI + FLAP + CFST"}


def load_sets(master):
    def load(name):
        sheet, _ = read_worksheet(OUTPUT_DIR / name, ["Human_Label"])
        return sheet[sheet["Human_Label"].notna()].reset_index(drop=True)
    test, train = load("Annotation_Worksheet.xlsx"), load("Training_Worksheet.xlsx")
    assert not set(test["Source_Excel_Row"]) & set(train["Source_Excel_Row"]), "train/test overlap"
    return train, test


def main(args):
    master = pd.read_excel(MASTER_FILE, sheet_name=MASTER_SHEET)
    rows = master.index + 2
    merged = dict(zip(rows, master["scheme_feedback_text"]))
    structured = {r: pm.structured_text(row) for r, (_, row) in zip(rows, master.iterrows())}
    train, test = load_sets(master)
    tr_rows, te_rows = train["Source_Excel_Row"].to_numpy(), test["Source_Excel_Row"].to_numpy()
    y_tr, y_te = train["Human_Label"].astype(str).to_numpy(), test["Human_Label"].astype(str).to_numpy()
    pool_rows = np.array([r for r, t in merged.items() if isinstance(t, str) and r not in set(tr_rows) | set(te_rows)])
    print(f"train {len(tr_rows)}, test {len(te_rows)}, unlabelled pool {len(pool_rows)}")

    # 1. farmer-language adaptive pretraining
    corpus = pm.farmer_corpus(master, te_rows)
    flap_log = {}
    if not (FLAP_DIR / "config.json").exists():
        print(f"Adaptive pretraining on {len(corpus):,} farmer texts")
        t0 = time.time()
        losses = pm.adaptive_pretrain(corpus, BACKBONE, FLAP_DIR, epochs=args.flap_epochs)
        flap_log = {"corpus_texts": len(corpus), "epochs": args.flap_epochs, "mlm_loss": losses, "seconds": round(time.time() - t0)}
        (FLAP_DIR / "flap_log.json").write_text(json.dumps(flap_log, indent=1))
    else:
        flap_log = json.loads((FLAP_DIR / "flap_log.json").read_text())
        print(f"Adapted encoder reused from {FLAP_DIR}")

    cache_path = OUTPUT_DIR / "proposed_predictions.json"
    key = hashlib.sha1(json.dumps([list(map(int, te_rows)), list(map(int, tr_rows)), list(y_tr), args.threshold, args.pseudo_weight]).encode()).hexdigest()
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("__key__") != key:
        cache = {"__key__": key}

    def run(tag, fn):
        if tag not in cache:
            t0 = time.time()
            cache[tag] = np.asarray(fn()).tolist()
            cache_path.write_text(json.dumps(cache))
            print(f"    {tag}: {time.time() - t0:.0f}s")
        return np.asarray(cache[tag])

    def texts(rs, style):
        return [(structured if style == "qsi" else merged)[r] for r in rs]

    def train_variant(variant, fit_rows, fit_y, eval_rows, seeds, prefix):
        """Returns list (per seed) of probability arrays for eval_rows, plus pseudo-label statistics."""
        style = "text" if variant == "text" else "qsi"
        backbone = str(FLAP_DIR) if "flap" in variant or variant == "full" else BACKBONE
        selftrain = "cfst" in variant or variant == "full"
        x_fit, x_eval = texts(fit_rows, style), texts(eval_rows, style)
        stats = None
        if not selftrain:
            return [run(f"{prefix}|{variant}|s{s}", lambda s=s: pm.finetune(x_fit, fit_y, x_eval, s, backbone)) for s in seeds], stats
        teacher = "qsi+flap" if variant == "full" else "qsi"
        x_pool = texts(pool_rows, style)
        teacher_probs = [run(f"{prefix}|teacher-{teacher}|s{s}", lambda s=s: pm.finetune(x_fit, fit_y, x_pool, s, backbone)) for s in seeds]
        keep, pseudo = pm.pseudo_labels(teacher_probs, args.threshold)
        stats = {"pool": len(pool_rows), "kept": int(keep.sum()), **{f"kept_{l}": int((pseudo[keep] == l).sum()) for l in LABELS}}
        x_st = x_fit + [x for x, k in zip(x_pool, keep) if k]
        y_st = np.concatenate([fit_y, pseudo[keep]])
        w_st = np.concatenate([np.ones(len(fit_y)), np.full(int(keep.sum()), args.pseudo_weight)])
        return [run(f"{prefix}|{variant}|s{s}", lambda s=s: pm.finetune(x_st, y_st, x_eval, s, backbone, weights=w_st)) for s in seeds], stats

    # 2. cross-validation on the training set
    print("Cross-validation on the training set")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    for variant in VARIANTS:
        fold_f1 = []
        for k, (a, b) in enumerate(skf.split(tr_rows, y_tr)):
            probs, _ = train_variant(variant, tr_rows[a], y_tr[a], tr_rows[b], range(args.cv_seeds), f"cv{k}")
            fold_f1 += [macro_f1(y_tr[b], pm.to_labels(p)) for p in probs]
        cv_rows.append({"variant": variant, "description": VARIANTS[variant], "cv_macro_f1_mean": round(np.mean(fold_f1), 3), "cv_macro_f1_sd": round(np.std(fold_f1, ddof=1), 3), "runs": len(fold_f1)})
        print(f"  {variant:10s} CV macro-F1 {np.mean(fold_f1):.3f} ± {np.std(fold_f1, ddof=1):.3f}")
    cv = pd.DataFrame(cv_rows)
    chosen = cv.sort_values("cv_macro_f1_mean").iloc[-1]["variant"]
    print(f"Selected by cross-validation: {chosen}")

    # 3. held-out test evaluation of every variant
    print("Held-out test evaluation")
    test_rows, test_preds, pseudo_stats = [], {}, {}
    for variant in VARIANTS:
        probs, stats = train_variant(variant, tr_rows, y_tr, te_rows, range(args.seeds), "test")
        if stats:
            pseudo_stats[variant] = stats
        row, pred = mc.method_row(VARIANTS[variant], "proposed (ablation)", y_te, [pm.to_labels(p) for p in probs])
        test_rows.append({"variant": variant, **row})
        test_preds[variant] = pred
        print(f"  {variant:10s} test macro-F1 {row['macro_f1']:.3f} (seeds {row.get('macro_f1_seed_mean_sd')})")
    ablation = pd.DataFrame(test_rows)

    # 4. comparison with the benchmarked models
    bench = json.loads((OUTPUT_DIR / "model_predictions.json").read_text())["methods"]
    bench_methods = pd.read_excel(OUTPUT_DIR / "model_comparison_results.xlsx", sheet_name="Methods")
    proposed_pred = test_preds[chosen]
    comp = []
    for name, entry in bench.items():
        if name.startswith("__"):
            continue
        runs_ = [np.array(r) for r in entry["runs"]]
        pred = runs_[0] if len(runs_) == 1 else mc.majority_vote(runs_)
        if len(pred) != len(y_te):
            continue
        b, c, p = mc.mcnemar(y_te, proposed_pred, pred)
        comp.append({"compared_with": name, "macro_f1": round(macro_f1(y_te, pred), 3), "proposed_correct_only": b, "other_correct_only": c, "mcnemar_exact_p": p})
    claude = pd.read_csv(OUTPUT_DIR / "claude_test_predictions.csv").set_index("Source_Excel_Row")["label"].astype(str)
    cl_pred = test["Source_Excel_Row"].map(claude).to_numpy()
    b, c, p = mc.mcnemar(y_te, proposed_pred, cl_pred)
    comp.append({"compared_with": "Claude Opus 5.5 (zero-shot)", "macro_f1": round(macro_f1(y_te, cl_pred), 3), "proposed_correct_only": b, "other_correct_only": c, "mcnemar_exact_p": p})
    comp = pd.DataFrame(comp).sort_values("macro_f1", ascending=False)
    print(comp.to_string(index=False))

    final = {VARIANTS[v]: p for v, p in test_preds.items()}
    sheets = {
        "Summary": pd.DataFrame([{"selected_variant": chosen, "description": VARIANTS[chosen], "selection": "best mean macro-F1 in 5-fold CV on the training set",
                                  "test_macro_f1": ablation.set_index("variant").loc[chosen, "macro_f1"], "pseudo_threshold": args.threshold,
                                  "pseudo_weight": args.pseudo_weight, "flap_corpus_texts": flap_log.get("corpus_texts"), "flap_mlm_loss": str(flap_log.get("mlm_loss"))}]),
        "Cross-Validation": cv, "Test Ablation": ablation, "Comparison": comp,
        "Per Class": pd.concat([per_class(y_te, p).assign(method=n) for n, p in final.items()], ignore_index=True),
        "Confusion": pd.concat([confusion(y_te, p).assign(method=n) for n, p in final.items()], ignore_index=True),
        "Pseudo Labels": pd.DataFrame([{"variant": k, **v} for k, v in pseudo_stats.items()]),
        "Input Examples": pd.DataFrame({"merged_text": texts(te_rows[:8], "text"), "questionnaire_structured": texts(te_rows[:8], "qsi")}),
    }
    save_workbook(OUTPUT_DIR / "proposed_model_results.xlsx", sheets)
    (ROOT / "results").mkdir(exist_ok=True)
    ablation[["variant", "method", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_f1_ci95", "macro_f1_seed_mean_sd", "cohen_kappa"]].merge(
        cv[["variant", "cv_macro_f1_mean", "cv_macro_f1_sd"]], on="variant").to_csv(ROOT / "results" / "proposed_model_summary.csv", index=False)
    print("Saved output/proposed_model_results.xlsx and results/proposed_model_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5, help="seeds for the test evaluation (default 5)")
    parser.add_argument("--cv-seeds", type=int, default=2, help="seeds per fold in cross-validation (default 2)")
    parser.add_argument("--threshold", type=float, default=0.9, help="pseudo-label confidence threshold (default 0.9)")
    parser.add_argument("--pseudo-weight", type=float, default=0.5, help="loss weight of pseudo-labelled examples (default 0.5)")
    parser.add_argument("--flap-epochs", type=int, default=3, help="adaptive pretraining epochs (default 3)")
    main(parser.parse_args())
