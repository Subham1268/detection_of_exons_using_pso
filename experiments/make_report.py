# experiments/make_report.py
"""Turns the JSON outputs of e1-e6 into the revision's tables (Markdown + CSV) and figures.

Every number in results/tables and results/figures comes from a file in results/.
Missing inputs are skipped, so the report can be built while experiments are still running.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, build_dataset, load_config  # noqa: E402

TAB, FIG = os.path.join(RESULTS, "tables"), os.path.join(RESULTS, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
COLS = ["auc", "auprc", "accuracy", "precision", "recall", "specificity", "f1", "mcc"]
NAMES = {"auc": "AUROC", "auprc": "AUPRC", "accuracy": "Accuracy", "precision": "Precision",
         "recall": "Recall", "specificity": "Specificity", "f1": "F1", "mcc": "MCC"}
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9})


def load(*p):
    path = os.path.join(RESULTS, *p)
    return json.load(open(path)) if os.path.exists(path) else None


def ms(s, k):
    return f"{s[k]['mean']:.3f} ± {s[k]['sd']:.3f}"


def pt(m, k):
    return f"{m[k]:.3f}"


def write(name, df, title, note=""):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    with open(os.path.join(TAB, f"{name}.md"), "w") as f:
        f.write(f"**{title}**\n\n{df.to_markdown(index=False)}\n")
        if note:
            f.write(f"\n{note}\n")
    print(f"wrote {name}")


cfg = load_config()

# Table 1 - dataset
fe = load("final", "final_evaluation_pso.json")
if fe:
    d = fe["dataset"]
    rows = [("GenBank records provided", 293), ("Records excluded", "; ".join(f"{a} ({r})" for a, r in d["genes_skipped"])),
            ("Human genes used", d["genes_used"]),
            ("Gene similarity groups (20-mer containment; CDS ≥0.3 or genomic ≥0.5)", d["similarity_groups"]),
            ("Window / step (bp)", f"{d['window_size']} / {cfg['data']['step_size']}"),
            ("Label", "centre nucleotide inside an annotated CDS segment"),
            ("Windows (positive fraction)", f"{d['windows_total']} ({d['positive_fraction']:.3f})"),
            ("Development genes / windows / positives", f"{d['dev_genes']} / {d['dev_windows']} / {d['dev_positive']}"),
            ("Held-out test genes / windows / positives", f"{d['test_genes']} / {d['test_windows']} / {d['test_positive']}")]
    write("table1_dataset", pd.DataFrame(rows, columns=["Item", "Value"]), "Table 1. Dataset and gene-level split")
    with open(os.path.join(TAB, "test_gene_accessions.txt"), "w") as f:
        f.write("\n".join(d["test_accessions"]) + "\n")

# Table 2 - leakage
A, B = load("leakage", "part_A_original_pipeline.json"), load("leakage", "part_B_protocols.json")
rows = []
if A:
    rows.append(["Original pipeline, re-run (100 bp, window split, SMOTE before CV)", "5-fold CV",
                 *[ms(A["cv_val_summary"], k) for k in ("auc", "auprc", "f1", "precision", "recall", "mcc")],
                 f"{A['test_windows_overlapping_a_training_window']:.1%}"])
    rows.append(["", "Held-out windows", *[pt(A["test"], k) for k in ("auc", "auprc", "f1", "precision", "recall", "mcc")], ""])
labels = {"P1_window_split_smote_before_cv": "P1 window split, SMOTE before CV",
          "P2_window_split_smote_in_fold": "P2 window split, SMOTE inside folds",
          "P3_gene_split_smote_in_fold": "P3 gene split, SMOTE inside folds (revised)"}
if B:
    for key, lab in labels.items():
        r = B["protocols"].get(key)
        if not r:
            continue
        rows.append([lab, "5-fold CV", *[ms(r["cv_val_summary"], k) for k in ("auc", "auprc", "f1", "precision", "recall", "mcc")],
                     f"{r['test_windows_overlapping_training']:.1%}"])
        rows.append(["", "Held-out test", *[pt(r["test"], k) for k in ("auc", "auprc", "f1", "precision", "recall", "mcc")], ""])
if rows:
    write("table2_leakage", pd.DataFrame(rows, columns=["Protocol", "Estimate", "AUROC", "AUPRC", "F1", "Precision",
                                                       "Recall", "MCC", "Test windows overlapping a training window"]),
          "Table 2. Effect of the evaluation protocol (P1–P3 use the same data and the submitted architecture)")

# Table 3 - search, Table 4 - hyperparameters
srch = {m: load("search", f"{m}_result.json") for m in ("pso", "random")}
fin = {m: load("final", f"final_evaluation_{m}.json") for m in ("pso", "random", "default")}
rows = []
for m, lab in (("default", "Default CNN (no search)"), ("random", "Random search CNN"), ("pso", "PSO CNN")):
    if not fin[m]:
        continue
    s = fin[m]["test"]["summary_at_0.5"]
    inner = f"{srch[m]['best_inner_val_auprc']:.3f}" if m in srch and srch[m] else "–"
    budget = srch[m]["budget_evaluations"] if m in srch and srch[m] else 0
    rows.append([lab, budget, inner, *[ms(s, k) for k in ("auc", "auprc", "f1", "mcc")]])
if rows:
    write("table3_search", pd.DataFrame(rows, columns=["Model", "Candidates trained", "Best inner-validation AUPRC",
                                                       "Test AUROC", "Test AUPRC", "Test F1", "Test MCC"]),
          "Table 3. Architecture search on development genes; test genes evaluated once (mean ± SD over 5 seeds)")
if srch["pso"]:
    p = srch["pso"]["best_params"]
    rows = [("Convolutional layers", p["n_conv_layers"]), ("Filters", p["filters"]), ("Kernel sizes", p["kernel_sizes"]),
            ("Pool sizes", p["pool_sizes"]), ("Dense units", p["dense_units"]), ("Dropout", p["dropout_rate"]),
            ("Learning rate", p["learning_rate"])]
    if srch["random"]:
        rp = srch["random"]["best_params"]
        rows = [(a, b, c) for (a, b), c in zip(rows, [rp["n_conv_layers"], rp["filters"], rp["kernel_sizes"], rp["pool_sizes"],
                                                     rp["dense_units"], rp["dropout_rate"], rp["learning_rate"]])]
        df = pd.DataFrame(rows, columns=["Hyperparameter", "PSO", "Random search"])
    else:
        df = pd.DataFrame(rows, columns=["Hyperparameter", "PSO"])
    df = df.astype(str)
    write("table4_hyperparameters", df, "Table 4. Selected hyperparameters (search space and budget in Methods)")

# Table 5 - main result, Table 6 - gap
if fe:
    cvs, t5, tv = fe["cv_revised_regime"]["val_summary"], fe["test"]["summary_at_0.5"], fe["test"]["summary_at_val_threshold"]
    thr = [r["validation_chosen_threshold"] for r in fe["test"]["per_seed"]]
    df = pd.DataFrame({"Metric": [NAMES[k] for k in COLS],
                       "Development 5-fold gene-grouped CV": [ms(cvs, k) for k in COLS],
                       "Held-out test genes, threshold 0.5": [ms(t5, k) for k in COLS],
                       f"Held-out test genes, validation threshold ({min(thr):.2f}–{max(thr):.2f})": [ms(tv, k) for k in COLS]})
    write("table5_main_results", df, "Table 5. Exon-CNN-PSO performance (mean ± SD; CV over 5 folds, test over 5 training seeds)",
          "The development CV is the data on which the architecture was selected, so it is optimistic; "
          "the held-out test genes were used once, after all choices were fixed.")
    rows = []
    for regime, lab in (("cv_original_regime", "Original regime (50 epochs, no early stopping, no L2, batch 32)"),
                        ("cv_revised_regime", "Revised regime (early stopping on separate training-fold genes, L2 1e-4, batch 128)")):
        r = fe.get(regime)
        if not r:
            continue
        tr, va = r["train_summary"], r["val_summary"]
        ep = [len(f["history"]["loss"]) for f in r["folds"]]
        rows.append([lab, ms(tr, "auprc"), ms(va, "auprc"), f"{tr['auprc']['mean'] - va['auprc']['mean']:.3f}",
                     ms(tr, "f1"), ms(va, "f1"), f"{tr['f1']['mean'] - va['f1']['mean']:.3f}", f"{np.mean(ep):.1f}"])
    write("table6_generalisation_gap", pd.DataFrame(rows, columns=["Training regime", "Train AUPRC", "Validation AUPRC", "Gap",
                                                                    "Train F1", "Validation F1", "Gap (F1)", "Mean epochs"]),
          "Table 6. Training–validation gap, gene-grouped 5-fold CV on development genes (PSO architecture)",
          "Training metrics are computed on each fold's real fitting windows (synthetic SMOTE windows excluded). "
          "In the revised regime the stopping epoch is chosen on genes split off the training fold; "
          "the validation fold is used only for scoring.")

# Table 7 - imbalance, Table 8 - ablation, Table 9 - baselines
imb, abl, base = load("comparisons", "imbalance.json"), load("comparisons", "ablation.json"), load("comparisons", "baselines.json")
nice = {"none": "None", "class_weight": "Class weights", "focal_loss": "Focal loss", "random_oversampling": "Random oversampling",
        "smote": "SMOTE", "borderline_smote": "Borderline-SMOTE", "adasyn": "ADASYN",
        "baseline_cnn": "Default CNN", "baseline_cnn+smote": "Default CNN + SMOTE", "pso_cnn": "PSO CNN",
        "pso_cnn+smote": "PSO CNN + SMOTE (Exon-CNN-PSO)"}
for data, name, title in ((imb, "table7_imbalance", "Table 7. Imbalance handling (PSO architecture)"),
                          (abl, "table8_ablation", "Table 8. Ablation")):
    if not data:
        continue
    rows = [[nice.get(k, k), *[ms(v["cv_val_summary"], m) for m in ("auprc", "precision", "recall", "f1")],
             *[pt(v["test"], m) for m in ("auprc", "precision", "recall", "f1")]] for k, v in data.items()]
    write(name, pd.DataFrame(rows, columns=["Configuration", "CV AUPRC", "CV Precision", "CV Recall", "CV F1",
                                            "Test AUPRC", "Test Precision", "Test Recall", "Test F1"]),
          title + " – development CV (mean ± SD) and held-out test genes (single model, seed 42)")
if base:
    rows = [[k, v["n_features"], ms(v["cv_val_summary"], "auprc"), ms(v["cv_val_summary"], "f1"),
             *[pt(v["test"], m) for m in ("auc", "auprc", "f1", "mcc")]] for k, v in base.items()]
    if fe:
        cvs, t5 = fe["cv_revised_regime"]["val_summary"], fe["test"]["summary_at_0.5"]
        rows.append(["Exon-CNN-PSO", "–", ms(cvs, "auprc"), ms(cvs, "f1"), *[ms(t5, m) for m in ("auc", "auprc", "f1", "mcc")]])
    write("table9_baselines", pd.DataFrame(rows, columns=["Model", "Features", "CV AUPRC", "CV F1", "Test AUROC", "Test AUPRC",
                                                          "Test F1", "Test MCC"]),
          "Table 9. Comparison with k-mer baselines under identical gene-level splits")
win = load("comparisons", "window_size.json")
if win:
    rows = [[w, v["windows"], f"{v['positive_fraction']:.3f}", ms(v["cv_val_summary"], "auprc"), ms(v["cv_val_summary"], "f1")]
            for w, v in win.items()]
    write("table10_window_size", pd.DataFrame(rows, columns=["Window (bp)", "Windows", "Positive fraction", "CV AUPRC", "CV F1"]),
          "Table 10. Window-size sensitivity (default CNN, development genes only)")
an = load("analyses", "analyses.json")
if an:
    rows = [[r["bin"], r["positive_windows"], "–" if r["recall"] is None else f"{r['recall']:.3f}"]
            for r in an["recall_by_coding_segment_length"]]
    write("table11_exon_length", pd.DataFrame(rows, columns=["Coding segment length", "Test windows", "Recall"]),
          "Table 11. Recall on held-out test genes by length of the coding segment at the window centre (5-seed ensemble)")
    rows = [[r["bin"], r["negative_windows"], "–" if r["specificity"] is None else f"{r['specificity']:.3f}"]
            for r in an["specificity_by_distance_to_coding_boundary"]]
    write("table12_boundary_distance", pd.DataFrame(rows, columns=["Distance to nearest coding boundary", "Test windows", "Specificity"]),
          "Table 12. Specificity on non-coding test windows by distance to the nearest coding boundary")
    f = an["first_layer_filters"]
    rows = [[r["filter"], r["consensus"], r["information_content_bits"], r["boundary_enrichment"], r["hits"]] for r in f["top_by_information"]]
    write("table13_filters", pd.DataFrame(rows, columns=["Filter", "Consensus (n = <50% base)", "Information (bits)",
                                                         "Enrichment at coding boundaries (±3 bp)", "Activations"]),
          "Table 13. Most informative first-layer filters of the final model")

# ---------------- Figures ----------------
if srch["pso"]:
    fig, ax = plt.subplots(figsize=(4.2, 3))
    pso_c = srch["pso"]["best_so_far_curve"]
    n_part = cfg["pso"]["n_particles"]
    ax.plot(np.arange(1, len(pso_c) + 1) * n_part, np.maximum.accumulate(pso_c), "o-", label="PSO", ms=3)
    if srch["random"]:
        rc = srch["random"]["best_so_far_curve"]
        ax.plot(np.arange(1, len(rc) + 1), rc, "-", label="Random search")
    ax.set_xlabel("Candidates trained")
    ax.set_ylabel("Best inner-validation AUPRC")
    ax.legend()
    ax.grid(alpha=.3)
    fig.savefig(os.path.join(FIG, "fig_search_convergence.png"))
    plt.close(fig)

if fe:
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5), sharex="col")
    for col, regime in enumerate(("cv_original_regime", "cv_revised_regime")):
        r = fe.get(regime)
        if not r:
            continue
        h = r["folds"][0]["history"]
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[0, col].plot(ep, h["loss"], label="train")
        axes[0, col].plot(ep, h.get("fold_val_loss", h["val_loss"]), label="validation fold (held-out genes)")
        axes[1, col].plot(ep, h["auprc"], label="train")
        axes[1, col].plot(ep, h.get("fold_val_auprc", h["val_auprc"]), label="validation fold (held-out genes)")
        axes[0, col].set_title("Original regime" if col == 0 else "Revised regime (early stopping, L2)")
        axes[1, col].set_xlabel("Epoch")
        if regime == "cv_revised_regime":
            for a_ in axes[:, col]:
                a_.axvline(h["best_epoch"], ls="--", c="grey", lw=.8)
    axes[0, 0].set_ylabel("Loss")
    axes[1, 0].set_ylabel("AUPRC")
    axes[0, 0].legend()
    for a_ in axes.ravel():
        a_.grid(alpha=.3)
    fig.suptitle("Fold 1 learning curves (train windows are SMOTE-balanced; validation genes are not)")
    fig.savefig(os.path.join(FIG, "fig_learning_curves.png"))
    plt.close(fig)

    probs_path = os.path.join(RESULTS, "final", "test_probs_per_seed.npy")
    if os.path.exists(probs_path):
        from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
        ds = build_dataset(cfg)
        yt = ds["y"][ds["test_idx"]]
        probs = np.load(probs_path)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        fig.subplots_adjust(wspace=0.4)
        for i, pr in enumerate(probs):
            fpr, tpr, _ = roc_curve(yt, pr)
            prec, rec, _ = precision_recall_curve(yt, pr)
            axes[0].plot(fpr, tpr, lw=.8, alpha=.7, label=f"seed {i + 1}")
            axes[1].plot(rec, prec, lw=.8, alpha=.7)
        axes[0].plot([0, 1], [0, 1], "k:", lw=.6)
        axes[1].axhline(yt.mean(), c="k", ls=":", lw=.6)
        axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, held-out test genes")
        axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall, held-out test genes")
        axes[0].legend(fontsize=7)
        cm = confusion_matrix(yt, (probs.mean(0) >= .5).astype(int))
        axes[2].imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            axes[2].text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        axes[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["non-coding", "coding"], yticklabels=["non-coding", "coding"],
                    xlabel="Predicted", ylabel="True", title="Confusion matrix (5-seed ensemble, 0.5)")
        for a_ in axes[:2]:
            a_.grid(alpha=.3)
        fig.savefig(os.path.join(FIG, "fig_test_roc_pr_confusion.png"))
        plt.close(fig)
        pd.DataFrame(cm, index=["true_noncoding", "true_coding"], columns=["pred_noncoding", "pred_coding"]).to_csv(
            os.path.join(TAB, "test_confusion_matrix_ensemble.csv"))

if A or B:
    fig, ax = plt.subplots(figsize=(6.5, 3))
    labs, cvv, tst = [], [], []
    if A:
        labs.append("Original\n(re-run)")
        cvv.append(A["cv_val_summary"]["f1"]["mean"])
        tst.append(A["test"]["f1"])
    if B:
        for key, lab in (("P1_window_split_smote_before_cv", "P1"), ("P2_window_split_smote_in_fold", "P2"),
                         ("P3_gene_split_smote_in_fold", "P3 (revised)")):
            if key in B["protocols"]:
                labs.append(lab)
                cvv.append(B["protocols"][key]["cv_val_summary"]["f1"]["mean"])
                tst.append(B["protocols"][key]["test"]["f1"])
    x = np.arange(len(labs))
    ax.bar(x - .2, cvv, .4, label="Cross-validation estimate")
    ax.bar(x + .2, tst, .4, label="Held-out test")
    ax.set_xticks(x, labs)
    ax.set_ylabel("F1 (coding class)")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    fig.savefig(os.path.join(FIG, "fig_leakage_protocols.png"))
    plt.close(fig)

if an:
    fig, ax = plt.subplots(figsize=(4.2, 3))
    rr = [r for r in an["recall_by_coding_segment_length"] if r["recall"] is not None]
    ax.bar([r["bin"].replace(" (micro-exon)", "\n(micro)") for r in rr], [r["recall"] for r in rr])
    for i, r in enumerate(rr):
        ax.text(i, r["recall"] + .02, f"n={r['positive_windows']}", ha="center", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_xlabel("Coding segment length")
    ax.grid(axis="y", alpha=.3)
    fig.savefig(os.path.join(FIG, "fig_recall_by_exon_length.png"))
    plt.close(fig)
print("report done")
