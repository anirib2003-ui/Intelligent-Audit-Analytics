"""Evaluation finale hors ligne du pipeline Intelligent-Audit-Analytics.

Ce script est le SEUL module autorise a lire data/raw/synthetic_eval_labels.csv.
Il compare objectivement :
  - Isolation Forest seul (non supervise pur)
  - Regles de controle interne seules (score >= 20 pts)
  - Systeme hybride (Risk Score >= 70, >= 50, >= 35)

Sorties :
  - reports/evaluation_report.md
  - reports/figures/01_risk_score_distribution.png
  - reports/figures/02_scenario_recall_comparison.png
  - reports/figures/03_ranking_curves_and_cm.png

Avertissement : ces metriques mesurent la sensibilite sur des scenarios
synthetiques injectes et ne representent pas une performance reelle de
detection de fraude en entreprise.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Generation de graphiques sans fenetre GUI sous Windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import EVAL_LABELS_FILE, REPORTS_DIR, SCORED_ENTRIES_FILE

FIGURES_DIR: Path = REPORTS_DIR / "figures"
EVAL_REPORT_FILE: Path = REPORTS_DIR / "evaluation_report.md"

REVIEW_BUDGETS_K: tuple[int, ...] = (30, 50, 75, 90, 100, 120)
RULES_ONLY_THRESHOLD: float = 20.0  # Au moins une regle forte de controle


def load_evaluation_frame(
    scores_path: Path = SCORED_ENTRIES_FILE,
    labels_path: Path = EVAL_LABELS_FILE,
) -> pd.DataFrame:
    """Charge et fusionne en 1-to-1 les scores finaux et les labels separes."""
    if not scores_path.exists():
        raise FileNotFoundError(
            f"Scores introuvables : {scores_path}. Executez src.risk_scoring."
        )
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels introuvables : {labels_path}. Executez src.generate_data."
        )

    scores_df = pd.read_csv(
        scores_path,
        dtype={
            "Entry_ID": "str",
            "Posting_Date": "str",
            "Journal_Code": "str",
            "User_ID": "str",
            "Account_Pair_Signature": "str",
            "risk_level": "str",
            "reason_codes": "str",
        },
        keep_default_na=False,
        encoding="utf-8",
    )
    labels_df = pd.read_csv(
        labels_path,
        dtype={"Entry_ID": "str", "Scenario_Label": "str"},
        encoding="utf-8",
    )
    labels_df["Is_Injected_Flag"] = pd.to_numeric(
        labels_df["Is_Injected_Flag"]
    ).astype("int64")

    if scores_df["Entry_ID"].duplicated().any():
        raise ValueError("Doublons d'Entry_ID dans audit_risk_scores.csv.")
    if labels_df["Entry_ID"].duplicated().any():
        raise ValueError("Doublons d'Entry_ID dans synthetic_eval_labels.csv.")
    if set(scores_df["Entry_ID"]) != set(labels_df["Entry_ID"]):
        raise ValueError("Desalignement d'Entry_ID entre scores et labels.")

    return scores_df.merge(labels_df, on="Entry_ID", how="inner", validate="one_to_one")


def _binary_metrics(
    name: str, y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Calcule la matrice de confusion et les metriques binaires."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "system": name,
        "flagged": int(y_pred.sum()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def compute_ranking_metrics(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare ROC-AUC, PR-AUC et Precision/Recall@K entre scores continus."""
    y_true = df["Is_Injected_Flag"].to_numpy(dtype="int64")
    total_pos = int(y_true.sum())

    scorers = (
        ("Isolation Forest (iso_anomaly_score)", "iso_anomaly_score"),
        ("Regles brutes (rule_score_raw)", "rule_score_raw"),
        ("Hybride (risk_score)", "risk_score"),
    )

    auc_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []

    for label, col in scorers:
        scores = df[col].to_numpy(dtype="float64")
        auc_rows.append(
            {
                "scorer": label,
                "roc_auc": float(roc_auc_score(y_true, scores)),
                "pr_auc": float(average_precision_score(y_true, scores)),
            }
        )

        ordered = df.sort_values(
            by=[col, "total_amount", "Entry_ID"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        ordered_y = ordered["Is_Injected_Flag"].to_numpy(dtype="int64")
        for k in REVIEW_BUDGETS_K:
            hits = int(ordered_y[:k].sum())
            topk_rows.append(
                {
                    "scorer": label,
                    "k": k,
                    "hits": hits,
                    "precision_at_k": hits / k,
                    "recall_at_k": hits / total_pos if total_pos > 0 else 0.0,
                }
            )

    return auc_rows, topk_rows


def compute_scenario_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule le taux de capture par scenario injecte."""
    scenarios = sorted(s for s in df["Scenario_Label"].unique() if s != "NORMAL")
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        sub = df.loc[df["Scenario_Label"] == scenario]
        rows.append(
            {
                "scenario": scenario,
                "n_entries": int(len(sub)),
                "mean_iso": float(sub["iso_anomaly_score"].mean()),
                "mean_risk": float(sub["risk_score"].mean()),
                "recall_iso": float(sub["iso_is_anomaly"].mean() * 100.0),
                "recall_rules20": float((sub["rule_component"] >= RULES_ONLY_THRESHOLD).mean() * 100.0),
                "recall_hyb50": float((sub["risk_score"] >= 50.0).mean() * 100.0),
                "recall_hyb35": float((sub["risk_score"] >= 35.0).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def compute_benford_diagnostic(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Compare la distribution observee du 1er chiffre a la loi de Benford."""
    digits = np.arange(1, 10)
    benford_probs = np.log10(1.0 + 1.0 / digits)
    valid = df.loc[df["first_digit"].between(1, 9), "first_digit"]
    counts = valid.value_counts().reindex(digits, fill_value=0)
    obs_probs = (counts / len(valid)).to_numpy(dtype="float64")
    abs_diff = np.abs(obs_probs - benford_probs)
    mad = float(np.mean(abs_diff))

    table = pd.DataFrame(
        {
            "digit": digits,
            "count": counts.to_numpy(dtype="int64"),
            "observed_pct": np.round(obs_probs * 100.0, 2),
            "benford_pct": np.round(benford_probs * 100.0, 2),
            "abs_diff_pp": np.round(abs_diff * 100.0, 2),
        }
    )
    return table, mad


def save_figures(
    df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    cm_hyb50: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Genere 3 figures analytiques propres pour le rapport et GitHub."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Distribution du Risk Score (Normal vs Scenarios injectes)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    normal_scores = df.loc[df["Is_Injected_Flag"] == 0, "risk_score"]
    injected_scores = df.loc[df["Is_Injected_Flag"] == 1, "risk_score"]

    bins = np.linspace(0, 100, 31)
    ax.hist(normal_scores, bins=bins, alpha=0.65, color="#4C78A8", label=f"NORMAL (n={len(normal_scores)})")
    ax.hist(injected_scores, bins=bins, alpha=0.75, color="#E45756", label=f"Scenarios injectes (n={len(injected_scores)})")
    for thresh, color, txt in ((35, "#F58518", "MODERE (35)"), (50, "#D62728", "ELEVE (50)"), (70, "#7F0000", "CRITIQUE (70)")):
        ax.axvline(thresh, color=color, linestyle="--", linewidth=1.4, label=f"Seuil {txt}")

    ax.set_title("Distribution du Risk Score hybride (NORMAL vs Scenarios injectes)")
    ax.set_xlabel("Risk Score (0 - 100)")
    ax.set_ylabel("Nombre d'ecritures")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_risk_score_distribution.png")
    plt.close(fig)

    # 2. Taux de capture (Recall %) par scenario injecte
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ordered = scenario_df.sort_values("recall_hyb50", ascending=True)
    y_pos = np.arange(len(ordered))
    h = 0.26

    ax.barh(y_pos - h, ordered["recall_iso"], height=h, color="#72B7B2", label="Isolation Forest seul (-1)")
    ax.barh(y_pos, ordered["recall_hyb50"], height=h, color="#4C78A8", label="Hybride >= 50 (ELEVE + CRITIQUE)")
    ax.barh(y_pos + h, ordered["recall_hyb35"], height=h, color="#F58518", label="Hybride >= 35 (+ MODERE)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered["scenario"], fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Recall / Taux de detection (%)")
    ax.set_title("Comparaison du taux de capture par scenario synthetique")
    for idx, row in enumerate(ordered.itertuples(index=False)):
        ax.text(row.recall_iso + 1.2, idx - h, f"{row.recall_iso:.0f}%", va="center", fontsize=7.5)
        ax.text(row.recall_hyb50 + 1.2, idx, f"{row.recall_hyb50:.0f}%", va="center", fontsize=7.5)
        ax.text(row.recall_hyb35 + 1.2, idx + h, f"{row.recall_hyb35:.0f}%", va="center", fontsize=7.5)

    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_scenario_recall_comparison.png")
    plt.close(fig)

    # 3. Courbes Precision-Recall + Matrice de confusion Hybride >= 50
    y_true = df["Is_Injected_Flag"].to_numpy(dtype="int64")
    fig, (ax_pr, ax_cm) = plt.subplots(1, 2, figsize=(11, 4.6))

    for col, label, color in (
        ("iso_anomaly_score", "Isolation Forest", "#72B7B2"),
        ("rule_score_raw", "Regles brutes", "#F58518"),
        ("risk_score", "Hybride (ML + Regles)", "#4C78A8"),
    ):
        scores = df[col].to_numpy(dtype="float64")
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax_pr.plot(rec, prec, color=color, linewidth=2.0, label=f"{label} (PR-AUC={ap:.3f})")

    baseline = float(y_true.mean())
    ax_pr.axhline(baseline, color="#888888", linestyle=":", linewidth=1.2, label=f"Baseline ({baseline:.3f})")
    ax_pr.set_title("Courbe Precision-Recall (classe desequilibree)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.legend(loc="lower left", fontsize=8)

    mat = np.array(
        [[cm_hyb50["tn"], cm_hyb50["fp"]], [cm_hyb50["fn"], cm_hyb50["tp"]]],
        dtype="int64",
    )
    ax_cm.imshow(mat, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Predit NORMAL", "Predit A revoir"])
    ax_cm.set_yticklabels(["Reel NORMAL", "Reel Injecte"])
    ax_cm.set_title("Matrice de confusion — Hybride >= 50")
    for r in range(2):
        for c in range(2):
            val = int(mat[r, c])
            txt_color = "white" if val > mat.max() * 0.55 else "#1f2937"
            ax_cm.text(c, r, f"{val:,}", ha="center", va="center", color=txt_color, fontsize=12, fontweight="bold")
    ax_cm.grid(False)

    fig.tight_layout()
    fig.savefig(figures_dir / "03_ranking_curves_and_cm.png")
    plt.close(fig)


def write_evaluation_report(
    df: pd.DataFrame,
    binary_results: list[dict[str, Any]],
    auc_rows: list[dict[str, Any]],
    topk_rows: list[dict[str, Any]],
    scenario_df: pd.DataFrame,
    benford_df: pd.DataFrame,
    benford_mad: float,
    output_path: Path = EVAL_REPORT_FILE,
) -> None:
    """Redige le rapport d'evaluation final en Markdown."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_total = len(df)
    n_pos = int(df["Is_Injected_Flag"].sum())

    fp_hyb50 = df.loc[
        (df["Is_Injected_Flag"] == 0) & (df["risk_score"] >= 50.0)
    ].sort_values("risk_score", ascending=False)
    fn_hyb50 = df.loc[
        (df["Is_Injected_Flag"] == 1) & (df["risk_score"] < 50.0)
    ].sort_values("risk_score", ascending=False)

    lines: list[str] = [
        "# Rapport d'evaluation finale — Intelligent-Audit-Analytics",
        "",
        f"> **Date d'execution :** {generated_at}  ",
        f"> **Population evaluee :** {n_total:,} ecritures ({n_pos} scenarios injectes = {n_pos / n_total * 100:.2f}%)  ",
        "> **Isolation stricte :** `synthetic_eval_labels.csv` a ete charge uniquement ici, apres la generation des scores.",
        "",
        "> **Avertissement methodologique important (Synthetic Rule-Learning Bias) :** les metriques ci-dessous mesurent uniquement la sensibilite face a des anomalies **synthetiques injectees**. Certaines regles metier de controle interne partagent des definitions proches des scenarios simules (week-end, charge directe banque, delai piece). Ces scores ne constituent **pas** une estimation de performance reelle sur fraude comptable en entreprise.",
        "",
        "## 1. Comparaison des detecteurs (seuils binaires)",
        "",
        "| Systeme | Signales | TP | FP | FN | TN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in binary_results:
        lines.append(
            f"| {r['system']} | {r['flagged']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
            f"{r['precision'] * 100:.1f}% | {r['recall'] * 100:.1f}% | {r['f1'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Qualite du classement (metriques independantes du seuil)",
            "",
            "| Score continu | ROC-AUC | PR-AUC |",
            "|---|---:|---:|",
        ]
    )
    for row in auc_rows:
        lines.append(f"| {row['scorer']} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} |")

    lines.extend(
        [
            "",
            "### Capture selon le budget de revue (`Recall@K` / `Precision@K`)",
            "",
            "| Score continu | K | Vrais positifs | Precision@K | Recall@K |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in topk_rows:
        lines.append(
            f"| {row['scorer']} | {row['k']} | {row['hits']} | "
            f"{row['precision_at_k'] * 100:.1f}% | {row['recall_at_k'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Taux de capture par scenario synthetique",
            "",
            "| Scenario | n | Score ISO moy. | Risk Score moy. | ISO seul (-1) | Regles >= 20 | Hybride >= 50 | Hybride >= 35 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in scenario_df.iterrows():
        lines.append(
            f"| `{row['scenario']}` | {int(row['n_entries'])} | {row['mean_iso']:.2f} | "
            f"{row['mean_risk']:.2f} | {row['recall_iso']:.1f}% | {row['recall_rules20']:.1f}% | "
            f"{row['recall_hyb50']:.1f}% | {row['recall_hyb35']:.1f}% |"
        )

    lines.extend(
        [
            "",
            f"## 4. Analyse des Faux Positifs (`NORMAL` avec `risk_score >= 50`, total = {len(fp_hyb50)})",
            "",
        ]
    )
    if fp_hyb50.empty:
        lines.append("- Aucun faux positif au seuil `>= 50`.")
    else:
        lines.extend(
            [
                "| Entry_ID | Journal | Montant (MAD) | Score | Reason Codes |",
                "|---|---|---:|---:|---|",
            ]
        )
        for _, row in fp_hyb50.head(10).iterrows():
            lines.append(
                f"| `{row['Entry_ID']}` | `{row['Journal_Code']}` | {float(row['total_amount']):,.2f} | "
                f"{float(row['risk_score']):.2f} | {row['reason_codes']} |"
            )

    lines.extend(
        [
            "",
            f"## 5. Analyse des Faux Negatifs (scenarios injectes avec `risk_score < 50`, total = {len(fn_hyb50)})",
            "",
        ]
    )
    if fn_hyb50.empty:
        lines.append("- Aucun faux negatif au seuil `>= 50`.")
    else:
        lines.extend(
            [
                "| Entry_ID | Scenario | Journal | Montant (MAD) | Score | Reason Codes |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        for _, row in fn_hyb50.head(12).iterrows():
            lines.append(
                f"| `{row['Entry_ID']}` | `{row['Scenario_Label']}` | `{row['Journal_Code']}` | "
                f"{float(row['total_amount']):,.2f} | {float(row['risk_score']):.2f} | {row['reason_codes']} |"
            )

    lines.extend(
        [
            "",
            "## 6. Diagnostic exploratoire : loi de Benford (1er chiffre significatif)",
            "",
            f"> Ecart absolu moyen (MAD) observe vs theorique : **{benford_mad * 100:.2f} points de %**.  ",
            "> Note : sur un jeu synthetique genere par lois log-normales bornees et montants fixes, cet indicateur reste strictement descriptif.",
            "",
            "| Chiffre | Effectif | Observe (%) | Benford (%) | Ecart absolu (pp) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in benford_df.iterrows():
        lines.append(
            f"| {int(row['digit'])} | {int(row['count'])} | {row['observed_pct']:.2f}% | "
            f"{row['benford_pct']:.2f}% | {row['abs_diff_pp']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 7. Figures generees",
            "",
            "- `reports/figures/01_risk_score_distribution.png`",
            "- `reports/figures/02_scenario_recall_comparison.png`",
            "- `reports/figures/03_ranking_curves_and_cm.png`",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = load_evaluation_frame()
    y_true = df["Is_Injected_Flag"].to_numpy(dtype="int64")

    binary_results = [
        _binary_metrics("Isolation Forest seul (-1)", y_true, df["iso_is_anomaly"].to_numpy(dtype="int64")),
        _binary_metrics(f"Regles seules (>= {RULES_ONLY_THRESHOLD:.0f} pts)", y_true, (df["rule_component"] >= RULES_ONLY_THRESHOLD).to_numpy(dtype="int64")),
        _binary_metrics("Hybride CRITIQUE (>= 70)", y_true, (df["risk_score"] >= 70.0).to_numpy(dtype="int64")),
        _binary_metrics("Hybride ELEVE+CRITIQUE (>= 50)", y_true, (df["risk_score"] >= 50.0).to_numpy(dtype="int64")),
        _binary_metrics("Hybride MODERE+ (>= 35)", y_true, (df["risk_score"] >= 35.0).to_numpy(dtype="int64")),
    ]

    auc_rows, topk_rows = compute_ranking_metrics(df)
    scenario_df = compute_scenario_breakdown(df)
    benford_df, benford_mad = compute_benford_diagnostic(df)

    cm_hyb50 = binary_results[3]
    save_figures(df, scenario_df, cm_hyb50, FIGURES_DIR)
    write_evaluation_report(
        df, binary_results, auc_rows, topk_rows, scenario_df, benford_df, benford_mad, EVAL_REPORT_FILE
    )

    print("Evaluation finale terminee :")
    print("\n--- Comparaison binaire ---")
    print(pd.DataFrame(binary_results).to_string(index=False))
    print("\n--- ROC-AUC / PR-AUC ---")
    print(pd.DataFrame(auc_rows).to_string(index=False))
    print("\n--- Recall par scenario (%) ---")
    print(scenario_df.to_string(index=False))
    print(f"\nBenford MAD (descriptif) : {benford_mad * 100:.2f} pp")
    print(f"Rapport : {EVAL_REPORT_FILE}")
    print(f"Figures : {FIGURES_DIR}")


if __name__ == "__main__":
    main()