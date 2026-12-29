"""Detection d'anomalies non supervisee et profilage (Isolation Forest & K-Means).

Lit uniquement data/processed/journal_features.csv (sans jamais consulter
synthetic_eval_labels.csv) et produit :
  1. models/anomaly_pipeline.joblib             : scaler + modeles entraines
  2. data/processed/journal_anomaly_scores.csv  : scores par Entry_ID
  3. reports/anomaly_detection_summary.md       : synthese analytique (sans labels)

Avertissement : un score eleve signale une atypie statistique meritant une
revue humaine d'audit ; il ne constitue jamais une preuve d'erreur ou de fraude.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURES_FILE,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.feature_engineering import MODEL_FEATURE_COLUMNS

FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {"Scenario_Label", "Is_Injected_Flag"}
)

ANOMALY_SCORES_FILE: Path = PROCESSED_DATA_DIR / "journal_anomaly_scores.csv"
MODEL_ARTIFACT_FILE: Path = MODELS_DIR / "anomaly_pipeline.joblib"
ANOMALY_REPORT_FILE: Path = REPORTS_DIR / "anomaly_detection_summary.md"

# Budget de revue a priori (5% les plus atypiques) — independant du taux injecte
DEFAULT_CONTAMINATION: float = 0.05
N_ESTIMATORS: int = 300
K_CANDIDATES: tuple[int, ...] = (3, 4, 5, 6, 7, 8)

STRING_COLUMNS: dict[str, str] = {
    "Entry_ID": "str",
    "Posting_Date": "str",
    "Document_Date": "str",
    "Entry_Time": "str",
    "Fiscal_Period": "str",
    "Journal_Code": "str",
    "User_ID": "str",
    "Counterparty_ID": "str",
    "Description": "str",
    "Account_Pair_Signature": "str",
}


def load_features_matrix(path: Path = FEATURES_FILE) -> pd.DataFrame:
    """Charge la table des features en verifiant l'absence de fuite de labels."""
    if not path.exists():
        raise FileNotFoundError(
            f"Matrice introuvable : {path}. Executez d'abord src.feature_engineering."
        )
    df = pd.read_csv(path, dtype=STRING_COLUMNS, keep_default_na=False, encoding="utf-8")

    leakage_cols = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leakage_cols:
        raise ValueError(
            f"Fuite de labels interdite detectee dans journal_features : {leakage_cols}"
        )

    missing = [col for col in MODEL_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Features manquantes pour le modele : {missing}")

    return df


def _minmax_0_100(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Normalise un vecteur numerique sur l'echelle [0, 100]."""
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    denom = vmax - vmin
    if denom <= 1e-12:
        return np.zeros_like(values, dtype="float64"), vmin, vmax
    return ((values - vmin) / denom) * 100.0, vmin, vmax


def _format_top_z_drivers(
    x_scaled: np.ndarray, feature_names: tuple[str, ...], top_k: int = 3
) -> list[str]:
    """Retourne les top_k variables les plus ecartees de la moyenne (z-score)."""
    drivers: list[str] = []
    for row in x_scaled:
        top_idx = np.argsort(np.abs(row))[::-1][:top_k]
        parts = [f"{feature_names[idx]} (z={row[idx]:+.1f})" for idx in top_idx]
        drivers.append(", ".join(parts))
    return drivers


def fit_isolation_forest(
    x_scaled: np.ndarray,
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = N_ESTIMATORS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Entraine Isolation Forest et calcule les scores d'anomalie continus."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_scaled)

    # Dans scikit-learn, decision_function < 0 => plus atypique
    decision_scores = model.decision_function(x_scaled)
    predictions = model.predict(x_scaled)  # -1 = anomalie, 1 = normal

    raw_risk = -decision_scores
    iso_score_0_100, risk_min, risk_max = _minmax_0_100(raw_risk)

    return {
        "model": model,
        "decision_scores": decision_scores,
        "iso_score_0_100": np.round(iso_score_0_100, 2),
        "is_anomaly": (predictions == -1).astype("int64"),
        "risk_min": risk_min,
        "risk_max": risk_max,
    }


def fit_kmeans_profiling(
    x_scaled: np.ndarray,
    k_candidates: tuple[int, ...] = K_CANDIDATES,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Teste plusieurs valeurs de k et retient le meilleur Silhouette Score."""
    evaluation_rows: list[dict[str, Any]] = []
    best_model: KMeans | None = None
    best_labels: np.ndarray | None = None
    best_score: float = -1.0
    best_k: int = k_candidates[0]

    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(x_scaled)
        n_unique = len(np.unique(labels))
        sil = float(silhouette_score(x_scaled, labels)) if n_unique >= 2 else -1.0

        evaluation_rows.append(
            {
                "k": int(k),
                "silhouette": round(sil, 4),
                "inertia": round(float(km.inertia_), 2),
            }
        )
        if sil > best_score:
            best_score = sil
            best_model = km
            best_labels = labels
            best_k = int(k)

    assert best_model is not None and best_labels is not None
    centroids = best_model.cluster_centers_[best_labels]
    distances = np.linalg.norm(x_scaled - centroids, axis=1)
    dist_score_0_100, dist_min, dist_max = _minmax_0_100(distances)

    return {
        "model": best_model,
        "best_k": best_k,
        "best_silhouette": best_score,
        "evaluation": evaluation_rows,
        "labels": best_labels.astype("int64"),
        "distances": np.round(distances, 4),
        "dist_score_0_100": np.round(dist_score_0_100, 2),
        "dist_min": dist_min,
        "dist_max": dist_max,
    }


def build_cluster_profiles(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Construit une fiche descriptive metier pour chaque cluster K-Means."""
    total_entries = len(scored_df)
    rows: list[dict[str, Any]] = []
    for cid, grp in scored_df.groupby("cluster_id", sort=True):
        dominant_journal = str(grp["Journal_Code"].mode().iloc[0])
        rows.append(
            {
                "cluster_id": int(cid),
                "n_entries": int(len(grp)),
                "share_pct": round(len(grp) / total_entries * 100.0, 2),
                "dominant_journal": dominant_journal,
                "median_amount_mad": round(float(grp["total_amount"].median()), 2),
                "mean_iso_score": round(float(grp["iso_anomaly_score"].mean()), 2),
                "pct_iso_flagged": round(float(grp["iso_is_anomaly"].mean() * 100.0), 1),
                "pct_weekend": round(float(grp["is_weekend"].mean() * 100.0), 1),
                "pct_manual": round(float(grp["is_manual"].mean() * 100.0), 1),
                "pct_direct_bank": round(
                    float(grp["direct_charge_to_bank"].mean() * 100.0), 1
                ),
                "pct_cash_5161": round(
                    float(grp["has_cash_5161_credit"].mean() * 100.0), 1
                ),
                "pct_reversal": round(float(grp["reversal_flag"].mean() * 100.0), 1),
            }
        )
    return pd.DataFrame(rows)


def write_summary_report(
    scored_df: pd.DataFrame,
    cluster_profiles: pd.DataFrame,
    kmeans_res: dict[str, Any],
    output_path: Path = ANOMALY_REPORT_FILE,
) -> None:
    """Genere le rapport de synthese non supervise (Markdown)."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_flagged = int(scored_df["iso_is_anomaly"].sum())
    pct_flagged = n_flagged / len(scored_df) * 100.0
    score_p50 = float(scored_df["iso_anomaly_score"].median())
    score_p95 = float(scored_df["iso_anomaly_score"].quantile(0.95))
    score_max = float(scored_df["iso_anomaly_score"].max())

    top10 = scored_df.sort_values("iso_anomaly_score", ascending=False).head(10)

    lines: list[str] = [
        "# Synthese de detection d'anomalies (non supervise) — Intelligent-Audit-Analytics",
        "",
        f"> **Date d'execution :** {generated_at}  ",
        f"> **Source :** `data/processed/journal_features.csv` ({len(scored_df):,} ecritures, {len(MODEL_FEATURE_COLUMNS)} features)  ",
        "> **Labels d'evaluation :** **non consultes** (aucun Data Leakage)  ",
        "> **Limite :** Les scores mesurent une atypie statistique pour prioriser la revue ; ils ne prouvent ni erreur ni fraude.",
        "",
        "## 1. Isolation Forest",
        "",
        "| Parametre / Resultat | Valeur |",
        "|---|---|",
        f"| Nombre d'arbres (`n_estimators`) | {N_ESTIMATORS} |",
        f"| Seuil a priori (`contamination`) | {DEFAULT_CONTAMINATION:.2f} (budget revue ~5%, independant du jeu synthetique) |",
        f"| Ecritures marquees atypiques (`-1`) | {n_flagged} ({pct_flagged:.2f}%) |",
        f"| Score `0-100` (Mediane / P95 / Max) | {score_p50:.2f} / {score_p95:.2f} / {score_max:.2f} |",
        "",
        "## 2. Selection du nombre de clusters K-Means (Silhouette Score)",
        "",
        "| `k` | Silhouette Score | Inertie | Statut |",
        "|---:|---:|---:|---|",
    ]
    for row in kmeans_res["evaluation"]:
        mark = "Retenu" if row["k"] == kmeans_res["best_k"] else "-"
        lines.append(
            f"| {row['k']} | {row['silhouette']:.4f} | {row['inertia']:,.2f} | {mark} |"
        )

    lines.extend(
        [
            "",
            "## 3. Profils metier des clusters K-Means",
            "",
            "> Note : un petit cluster regroupant uniquement des ecritures inhabituelles peut avoir une distance au centroide faible. La taille du cluster (`share_pct`) doit toujours etre analysee avec le score `Isolation Forest`.",
            "",
            "| Cluster | Effectif | Part (%) | Journal dom. | Mediane (MAD) | Score ISO moy. | % ISO=-1 | % WE | % Manuel | % Chg->BQ | % Caisse | % Ext. |",
            "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in cluster_profiles.iterrows():
        lines.append(
            f"| {int(row['cluster_id'])} | {int(row['n_entries'])} | {row['share_pct']:.2f} | "
            f"`{row['dominant_journal']}` | {row['median_amount_mad']:,.2f} | "
            f"{row['mean_iso_score']:.2f} | {row['pct_iso_flagged']:.1f}% | "
            f"{row['pct_weekend']:.1f}% | {row['pct_manual']:.1f}% | "
            f"{row['pct_direct_bank']:.1f}% | {row['pct_cash_5161']:.1f}% | "
            f"{row['pct_reversal']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 10 ecritures les plus atypiques (Isolation Forest)",
            "",
            "| Entry_ID | Date | Journal | Montant (MAD) | Score ISO | Cluster | Top ecarts statistiques (z-score) |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for _, row in top10.iterrows():
        lines.append(
            f"| `{row['Entry_ID']}` | {row['Posting_Date']} | `{row['Journal_Code']}` | "
            f"{float(row['total_amount']):,.2f} | {float(row['iso_anomaly_score']):.2f} | "
            f"{int(row['cluster_id'])} | {row['top_z_drivers']} |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    features_df = load_features_matrix(FEATURES_FILE)
    feature_cols = list(MODEL_FEATURE_COLUMNS)
    x_raw = features_df.loc[:, feature_cols].to_numpy(dtype="float64")

    if not np.isfinite(x_raw).all():
        raise ValueError("La matrice des features contient des NaN ou valeurs infinies.")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    iso_res = fit_isolation_forest(x_scaled)
    km_res = fit_kmeans_profiling(x_scaled)

    scored_df = features_df.copy()
    scored_df["iso_decision_score"] = np.round(iso_res["decision_scores"], 6)
    scored_df["iso_anomaly_score"] = iso_res["iso_score_0_100"]
    scored_df["iso_is_anomaly"] = iso_res["is_anomaly"]
    scored_df["cluster_id"] = km_res["labels"]
    scored_df["cluster_distance"] = km_res["distances"]
    scored_df["cluster_dist_score"] = km_res["dist_score_0_100"]

    cluster_counts = scored_df["cluster_id"].value_counts()
    scored_df["cluster_size"] = scored_df["cluster_id"].map(cluster_counts).astype("int64")
    scored_df["cluster_share_pct"] = (
        scored_df["cluster_size"] / len(scored_df) * 100.0
    ).round(2)
    scored_df["top_z_drivers"] = _format_top_z_drivers(
        x_scaled, MODEL_FEATURE_COLUMNS, top_k=3
    )

    cluster_profiles = build_cluster_profiles(scored_df)

    # Sauvegarde des artefacts et sorties
    ANOMALY_SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(ANOMALY_SCORES_FILE, index=False, encoding="utf-8")

    MODEL_ARTIFACT_FILE.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "scaler": scaler,
        "isolation_forest": iso_res["model"],
        "kmeans": km_res["model"],
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "contamination": DEFAULT_CONTAMINATION,
        "best_k": km_res["best_k"],
        "best_silhouette": km_res["best_silhouette"],
        "iso_risk_min": iso_res["risk_min"],
        "iso_risk_max": iso_res["risk_max"],
        "cluster_dist_min": km_res["dist_min"],
        "cluster_dist_max": km_res["dist_max"],
    }
    joblib.dump(artifact, MODEL_ARTIFACT_FILE)

    write_summary_report(scored_df, cluster_profiles, km_res, ANOMALY_REPORT_FILE)

    print("Detection d'anomalies et clustering termines :")
    print(f"  - Ecritures scorees     : {len(scored_df):,}")
    print(f"  - Isolation Forest (-1) : {int(scored_df['iso_is_anomaly'].sum())} (contamination={DEFAULT_CONTAMINATION:.2f})")
    print(f"  - Meilleur K-Means (k)  : {km_res['best_k']} (Silhouette={km_res['best_silhouette']:.4f})")
    print(f"  - Modele sauvegarde     : {MODEL_ARTIFACT_FILE}")
    print(f"  - Scores sauvegardes    : {ANOMALY_SCORES_FILE}")
    print(f"  - Rapport de synthese   : {ANOMALY_REPORT_FILE}")
    print("\nProfil des clusters :")
    print(
        cluster_profiles[
            [
                "cluster_id",
                "n_entries",
                "share_pct",
                "dominant_journal",
                "median_amount_mad",
                "mean_iso_score",
                "pct_iso_flagged",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()