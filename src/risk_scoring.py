"""Systeme hybride et explicable de scoring de priorite d'audit (Risk Scoring).

Combine :
  1. Un signal statistique non supervise (Isolation Forest, 45% max)
  2. Des regles explicites de controle interne (55% max, plafonne)

Entree  : data/processed/journal_anomaly_scores.csv (sans labels d'evaluation)
Sorties :
  1. data/processed/audit_risk_scores.csv  : file de priorisation par Entry_ID
  2. reports/audit_priority_queue.md       : rapport operationnel pour l'auditeur

Avertissement : le score sert uniquement a prioriser les verifications humaines.
Il ne constitue jamais un constat de fraude, d'irregulaire ou d'erreur.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, SCORED_ENTRIES_FILE

ANOMALY_SCORES_FILE: Path = PROCESSED_DATA_DIR / "journal_anomaly_scores.csv"
PRIORITY_REPORT_FILE: Path = REPORTS_DIR / "audit_priority_queue.md"

FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {"Scenario_Label", "Is_Injected_Flag"}
)

# Ponderation hybride (total max = 45 + 55 = 100 points)
ML_WEIGHT: float = 0.45
MAX_RULE_POINTS: float = 55.0

# Parametres metier explicites et configurables (references pedagogiques)
CASH_POLICY_THRESHOLD_MAD: float = 10_000.0  # Seuil interne pedagogique parametrable
BACKDATED_LAG_DAYS_THRESHOLD: int = 30
ROUND_AMOUNT_QUANTILE: float = 0.90  # Calcule dynamiquement sur le journal
ZSCORE_OUTLIER_THRESHOLD: float = 2.0
RARE_PAIR_FREQ_THRESHOLD: float = 0.02
LOW_FREQ_USER_THRESHOLD: float = 0.05

# Seuils des niveaux de priorite de revue
CRITICAL_THRESHOLD: float = 70.0
HIGH_THRESHOLD: float = 50.0
MODERATE_THRESHOLD: float = 35.0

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
    "top_z_drivers": "str",
}

RULE_LABELS: dict[str, str] = {
    "DIRECT_CHARGE_TO_BANK": "Charge (classe 6) reglee directement par banque (5141) sans compte fournisseur (4411)",
    "WEEKEND_POSTING": "Ecriture comptabilisee un week-end",
    "HIGH_CASH_DISBURSEMENT": f"Decaissement en especes (5161) >= seuil interne pedagogique ({CASH_POLICY_THRESHOLD_MAD:,.0f} MAD)",
    "BACKDATED_ENTRY": f"Delai piece-saisie > {BACKDATED_LAG_DAYS_THRESHOLD} jours",
    "MANUAL_REVERSAL": "Extourne / annulation saisie manuellement",
    "ROUND_HIGH_AMOUNT": "Montant rond (multiple de 1 000 MAD) dans le decile superieur (P90)",
    "OFF_HOURS_POSTING": "Saisie effectuee hors horaires habituels de bureau",
    "MONTH_END_MANUAL_OD": "Operation diverse (OD) manuelle en fin de periode (>= jour 26)",
    "HIGH_AMOUNT_OUTLIER": f"Montant atypique dans son journal (z-score >= {ZSCORE_OUTLIER_THRESHOLD:.1f})",
    "RARE_ACCOUNT_PATTERN": f"Schema comptable rare (< {RARE_PAIR_FREQ_THRESHOLD * 100:.0f}% des ecritures)",
    "LOW_FREQ_USER": f"Utilisateur peu frequent (< {LOW_FREQ_USER_THRESHOLD * 100:.0f}% des ecritures)",
}

AUDIT_ACTIONS: dict[str, str] = {
    "CRITIQUE": "Revue prioritaire immediate : verifier piece justificative, approbation et trace de paiement.",
    "ELEVE": "Revue ciblee : controler le respect de la procedure interne et la justification de l'atypie.",
    "MODERE": "Verification contextuelle sur echantillon selon le budget d'audit.",
    "FAIBLE": "Suivi standard (aucune priorisation particuliere).",
}


def load_anomaly_scores(path: Path = ANOMALY_SCORES_FILE) -> pd.DataFrame:
    """Charge les scores non supervises en bloquant toute fuite de labels."""
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Executez d'abord src.anomaly_detection."
        )
    df = pd.read_csv(path, dtype=STRING_COLUMNS, keep_default_na=False, encoding="utf-8")
    leakage_cols = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leakage_cols:
        raise ValueError(
            f"Fuite de labels interdite detectee dans les scores : {leakage_cols}"
        )
    return df


def _evaluate_entry_rules(
    row: dict[str, Any], round_high_threshold: float
) -> tuple[list[str], list[str], float, int]:
    """Evalue les regles explicites pour une ecriture comptable donnee."""
    codes: list[str] = []
    details: list[str] = []
    points = 0.0

    journal = str(row["Journal_Code"])
    is_payroll_batch = int(journal == "PAIE")
    amount = float(row["total_amount"])

    def add_rule(code: str, weight: float, extra: str = "") -> None:
        nonlocal points
        codes.append(code)
        base_text = RULE_LABELS[code]
        details.append(f"{base_text} ({extra})" if extra else base_text)
        points += weight

    # 1. Regles fortes de controle interne (s'appliquent meme sur PAIE)
    if int(row["direct_charge_to_bank"]) == 1:
        add_rule("DIRECT_CHARGE_TO_BANK", 25.0, str(row["Account_Pair_Signature"]))

    if int(row["is_weekend"]) == 1:
        add_rule("WEEKEND_POSTING", 20.0, str(row["Posting_Date"]))

    if int(row["has_cash_5161_credit"]) == 1 and amount >= CASH_POLICY_THRESHOLD_MAD:
        add_rule("HIGH_CASH_DISBURSEMENT", 20.0, f"{amount:,.2f} MAD")

    lag_days = int(row["posting_lag_days"])
    if lag_days > BACKDATED_LAG_DAYS_THRESHOLD:
        add_rule("BACKDATED_ENTRY", 20.0, f"ecart {lag_days} j")

    if int(row["reversal_flag"]) == 1 and int(row["is_manual"]) == 1:
        add_rule("MANUAL_REVERSAL", 20.0, f"journal {journal}")

    # 2. Regles contextuelles et de comportement
    if int(row["is_round_1000"]) == 1 and amount >= round_high_threshold:
        add_rule(
            "ROUND_HIGH_AMOUNT",
            12.0,
            f"{amount:,.0f} MAD >= P90 ({round_high_threshold:,.0f} MAD)",
        )

    if int(row["is_off_hours"]) == 1:
        add_rule("OFF_HOURS_POSTING", 8.0, str(row["Entry_Time"]))

    if journal == "OD" and int(row["is_manual"]) == 1 and int(row["is_month_end"]) == 1:
        add_rule("MONTH_END_MANUAL_OD", 8.0, str(row["Posting_Date"]))

    # Exemption metier documentee pour PAIE (centralisation mensuelle autorisee)
    zscore = float(row["amount_zscore_journal"])
    if not is_payroll_batch and zscore >= ZSCORE_OUTLIER_THRESHOLD:
        add_rule("HIGH_AMOUNT_OUTLIER", 8.0, f"z={zscore:+.2f}")

    pair_freq = float(row["account_pair_freq"])
    if not is_payroll_batch and pair_freq < RARE_PAIR_FREQ_THRESHOLD:
        add_rule(
            "RARE_ACCOUNT_PATTERN",
            6.0,
            f"freq={pair_freq * 100:.2f}%",
        )

    user_freq = float(row["user_entry_freq"])
    if user_freq < LOW_FREQ_USER_THRESHOLD:
        add_rule("LOW_FREQ_USER", 5.0, f"{row['User_ID']}, freq={user_freq * 100:.2f}%")

    return codes, details, points, is_payroll_batch


def _assign_risk_level(score: float) -> str:
    """Convertit le score continu [0, 100] en niveau de priorite d'audit."""
    if score >= CRITICAL_THRESHOLD:
        return "CRITIQUE"
    if score >= HIGH_THRESHOLD:
        return "ELEVE"
    if score >= MODERATE_THRESHOLD:
        return "MODERE"
    return "FAIBLE"


def _validate_anomaly_input(anomaly_df: pd.DataFrame) -> None:
    """Valide strictement les colonnes utilisees avant le calcul du scoring."""
    if anomaly_df.empty:
        raise ValueError("Le DataFrame des anomalies est vide.")

    required_text_columns = (
        "Journal_Code",
        "Account_Pair_Signature",
        "Posting_Date",
        "Entry_Time",
        "User_ID",
    )
    required_numeric_columns = (
        "total_amount",
        "direct_charge_to_bank",
        "is_weekend",
        "has_cash_5161_credit",
        "posting_lag_days",
        "reversal_flag",
        "is_manual",
        "is_round_1000",
        "is_off_hours",
        "is_month_end",
        "amount_zscore_journal",
        "account_pair_freq",
        "user_entry_freq",
        "iso_anomaly_score",
    )

    missing_text = [col for col in required_text_columns if col not in anomaly_df.columns]
    missing_numeric = [col for col in required_numeric_columns if col not in anomaly_df.columns]
    missing = sorted(set(missing_text + missing_numeric))
    if missing:
        raise ValueError(f"Colonnes requises manquantes : {missing}")

    for col in required_numeric_columns:
        try:
            converted = pd.to_numeric(anomaly_df[col], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Valeur non numerique dans la colonne {col}.") from exc

        values = converted.to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"NaN ou Inf detecte dans la colonne {col}.")

        if col == "total_amount" and values.min() < 0.0:
            raise ValueError("total_amount doit etre >= 0.")

        if col in ("account_pair_freq", "user_entry_freq") and (
            values.min() < 0.0 or values.max() > 1.0
        ):
            raise ValueError(f"{col} doit etre compris entre 0.0 et 1.0.")

        if col == "iso_anomaly_score" and (
            values.min() < 0.0 or values.max() > 100.0
        ):
            raise ValueError(
                "iso_anomaly_score doit etre compris entre 0.0 et 100.0."
            )


def compute_risk_scores(anomaly_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Calcule le score hybride, les reason codes et le rang de priorite."""
    _validate_anomaly_input(anomaly_df)
    df = anomaly_df.copy()
    round_high_threshold = float(df["total_amount"].quantile(ROUND_AMOUNT_QUANTILE))

    rule_codes_list: list[str] = []
    rule_details_list: list[str] = []
    rule_counts: list[int] = []
    rule_raw_scores: list[float] = []
    payroll_exemptions: list[int] = []

    for record in df.to_dict(orient="records"):
        codes, details, pts, is_paie = _evaluate_entry_rules(
            record, round_high_threshold
        )
        # Separateur "; " pour compatibilite CSV et tableaux Markdown
        rule_codes_list.append("; ".join(codes) if codes else "AUCUNE_REGLE")
        rule_details_list.append("; ".join(details) if details else "Aucune regle de controle declenchee")
        rule_counts.append(len(codes))
        rule_raw_scores.append(round(pts, 2))
        payroll_exemptions.append(is_paie)

    df["is_known_batch_paie"] = np.array(payroll_exemptions, dtype="int64")
    df["ml_component"] = np.round(df["iso_anomaly_score"] * ML_WEIGHT, 2)
    df["rule_score_raw"] = np.array(rule_raw_scores, dtype="float64")
    df["rule_component"] = np.minimum(df["rule_score_raw"], MAX_RULE_POINTS).round(2)
    df["rule_count"] = np.array(rule_counts, dtype="int64")
    df["risk_score"] = np.minimum(
        100.0, df["ml_component"] + df["rule_component"]
    ).round(2)
    df["risk_level"] = df["risk_score"].apply(_assign_risk_level)
    df["reason_codes"] = rule_codes_list
    df["reason_details"] = rule_details_list
    df["recommended_action"] = df["risk_level"].map(AUDIT_ACTIONS)

    # Tri decroissant par score puis montant, et attribution du rang de revue
    df = df.sort_values(
        by=["risk_score", "rule_count", "total_amount", "Entry_ID"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    df["priority_rank"] = np.arange(1, len(df) + 1, dtype="int64")
    return df, round_high_threshold


def _count_rule_occurrences(scored_df: pd.DataFrame) -> list[tuple[str, int]]:
    """Compte le nombre de declenchements de chaque code de regle."""
    counts: dict[str, int] = {}
    for cell in scored_df["reason_codes"]:
        if cell == "AUCUNE_REGLE":
            continue
        for code in cell.split("; "):
            counts[code] = counts.get(code, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def write_priority_report(
    scored_df: pd.DataFrame,
    round_high_threshold: float,
    output_path: Path = PRIORITY_REPORT_FILE,
) -> None:
    """Genere le rapport operationnel de file de priorisation (Markdown)."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total = len(scored_df)
    level_order = ("CRITIQUE", "ELEVE", "MODERE", "FAIBLE")
    level_counts = scored_df["risk_level"].value_counts().to_dict()
    rule_hits = _count_rule_occurrences(scored_df)

    cluster_summary = (
        scored_df.groupby("cluster_id", as_index=False)
        .agg(
            n_entries=("Entry_ID", "count"),
            dominant_journal=("Journal_Code", lambda s: str(s.mode().iloc[0])),
            mean_iso=("iso_anomaly_score", "mean"),
            mean_risk=("risk_score", "mean"),
            n_high_or_crit=("risk_level", lambda s: int(s.isin(["CRITIQUE", "ELEVE"]).sum())),
        )
        .sort_values("mean_risk", ascending=False)
    )

    top15 = scored_df.head(15)

    lines: list[str] = [
        "# File de priorisation d'audit (Risk Scoring hybride) — Intelligent-Audit-Analytics",
        "",
        f"> **Date d'execution :** {generated_at}  ",
        f"> **Formule :** `risk_score = min(100, {ML_WEIGHT:.2f} * iso_anomaly_score + min({MAX_RULE_POINTS:.0f}, somme_regles))`  ",
        f"> **Seuil dynamique P90 (`ROUND_HIGH_AMOUNT`) :** {round_high_threshold:,.2f} MAD  ",
        "> **Labels d'evaluation :** **non consultes** (aucun Data Leakage)  ",
        "> **Portee :** Prototype d'aide a la priorisation de revue — ne conclut jamais seul a une fraude ou a une erreur.",
        "",
        "## 1. Repartition par niveau de priorite",
        "",
        "| Niveau | Plage score | Ecritures | Part (%) | Action recommandee |",
        "|---|---|---:|---:|---|",
    ]
    ranges = {
        "CRITIQUE": "70 - 100",
        "ELEVE": "50 - 69.99",
        "MODERE": "35 - 49.99",
        "FAIBLE": "< 35",
    }
    for lvl in level_order:
        cnt = int(level_counts.get(lvl, 0))
        lines.append(
            f"| **{lvl}** | {ranges[lvl]} | {cnt:,} | {cnt / total * 100:.2f}% | {AUDIT_ACTIONS[lvl]} |"
        )

    lines.extend(
        [
            "",
            "## 2. Frequence de declenchement des regles (`Reason Codes`)",
            "",
            "| Reason Code | Ecritures touchees | Description metier |",
            "|---|---:|---|",
        ]
    )
    for code, cnt in rule_hits:
        lines.append(f"| `{code}` | {cnt:,} | {RULE_LABELS[code]} |")

    lines.extend(
        [
            "",
            "## 3. Synthese par cluster K-Means (comparaison ISO vs Risk Score)",
            "",
            "| Cluster | Effectif | Journal dom. | Score ISO moy. | Risk Score moy. | CRITIQUE/ELEVE |",
            "|---:|---:|---|---:|---:|---:|",
        ]
    )
    for _, row in cluster_summary.iterrows():
        lines.append(
            f"| {int(row['cluster_id'])} | {int(row['n_entries'])} | `{row['dominant_journal']}` | "
            f"{row['mean_iso']:.2f} | {row['mean_risk']:.2f} | {int(row['n_high_or_crit'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 15 des ecritures prioritaires a revoir",
            "",
            "| Rang | Entry_ID | Date | Journal | Montant (MAD) | Score | Niveau | ML / Regles | Reason Codes |",
            "|---:|---|---|---|---:|---:|---|---|---|",
        ]
    )
    for _, row in top15.iterrows():
        lines.append(
            f"| {int(row['priority_rank'])} | `{row['Entry_ID']}` | {row['Posting_Date']} | "
            f"`{row['Journal_Code']}` | {float(row['total_amount']):,.2f} | "
            f"**{float(row['risk_score']):.2f}** | {row['risk_level']} | "
            f"{float(row['ml_component']):.1f} / {float(row['rule_component']):.1f} | "
            f"{row['reason_codes']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Notes methodologiques",
            "",
            f"- Le seuil `CASH_POLICY_THRESHOLD_MAD = {CASH_POLICY_THRESHOLD_MAD:,.0f} MAD` est un **parametre interne pedagogique** configurable et ne represente pas une regle fiscale ou legale figee.",
            "- Les ecritures du journal `PAIE` disposent d'une **exemption documentee** (`is_known_batch_paie = 1`) uniquement sur les regles de rarete/montant relatif (`HIGH_AMOUNT_OUTLIER`, `RARE_ACCOUNT_PATTERN`) afin d'eviter de saturer la file avec la paie mensuelle habituelle. Les controles forts (week-end, extourne manuelle, hors horaires, delai > 30 j) restent actifs sur `PAIE`.",
            "- L'evaluation de sensibilite face aux scenarios synthetiques injectes sera conduite separement lors de la phase finale d'evaluation.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    anomaly_df = load_anomaly_scores(ANOMALY_SCORES_FILE)
    scored_df, round_high_threshold = compute_risk_scores(anomaly_df)

    SCORED_ENTRIES_FILE.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(SCORED_ENTRIES_FILE, index=False, encoding="utf-8")

    write_priority_report(scored_df, round_high_threshold, PRIORITY_REPORT_FILE)

    counts = scored_df["risk_level"].value_counts()
    print("Risk scoring hybride termine :")
    print(f"  - Ecritures classees     : {len(scored_df):,}")
    print(f"  - Seuil P90 montant rond : {round_high_threshold:,.2f} MAD")
    for lvl in ("CRITIQUE", "ELEVE", "MODERE", "FAIBLE"):
        c = int(counts.get(lvl, 0))
        print(f"  - {lvl:<8} : {c:4d} ({c / len(scored_df) * 100:.2f}%)")
    print(f"  - File complete          : {SCORED_ENTRIES_FILE}")
    print(f"  - Rapport priorisation   : {PRIORITY_REPORT_FILE}")
    print("\nTop 5 des ecritures prioritaires :")
    print(
        scored_df[
            [
                "priority_rank",
                "Entry_ID",
                "Journal_Code",
                "total_amount",
                "risk_score",
                "risk_level",
                "reason_codes",
            ]
        ]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()