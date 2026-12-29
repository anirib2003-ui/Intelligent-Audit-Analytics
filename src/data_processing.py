"""Audit qualite, validation comptable et standardisation du grand journal.

Lit uniquement data/raw/journal_entries_raw.csv (lecture seule stricte),
n'importe jamais les labels d'evaluation (anti-Data Leakage), n'effectue
aucune imputation silencieuse et produit :
  1. data/processed/journal_entries_clean.csv : journal valide et standardise
  2. reports/data_audit_report.md             : rapport d'audit des donnees
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    BALANCE_TOLERANCE,
    CLEAN_JOURNAL_FILE,
    DEFAULT_CURRENCY,
    JOURNAL_CODES,
    RAW_JOURNAL_FILE,
    REPORTS_DIR,
)

AUDIT_REPORT_FILE: Path = REPORTS_DIR / "data_audit_report.md"

EXPECTED_COLUMNS: tuple[str, ...] = (
    "Entry_ID",
    "Line_ID",
    "Posting_Date",
    "Document_Date",
    "Entry_Time",
    "Fiscal_Period",
    "Journal_Code",
    "Account_Code",
    "Account_Label",
    "Account_Class",
    "Debit",
    "Credit",
    "Currency",
    "Description",
    "User_ID",
    "Is_Manual",
    "Reversal_Flag",
    "Counterparty_ID",
)

FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {"Scenario_Label", "Is_Injected_Flag"}
)

CRITICAL_NON_NULL_COLUMNS: tuple[str, ...] = tuple(
    col for col in EXPECTED_COLUMNS if col != "Counterparty_ID"
)

STRING_DTYPES: dict[str, str] = {
    "Entry_ID": "str",
    "Posting_Date": "str",
    "Document_Date": "str",
    "Entry_Time": "str",
    "Fiscal_Period": "str",
    "Journal_Code": "str",
    "Account_Code": "str",
    "Account_Label": "str",
    "Currency": "str",
    "Description": "str",
    "User_ID": "str",
    "Counterparty_ID": "str",
}

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Line_ID",
    "Account_Class",
    "Debit",
    "Credit",
    "Is_Manual",
    "Reversal_Flag",
)


def load_raw_journal(path: Path = RAW_JOURNAL_FILE) -> pd.DataFrame:
    """Charge le fichier brut en conservant les codes comptables en texte."""
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier brut introuvable : {path}. Executez d'abord src.generate_data."
        )
    return pd.read_csv(path, dtype=STRING_DTYPES, encoding="utf-8")


def audit_journal(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Execute l'ensemble des controles techniques et comptables (PCGM)."""
    df = raw_df.copy()
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Controle anti-Data Leakage et conformite du schema
    leakage_cols = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leakage_cols:
        errors.append(f"Colonnes de labels interdites detectees : {leakage_cols}")

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if missing_cols:
        errors.append(f"Colonnes obligatoires manquantes : {missing_cols}")
        return {"errors": errors, "warnings": warnings, "schema_valid": False}
    if extra_cols:
        warnings.append(f"Colonnes supplementaires non referencees : {extra_cols}")

    # 2. Valeurs manquantes (sans imputation silencieuse)
    null_counts = {col: int(df[col].isna().sum()) for col in EXPECTED_COLUMNS}
    critical_nulls = {
        col: count for col, count in null_counts.items() if col in CRITICAL_NON_NULL_COLUMNS and count > 0
    }
    if critical_nulls:
        errors.append(f"Valeurs manquantes sur colonnes critiques : {critical_nulls}")

    cp_missing_mask = df["Counterparty_ID"].isna() | (
        df["Counterparty_ID"].str.strip() == ""
    )
    cp_missing_paie = int((cp_missing_mask & (df["Journal_Code"] == "PAIE")).sum())
    cp_missing_other = int((cp_missing_mask & (df["Journal_Code"] != "PAIE")).sum())
    if cp_missing_other > 0:
        warnings.append(
            f"Counterparty_ID absent hors journal PAIE : {cp_missing_other} ligne(s)."
        )

    # 3. Doublons exacts et cles (Entry_ID, Line_ID)
    exact_duplicates = int(df.duplicated().sum())
    key_duplicates = int(df.duplicated(subset=["Entry_ID", "Line_ID"]).sum())
    if exact_duplicates > 0:
        errors.append(f"Lignes strictement dupliquees : {exact_duplicates}")
    if key_duplicates > 0:
        errors.append(f"Cles (Entry_ID, Line_ID) dupliquees : {key_duplicates}")

    # 4. Validation stricte des colonnes numeriques
    numeric_invalid: dict[str, int] = {}
    parsed_nums: dict[str, pd.Series] = {}
    for col in NUMERIC_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce")
        invalid_count = int((series.isna() & df[col].notna()).sum())
        numeric_invalid[col] = invalid_count
        parsed_nums[col] = series
        if invalid_count > 0:
            errors.append(f"Valeurs non numeriques dans {col} : {invalid_count}")

    debit = parsed_nums["Debit"]
    credit = parsed_nums["Credit"]
    line_id = parsed_nums["Line_ID"]
    account_class = parsed_nums["Account_Class"]
    is_manual = parsed_nums["Is_Manual"]
    reversal_flag = parsed_nums["Reversal_Flag"]

    # 5. Dates et heures
    posting_dt = pd.to_datetime(df["Posting_Date"], format="%Y-%m-%d", errors="coerce")
    document_dt = pd.to_datetime(df["Document_Date"], format="%Y-%m-%d", errors="coerce")
    entry_time_dt = pd.to_datetime(df["Entry_Time"], format="%H:%M:%S", errors="coerce")

    invalid_posting_dates = int(posting_dt.isna().sum())
    invalid_document_dates = int(document_dt.isna().sum())
    invalid_entry_times = int(entry_time_dt.isna().sum())

    if invalid_posting_dates > 0:
        errors.append(f"Posting_Date invalides : {invalid_posting_dates}")
    if invalid_document_dates > 0:
        errors.append(f"Document_Date invalides : {invalid_document_dates}")
    if invalid_entry_times > 0:
        errors.append(f"Entry_Time invalides : {invalid_entry_times}")

    future_doc_count = int(
        (document_dt.notna() & posting_dt.notna() & (document_dt > posting_dt)).sum()
    )
    if future_doc_count > 0:
        warnings.append(
            f"Pieces avec Document_Date > Posting_Date : {future_doc_count} ligne(s)."
        )

    expected_period = posting_dt.dt.strftime("%Y-%m")
    period_mismatch_count = int(
        (posting_dt.notna() & (df["Fiscal_Period"] != expected_period)).sum()
    )
    if period_mismatch_count > 0:
        errors.append(
            f"Incoherence Fiscal_Period vs Posting_Date : {period_mismatch_count} ligne(s)"
        )

    # 6. Referentiels PCGM, journaux, devise et indicateurs binaires
    invalid_journals = sorted(
        set(df["Journal_Code"].dropna().unique()) - set(JOURNAL_CODES)
    )
    if invalid_journals:
        errors.append(f"Codes journaux non reconnus : {invalid_journals}")

    invalid_currencies = sorted(
        set(df["Currency"].dropna().unique()) - {DEFAULT_CURRENCY}
    )
    if invalid_currencies:
        errors.append(f"Devises inattendues : {invalid_currencies}")

    code_prefix = df["Account_Code"].str.strip().str.slice(0, 1)
    class_str = account_class.astype("Int64").astype("string")
    class_mismatch_count = int(
        (account_class.notna() & (code_prefix != class_str)).sum()
    )
    if class_mismatch_count > 0:
        errors.append(
            f"Incoherence Account_Class vs Account_Code : {class_mismatch_count} ligne(s)"
        )

    invalid_manual = int((is_manual.notna() & ~is_manual.isin([0, 1])).sum())
    invalid_reversal = int((reversal_flag.notna() & ~reversal_flag.isin([0, 1])).sum())
    if invalid_manual > 0:
        errors.append(f"Valeurs Is_Manual hors {{0, 1}} : {invalid_manual}")
    if invalid_reversal > 0:
        errors.append(f"Valeurs Reversal_Flag hors {{0, 1}} : {invalid_reversal}")

    non_positive_line_id = int((line_id.notna() & (line_id < 1)).sum())
    if non_positive_line_id > 0:
        errors.append(f"Line_ID < 1 detectes : {non_positive_line_id}")

    # 7. Controle Debit / Credit et partie double par Entry_ID
    negative_amounts = int(((debit < 0) | (credit < 0)).sum())
    both_positive = int(((debit > 0) & (credit > 0)).sum())
    both_zero = int(((debit == 0) & (credit == 0)).sum())
    if negative_amounts > 0:
        errors.append(f"Montants negatifs (Debit/Credit) : {negative_amounts}")
    if both_positive > 0:
        errors.append(f"Lignes avec Debit > 0 ET Credit > 0 : {both_positive}")
    if both_zero > 0:
        errors.append(f"Lignes avec Debit == 0 ET Credit == 0 : {both_zero}")

    work = df.assign(Debit_num=debit, Credit_num=credit, Posting_dt=posting_dt)
    entry_agg = work.groupby("Entry_ID", as_index=True).agg(
        total_debit=("Debit_num", "sum"),
        total_credit=("Credit_num", "sum"),
        n_lines=("Line_ID", "count"),
    )
    entry_agg["abs_diff"] = (entry_agg["total_debit"] - entry_agg["total_credit"]).abs()

    single_line_entries = int((entry_agg["n_lines"] < 2).sum())
    unbalanced_entries = int((entry_agg["abs_diff"] > BALANCE_TOLERANCE).sum())
    max_balance_diff = float(entry_agg["abs_diff"].max()) if not entry_agg.empty else 0.0

    if single_line_entries > 0:
        errors.append(f"Ecritures avec moins de 2 lignes : {single_line_entries}")
    if unbalanced_entries > 0:
        errors.append(
            f"Ecritures desequilibrees (> {BALANCE_TOLERANCE} {DEFAULT_CURRENCY}) : "
            f"{unbalanced_entries}"
        )

    # 8. Statistiques descriptives au niveau ecriture (evite les zeros par ligne)
    entry_amounts = entry_agg["total_debit"]
    journal_counts = (
        df.groupby("Journal_Code")["Entry_ID"]
        .nunique()
        .sort_values(ascending=False)
        .to_dict()
    )
    top_accounts = (
        work.groupby(["Account_Code", "Account_Label"], as_index=False)
        .agg(
            n_lines=("Line_ID", "count"),
            total_debit=("Debit_num", "sum"),
            total_credit=("Credit_num", "sum"),
        )
        .sort_values("n_lines", ascending=False)
        .head(6)
        .to_dict(orient="records")
    )

    date_min = (
        posting_dt.min().strftime("%Y-%m-%d") if posting_dt.notna().any() else "N/A"
    )
    date_max = (
        posting_dt.max().strftime("%Y-%m-%d") if posting_dt.notna().any() else "N/A"
    )

    return {
        "schema_valid": True,
        "errors": errors,
        "warnings": warnings,
        "n_lines": int(len(df)),
        "n_entries": int(df["Entry_ID"].nunique()),
        "date_min": date_min,
        "date_max": date_max,
        "total_debit": float(debit.sum()),
        "total_credit": float(credit.sum()),
        "net_diff": float(debit.sum() - credit.sum()),
        "max_balance_diff": max_balance_diff,
        "unbalanced_entries": unbalanced_entries,
        "single_line_entries": single_line_entries,
        "exact_duplicates": exact_duplicates,
        "key_duplicates": key_duplicates,
        "cp_missing_paie": cp_missing_paie,
        "cp_missing_other": cp_missing_other,
        "future_doc_count": future_doc_count,
        "unique_accounts": int(df["Account_Code"].nunique()),
        "unique_users": int(df["User_ID"].nunique()),
        "manual_entries": int(df.loc[is_manual == 1, "Entry_ID"].nunique()),
        "reversal_entries": int(df.loc[reversal_flag == 1, "Entry_ID"].nunique()),
        "journal_counts": {k: int(v) for k, v in journal_counts.items()},
        "amount_stats": {
            "min": float(entry_amounts.min()),
            "p25": float(entry_amounts.quantile(0.25)),
            "median": float(entry_amounts.median()),
            "mean": float(entry_amounts.mean()),
            "p95": float(entry_amounts.quantile(0.95)),
            "max": float(entry_amounts.max()),
        },
        "top_accounts": top_accounts,
    }


def standardize_journal(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Standardise les types et l'ordre chronologique sans imputation silencieuse."""
    clean_df = raw_df.loc[:, list(EXPECTED_COLUMNS)].copy()

    for col in STRING_DTYPES:
        clean_df[col] = clean_df[col].str.strip()

    clean_df["Posting_Date"] = pd.to_datetime(
        clean_df["Posting_Date"], format="%Y-%m-%d"
    ).dt.strftime("%Y-%m-%d")
    clean_df["Document_Date"] = pd.to_datetime(
        clean_df["Document_Date"], format="%Y-%m-%d"
    ).dt.strftime("%Y-%m-%d")

    for int_col in ("Line_ID", "Account_Class", "Is_Manual", "Reversal_Flag"):
        clean_df[int_col] = pd.to_numeric(clean_df[int_col]).astype("int64")

    for float_col in ("Debit", "Credit"):
        clean_df[float_col] = pd.to_numeric(clean_df[float_col]).round(2)

    clean_df = clean_df.sort_values(
        by=["Posting_Date", "Entry_Time", "Entry_ID", "Line_ID"],
        ascending=True,
    ).reset_index(drop=True)
    return clean_df


def write_audit_report(report: dict[str, Any], output_path: Path = AUDIT_REPORT_FILE) -> None:
    """Genere un rapport d'audit des donnees au format Markdown."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    status = "VALIDE (0 erreur bloquante)" if not report["errors"] else "BLOQUE"

    lines: list[str] = [
        "# Rapport d'audit des donnees — Intelligent-Audit-Analytics",
        "",
        f"> **Date d'execution :** {generated_at}  ",
        f"> **Source (lecture seule) :** `data/raw/journal_entries_raw.csv`  ",
        f"> **Statut du controle :** **{status}**  ",
        "> **Nature des donnees :** Jeu synthétique conforme au PCGM (sans labels d'evaluation).",
        "",
        "## 1. Synthese du volume",
        "",
        "| Indicateur | Valeur |",
        "|---|---|",
        f"| Nombre d'ecritures (`Entry_ID`) | {report['n_entries']:,} |",
        f"| Nombre de lignes comptables | {report['n_lines']:,} |",
        f"| Periode couverte (`Posting_Date`) | {report['date_min']} -> {report['date_max']} |",
        f"| Comptes PCGM mouvements | {report['unique_accounts']} |",
        f"| Utilisateurs distincts | {report['unique_users']} |",
        f"| Ecritures manuelles (`Is_Manual = 1`) | {report['manual_entries']:,} |",
        f"| Ecritures d'extourne (`Reversal_Flag = 1`) | {report['reversal_entries']:,} |",
        f"| Total Debit ({DEFAULT_CURRENCY}) | {report['total_debit']:,.2f} |",
        f"| Total Credit ({DEFAULT_CURRENCY}) | {report['total_credit']:,.2f} |",
        f"| Ecart global Debit - Credit ({DEFAULT_CURRENCY}) | {report['net_diff']:.4f} |",
        "",
        "## 2. Controles d'integrite comptable et qualite",
        "",
        "| Controle | Resultat | Statut |",
        "|---|---|---|",
        f"| Ecritures desequilibrees (> {BALANCE_TOLERANCE} {DEFAULT_CURRENCY}) | {report['unbalanced_entries']} (ecart max : {report['max_balance_diff']:.4f}) | {'OK' if report['unbalanced_entries'] == 0 else 'BLOQUANT'} |",
        f"| Ecritures < 2 lignes | {report['single_line_entries']} | {'OK' if report['single_line_entries'] == 0 else 'BLOQUANT'} |",
        f"| Lignes strictement dupliquees | {report['exact_duplicates']} | {'OK' if report['exact_duplicates'] == 0 else 'BLOQUANT'} |",
        f"| Cles `(Entry_ID, Line_ID)` dupliquees | {report['key_duplicates']} | {'OK' if report['key_duplicates'] == 0 else 'BLOQUANT'} |",
        f"| `Counterparty_ID` absent (journal `PAIE`, attendu) | {report['cp_missing_paie']} | INFO |",
        f"| `Counterparty_ID` absent (hors `PAIE`) | {report['cp_missing_other']} | {'OK' if report['cp_missing_other'] == 0 else 'ALERTE'} |",
        f"| Pieces avec `Document_Date > Posting_Date` | {report['future_doc_count']} | {'OK' if report['future_doc_count'] == 0 else 'ALERTE'} |",
        "",
        "## 3. Montant par ecriture (calcul sur total Debit de chaque `Entry_ID`)",
        "",
        "| Statistique | Montant (MAD) |",
        "|---|---|",
        f"| Minimum | {report['amount_stats']['min']:,.2f} |",
        f"| 25e percentile (Q1) | {report['amount_stats']['p25']:,.2f} |",
        f"| Mediane (Q2) | {report['amount_stats']['median']:,.2f} |",
        f"| Moyenne | {report['amount_stats']['mean']:,.2f} |",
        f"| 95e percentile (P95) | {report['amount_stats']['p95']:,.2f} |",
        f"| Maximum | {report['amount_stats']['max']:,.2f} |",
        "",
        "## 4. Repartition des ecritures par journal",
        "",
        "| Journal | Nombre d'ecritures |",
        "|---|---|",
    ]
    for journal, count in report["journal_counts"].items():
        lines.append(f"| `{journal}` | {count:,} |")

    lines.extend(
        [
            "",
            "## 5. Top 6 comptes PCGM les plus mouvementes",
            "",
            "| Compte | Intitule PCGM | Lignes | Total Debit (MAD) | Total Credit (MAD) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in report["top_accounts"]:
        lines.append(
            f"| `{row['Account_Code']}` | {row['Account_Label']} | "
            f"{int(row['n_lines']):,} | {float(row['total_debit']):,.2f} | "
            f"{float(row['total_credit']):,.2f} |"
        )

    lines.extend(["", "## 6. Alertes et erreurs", ""])
    if not report["errors"] and not report["warnings"]:
        lines.append("- Aucune erreur bloquante ni alerte detectee.")
    else:
        for err in report["errors"]:
            lines.append(f"- **[BLOQUANT]** {err}")
        for warn in report["warnings"]:
            lines.append(f"- **[ALERTE]** {warn}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    raw_df = load_raw_journal(RAW_JOURNAL_FILE)
    report = audit_journal(raw_df)

    if not report.get("schema_valid", False):
        raise ValueError(f"Schema invalide : {report['errors']}")

    write_audit_report(report, AUDIT_REPORT_FILE)

    if report["errors"]:
        raise ValueError(
            "Audit bloque — voir reports/data_audit_report.md. "
            f"Erreurs : {report['errors']}"
        )

    clean_df = standardize_journal(raw_df)
    CLEAN_JOURNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_JOURNAL_FILE, index=False, encoding="utf-8")

    print("Audit et standardisation termines avec succes :")
    print(f"  - Ecritures validees  : {report['n_entries']:,}")
    print(f"  - Lignes validees     : {report['n_lines']:,}")
    print(f"  - Ecart partie double : {report['max_balance_diff']:.4f} {DEFAULT_CURRENCY}")
    print(f"  - PAIE sans tiers     : {report['cp_missing_paie']} (attendu, non impute)")
    print(f"  - Mediane / P95       : {report['amount_stats']['median']:,.2f} / {report['amount_stats']['p95']:,.2f} {DEFAULT_CURRENCY}")
    print(f"  - Fichier propre      : {CLEAN_JOURNAL_FILE}")
    print(f"  - Rapport d'audit     : {AUDIT_REPORT_FILE}")


if __name__ == "__main__":
    main()