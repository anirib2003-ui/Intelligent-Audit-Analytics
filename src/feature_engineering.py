"""Ingenierie des variables (Feature Engineering) a l'echelle de l'ecriture.

Transforme le grand journal valide (data/processed/journal_entries_clean.csv)
en une matrice analytique de 1 ligne par Entry_ID, enrichie d'indicateurs
comptables (PCGM), temporels, de controle interne et de rarete comportementale.

Regle anti-Data Leakage :
  - Ne charge jamais synthetic_eval_labels.csv.
  - Exporte explicitement MODEL_FEATURE_COLUMNS (uniquement des variables
    numeriques sans identifiants ni metadonnees de tracabilite).
  - Note methodologique : les frequences comportementales sont calculees ici
    pour une revue retrospective d'un exercice clos (mode batch non supervise).
    En production ou en apprentissage supervise, elles devraient etre ajustees
    uniquement sur une periode de reference (train) pour eviter toute fuite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BUSINESS_HOUR_END,
    BUSINESS_HOUR_START,
    CLEAN_JOURNAL_FILE,
    FEATURES_FILE,
    HIGH_VALUE_QUANTILE,
    ROUND_AMOUNT_MODULO,
)

FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {"Scenario_Label", "Is_Injected_Flag"}
)

# Colonnes utilisees comme entrees numeriques des modeles non supervises
MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "log_amount",
    "amount_zscore_journal",
    "n_lines",
    "n_distinct_accounts",
    "is_round_1000",
    "is_round_5000",
    "posting_day_of_week",
    "is_weekend",
    "entry_hour",
    "is_off_hours",
    "is_month_end",
    "posting_lag_days",
    "is_manual",
    "reversal_flag",
    "has_counterparty",
    "has_class_6_debit",
    "has_class_6_credit",
    "has_bank_5141_credit",
    "has_cash_5161_credit",
    "direct_charge_to_bank",
    "account_pair_freq",
    "user_entry_freq",
    "user_journal_freq",
    "amount_exact_repeat_count",
)

STRING_COLUMNS: dict[str, str] = {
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


def load_clean_journal(path: Path = CLEAN_JOURNAL_FILE) -> pd.DataFrame:
    """Charge le journal valide en preservant les codes texte et champs vides."""
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier propre introuvable : {path}. Executez d'abord src.data_processing."
        )
    # keep_default_na=False conserve "" tel quel (ex. PAIE sans tiers) sans imputation
    df = pd.read_csv(path, dtype=STRING_COLUMNS, keep_default_na=False, encoding="utf-8")

    leakage_cols = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leakage_cols:
        raise ValueError(
            f"Colonnes de labels interdites detectees dans le journal propre : {leakage_cols}"
        )

    for int_col in ("Line_ID", "Account_Class", "Is_Manual", "Reversal_Flag"):
        df[int_col] = pd.to_numeric(df[int_col]).astype("int64")
    for float_col in ("Debit", "Credit"):
        df[float_col] = pd.to_numeric(df[float_col]).astype("float64")
    return df


def _is_round_multiple(amounts: pd.Series, modulo: int) -> pd.Series:
    """Retourne 1 si le montant (> 0) est un multiple exact du modulo."""
    rem = np.abs(amounts % modulo)
    exact = (rem < 1e-6) | (np.abs(modulo - rem) < 1e-6)
    return ((amounts > 0) & exact).astype("int64")


def _leading_digit(value: float) -> int:
    """Extrait le premier chiffre significatif (1..9) pour analyse de Benford."""
    if value <= 0:
        return 0
    formatted = f"{value:.2f}".lstrip("0.")
    if not formatted:
        return 0
    return int(formatted[0])


def _build_account_pair_signature(group: pd.DataFrame) -> str:
    """Construit une signature lisible des comptes debites -> credites."""
    debit_codes = sorted(group.loc[group["Debit"] > 0, "Account_Code"].unique())
    credit_codes = sorted(group.loc[group["Credit"] > 0, "Account_Code"].unique())
    return f"{'+'.join(debit_codes)}->{'+'.join(credit_codes)}"


def build_entry_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Agrege les lignes comptables en features analytiques par Entry_ID."""
    work = clean_df.copy()

    # Indicateurs de structure calcules d'abord au niveau ligne
    work["line_class6_debit"] = (
        (work["Account_Class"] == 6) & (work["Debit"] > 0)
    ).astype("int64")
    work["line_class6_credit"] = (
        (work["Account_Class"] == 6) & (work["Credit"] > 0)
    ).astype("int64")
    work["line_bank_5141_credit"] = (
        (work["Account_Code"] == "5141") & (work["Credit"] > 0)
    ).astype("int64")
    work["line_cash_5161_credit"] = (
        (work["Account_Code"] == "5161") & (work["Credit"] > 0)
    ).astype("int64")
    work["line_supplier_4411"] = (work["Account_Code"] == "4411").astype("int64")

    # Signatures debit->credit par ecriture
    signatures = (
        work.groupby("Entry_ID", sort=False)[["Account_Code", "Debit", "Credit"]]
        .apply(_build_account_pair_signature, include_groups=False)
        .rename("Account_Pair_Signature")
    )

    # Agregation au niveau ecriture (1 ligne = 1 Entry_ID)
    entry_df = work.groupby("Entry_ID", as_index=False).agg(
        Posting_Date=("Posting_Date", "first"),
        Document_Date=("Document_Date", "first"),
        Entry_Time=("Entry_Time", "first"),
        Fiscal_Period=("Fiscal_Period", "first"),
        Journal_Code=("Journal_Code", "first"),
        User_ID=("User_ID", "first"),
        Counterparty_ID=("Counterparty_ID", "first"),
        Description=("Description", "first"),
        total_amount=("Debit", "sum"),
        n_lines=("Line_ID", "count"),
        n_distinct_accounts=("Account_Code", "nunique"),
        is_manual=("Is_Manual", "max"),
        reversal_flag=("Reversal_Flag", "max"),
        has_class_6_debit=("line_class6_debit", "max"),
        has_class_6_credit=("line_class6_credit", "max"),
        has_bank_5141_credit=("line_bank_5141_credit", "max"),
        has_cash_5161_credit=("line_cash_5161_credit", "max"),
        has_supplier_4411=("line_supplier_4411", "max"),
    )
    entry_df = entry_df.merge(signatures, on="Entry_ID", how="left")
    entry_df["total_amount"] = entry_df["total_amount"].round(2)

    # 1. Variables de montant et distribution
    entry_df["log_amount"] = np.log1p(entry_df["total_amount"])

    # Z-score intra-journal (compare chaque ecriture a ses pairs du meme journal)
    journal_mean = entry_df.groupby("Journal_Code")["log_amount"].transform("mean")
    journal_std = entry_df.groupby("Journal_Code")["log_amount"].transform(
        lambda s: s.std(ddof=0)
    )
    entry_df["amount_zscore_journal"] = np.where(
        journal_std > 1e-9,
        (entry_df["log_amount"] - journal_mean) / journal_std,
        0.0,
    )

    p95_threshold = float(entry_df["total_amount"].quantile(HIGH_VALUE_QUANTILE))
    entry_df["is_above_p95"] = (entry_df["total_amount"] >= p95_threshold).astype("int64")
    entry_df["is_round_1000"] = _is_round_multiple(
        entry_df["total_amount"], ROUND_AMOUNT_MODULO
    )
    entry_df["is_round_5000"] = _is_round_multiple(entry_df["total_amount"], 5000)
    entry_df["first_digit"] = entry_df["total_amount"].apply(_leading_digit).astype("int64")

    # 2. Variables temporelles et calendaires
    posting_dt = pd.to_datetime(entry_df["Posting_Date"], format="%Y-%m-%d")
    document_dt = pd.to_datetime(entry_df["Document_Date"], format="%Y-%m-%d")
    entry_time_dt = pd.to_datetime(entry_df["Entry_Time"], format="%H:%M:%S")

    entry_df["posting_day_of_week"] = posting_dt.dt.day_of_week.astype("int64")
    entry_df["is_weekend"] = (entry_df["posting_day_of_week"] >= 5).astype("int64")
    entry_df["entry_hour"] = entry_time_dt.dt.hour.astype("int64")
    entry_df["is_off_hours"] = (
        (entry_df["entry_hour"] < BUSINESS_HOUR_START)
        | (entry_df["entry_hour"] >= BUSINESS_HOUR_END)
    ).astype("int64")
    entry_df["is_month_end"] = (posting_dt.dt.day >= 26).astype("int64")
    entry_df["posting_lag_days"] = (posting_dt - document_dt).dt.days.astype("int64")

    # 3. Controle interne et schema comptable
    entry_df["has_counterparty"] = (
        entry_df["Counterparty_ID"].str.strip() != ""
    ).astype("int64")
    entry_df["direct_charge_to_bank"] = (
        (entry_df["has_class_6_debit"] == 1)
        & (entry_df["has_bank_5141_credit"] == 1)
        & (entry_df["has_supplier_4411"] == 0)
    ).astype("int64")

    # 4. Frequences de rarete comportementale (mode batch non supervise)
    pair_freq = entry_df["Account_Pair_Signature"].value_counts(normalize=True)
    user_freq = entry_df["User_ID"].value_counts(normalize=True)
    user_journal_key = entry_df["User_ID"] + "|" + entry_df["Journal_Code"]
    user_journal_freq = user_journal_key.value_counts(normalize=True)
    amount_counts = entry_df["total_amount"].value_counts()

    entry_df["account_pair_freq"] = (
        entry_df["Account_Pair_Signature"].map(pair_freq).astype("float64")
    )
    entry_df["user_entry_freq"] = entry_df["User_ID"].map(user_freq).astype("float64")
    entry_df["user_journal_freq"] = (
        user_journal_key.map(user_journal_freq).astype("float64")
    )
    entry_df["amount_exact_repeat_count"] = (
        entry_df["total_amount"].map(amount_counts).astype("int64")
    )

    # Tri chronologique final pour une lecture fluide
    entry_df = entry_df.sort_values(
        by=["Posting_Date", "Entry_Time", "Entry_ID"], ascending=True
    ).reset_index(drop=True)

    # Controles d'integrite sur la matrice ML
    validate_features(entry_df)
    return entry_df


def validate_features(features_df: pd.DataFrame) -> None:
    """Verifie l'absence de NaN, d'infinis et de fuite de labels."""
    leakage_cols = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(features_df.columns))
    if leakage_cols:
        raise ValueError(f"Fuite de labels detectee dans features_df : {leakage_cols}")

    if features_df["Entry_ID"].duplicated().any():
        raise ValueError("Doublons d'Entry_ID detectes dans la table des features.")

    matrix = features_df.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype="float64")
    if not np.isfinite(matrix).all():
        bad_cols = [
            col
            for col in MODEL_FEATURE_COLUMNS
            if not np.isfinite(features_df[col].to_numpy(dtype="float64")).all()
        ]
        raise ValueError(
            f"Valeurs NaN ou infinies detectees dans les features modele : {bad_cols}"
        )


def main() -> None:
    clean_df = load_clean_journal(CLEAN_JOURNAL_FILE)
    features_df = build_entry_features(clean_df)

    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(FEATURES_FILE, index=False, encoding="utf-8")

    print("Feature engineering termine et valide :")
    print(f"  - Ecritures (lignes)   : {len(features_df):,}")
    print(f"  - Colonnes totales     : {features_df.shape[1]}")
    print(f"  - Features ML actives  : {len(MODEL_FEATURE_COLUMNS)} (0 NaN, 0 Inf)")
    print(f"  - Fichier genere       : {FEATURES_FILE}")
    print("\nApercu des indicateurs metier cles (sans consultation des labels) :")
    print(f"  - Saisies week-end          : {int(features_df['is_weekend'].sum())}")
    print(f"  - Saisies hors horaires     : {int(features_df['is_off_hours'].sum())}")
    print(f"  - Charge directe -> Banque  : {int(features_df['direct_charge_to_bank'].sum())}")
    print(f"  - Delai piece > 30 jours    : {int((features_df['posting_lag_days'] > 30).sum())}")
    print(f"  - Montants ronds (x1000)    : {int(features_df['is_round_1000'].sum())}")
    print(f"  - Extournes (Reversal=1)    : {int(features_df['reversal_flag'].sum())}")
    print("\nTop 5 des signatures comptables (Debit -> Credit) :")
    print(features_df["Account_Pair_Signature"].value_counts().head(5).to_string())


if __name__ == "__main__":
    main()