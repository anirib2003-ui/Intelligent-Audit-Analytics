"""Générateur de dataset synthétique comptable conforme au PCGM (Maroc).

Produit deux fichiers séparés afin d'éviter tout Data Leakage :
  1. data/raw/journal_entries_raw.csv  : lignes d'écritures (sans labels)
  2. data/raw/synthetic_eval_labels.csv : étiquettes des scénarios injectés
                                          (réservées à l'évaluation finale)

Avertissement : données 100% synthétiques à usage pédagogique et analytique.
Les règles de paie (CNSS simplifiée) et les seuils de caisse sont simplifiés.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BALANCE_TOLERANCE,
    DEFAULT_CURRENCY,
    EVAL_LABELS_FILE,
    RANDOM_STATE,
    RAW_JOURNAL_FILE,
)

# Extrait exact des 15 comptes documentés dans docs/data_dictionary.md
PCGM_ACCOUNTS: dict[str, str] = {
    "2355": "Matériel informatique",
    "3421": "Clients",
    "34552": "État - TVA récupérable sur charges",
    "4411": "Fournisseurs",
    "4432": "Rémunérations dues au personnel",
    "4441": "CNSS",
    "4455": "État - TVA facturée",
    "5141": "Banques (solde débiteur)",
    "5161": "Caisse",
    "6111": "Achats de marchandises",
    "6122": "Achats de matières et fournitures consommables",
    "6131": "Locations et charges locatives",
    "6171": "Rémunérations du personnel",
    "7111": "Ventes de marchandises",
    "7121": "Ventes de biens produits",
}

TVA_STANDARD_RATE: float = 0.20
SIMPLIFIED_CNSS_RATE: float = 0.045  # Taux pédagogique simplifié (hors IR/AMO)

REGULAR_USERS: tuple[str, ...] = ("USR-01", "USR-02", "USR-03", "USR-04", "USR-05")
PRIVILEGED_OR_TEMP_USER: str = "USR-06"
SUPPLIERS: tuple[str, ...] = tuple(f"FRN-{i:03d}" for i in range(1, 26))
CLIENTS: tuple[str, ...] = tuple(f"CLI-{i:03d}" for i in range(1, 36))

SIMULATION_YEAR: int = 2025


def _build_calendar(year: int) -> tuple[list[date], list[date], list[date]]:
    """Construit les jours ouvrés, week-ends et fins de mois ouvrées."""
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    all_days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    weekdays = [d for d in all_days if d.weekday() < 5]
    weekends = [d for d in all_days if d.weekday() >= 5]
    month_end_weekdays = [d for d in weekdays if d.day >= 26]
    return weekdays, weekends, month_end_weekdays


def _random_time(
    rng: np.random.Generator, *, off_hours: bool = False
) -> str:
    """Génère une heure de saisie HH:MM:SS (horaires bureau ou hors horaires)."""
    if off_hours:
        hour = int(rng.choice([0, 1, 2, 3, 4, 5, 20, 21, 22, 23]))
    else:
        hour = int(rng.integers(8, 19))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def _make_line(
    account_code: str,
    debit: float = 0.0,
    credit: float = 0.0,
) -> dict[str, Any]:
    """Crée une ligne d'écriture conforme au référentiel PCGM."""
    if account_code not in PCGM_ACCOUNTS:
        raise ValueError(f"Compte PCGM non référencé : {account_code}")
    return {
        "Account_Code": account_code,
        "Account_Label": PCGM_ACCOUNTS[account_code],
        "Account_Class": int(account_code[0]),
        "Debit": round(float(debit), 2),
        "Credit": round(float(credit), 2),
    }


def _generate_normal_payroll_entries(
    rng: np.random.Generator, weekdays: list[date]
) -> list[dict[str, Any]]:
    """Génère 12 écritures mensuelles simplifiées de paie (une par mois)."""
    entries: list[dict[str, Any]] = []
    for month in range(1, 13):
        month_days = [d for d in weekdays if d.month == month]
        posting_date = month_days[-1]
        gross = round(float(rng.uniform(75_000, 95_000)), 2)
        cnss_part = round(gross * SIMPLIFIED_CNSS_RATE, 2)
        net_salary = round(gross - cnss_part, 2)

        entries.append(
            {
                "Posting_Date": posting_date,
                "Document_Date": posting_date,
                "Entry_Time": _random_time(rng),
                "Journal_Code": "PAIE",
                "Description": f"Centralisation paie mensuelle simplifiée {posting_date:%Y-%m}",
                "User_ID": "USR-05",
                "Is_Manual": 0,
                "Reversal_Flag": 0,
                "Counterparty_ID": "",
                "Scenario_Label": "NORMAL",
                "Is_Injected_Flag": 0,
                "Lines": [
                    _make_line("6171", debit=gross),
                    _make_line("4432", credit=net_salary),
                    _make_line("4441", credit=cnss_part),
                ],
            }
        )
    return entries


def _generate_normal_entry(
    rng: np.random.Generator, weekdays: list[date]
) -> dict[str, Any]:
    """Génère une écriture comptable habituelle en partie double."""
    entry_types = (
        "ACH_MARCHANDISES",
        "ACH_FOURNITURES",
        "ACH_LOYER",
        "VTE_MARCHANDISES",
        "VTE_PRODUITS",
        "BQ_REGLEMENT_FRN",
        "BQ_ENCAISSEMENT_CLI",
        "CAI_PETIT_ACHAT",
        "OD_REGULARISATION",
    )
    probs = (0.25, 0.17, 0.03, 0.23, 0.08, 0.09, 0.08, 0.04, 0.03)
    entry_type = str(rng.choice(entry_types, p=probs))

    posting_date = weekdays[int(rng.integers(0, len(weekdays)))]
    doc_lag = int(
        rng.choice([0, 1, 2, 3, 4, 6, 9], p=[0.35, 0.25, 0.15, 0.10, 0.06, 0.05, 0.04])
    )
    document_date = posting_date - timedelta(days=doc_lag)
    # Bruit réaliste : ~2% des saisies normales surviennent légèrement tard
    entry_time = (
        "19:15:00" if rng.random() < 0.02 else _random_time(rng, off_hours=False)
    )
    user_id = (
        PRIVILEGED_OR_TEMP_USER
        if rng.random() < 0.015
        else str(rng.choice(REGULAR_USERS))
    )
    is_manual = 0
    reversal_flag = 0
    counterparty = ""

    if entry_type == "ACH_MARCHANDISES":
        ht = round(float(np.clip(rng.lognormal(mean=9.0, sigma=0.65), 800, 65_000)), 2)
        tva = round(ht * TVA_STANDARD_RATE, 2)
        ttc = round(ht + tva, 2)
        counterparty = str(rng.choice(SUPPLIERS))
        journal = "ACH"
        desc = f"Achat marchandises facture {counterparty}"
        is_manual = int(rng.random() < 0.12)
        lines = [
            _make_line("6111", debit=ht),
            _make_line("34552", debit=tva),
            _make_line("4411", credit=ttc),
        ]
    elif entry_type == "ACH_FOURNITURES":
        ht = round(float(np.clip(rng.lognormal(mean=7.6, sigma=0.60), 250, 18_000)), 2)
        tva = round(ht * TVA_STANDARD_RATE, 2)
        ttc = round(ht + tva, 2)
        counterparty = str(rng.choice(SUPPLIERS))
        journal = "ACH"
        desc = f"Achat fournitures consommables {counterparty}"
        is_manual = int(rng.random() < 0.18)
        lines = [
            _make_line("6122", debit=ht),
            _make_line("34552", debit=tva),
            _make_line("4411", credit=ttc),
        ]
    elif entry_type == "ACH_LOYER":
        # Montant fixe arrondi légitime (génère des faux positifs réalistes)
        amount = float(rng.choice([12_000, 15_000, 18_000]))
        counterparty = "FRN-001"
        journal = "ACH"
        desc = "Loyer local mensuel (simplifié hors TVA)"
        is_manual = 0
        lines = [
            _make_line("6131", debit=amount),
            _make_line("4411", credit=amount),
        ]
    elif entry_type == "VTE_MARCHANDISES":
        ht = round(float(np.clip(rng.lognormal(mean=9.2, sigma=0.70), 1_000, 80_000)), 2)
        tva = round(ht * TVA_STANDARD_RATE, 2)
        ttc = round(ht + tva, 2)
        counterparty = str(rng.choice(CLIENTS))
        journal = "VTE"
        desc = f"Facture vente marchandises {counterparty}"
        lines = [
            _make_line("3421", debit=ttc),
            _make_line("7111", credit=ht),
            _make_line("4455", credit=tva),
        ]
    elif entry_type == "VTE_PRODUITS":
        ht = round(float(np.clip(rng.lognormal(mean=9.4, sigma=0.65), 1_500, 90_000)), 2)
        tva = round(ht * TVA_STANDARD_RATE, 2)
        ttc = round(ht + tva, 2)
        counterparty = str(rng.choice(CLIENTS))
        journal = "VTE"
        desc = f"Facture vente biens produits {counterparty}"
        lines = [
            _make_line("3421", debit=ttc),
            _make_line("7121", credit=ht),
            _make_line("4455", credit=tva),
        ]
    elif entry_type == "BQ_REGLEMENT_FRN":
        amount = round(float(np.clip(rng.lognormal(mean=9.1, sigma=0.65), 600, 75_000)), 2)
        counterparty = str(rng.choice(SUPPLIERS))
        journal = "BQ"
        desc = f"Virement règlement fournisseur {counterparty}"
        lines = [
            _make_line("4411", debit=amount),
            _make_line("5141", credit=amount),
        ]
    elif entry_type == "BQ_ENCAISSEMENT_CLI":
        amount = round(float(np.clip(rng.lognormal(mean=9.3, sigma=0.70), 800, 95_000)), 2)
        counterparty = str(rng.choice(CLIENTS))
        journal = "BQ"
        desc = f"Encaissement virement client {counterparty}"
        lines = [
            _make_line("5141", debit=amount),
            _make_line("3421", credit=amount),
        ]
    elif entry_type == "CAI_PETIT_ACHAT":
        amount = round(float(rng.uniform(150, 1_800)), 2)
        counterparty = str(rng.choice(SUPPLIERS))
        journal = "CAI"
        desc = f"Menues fournitures réglées en espèces {counterparty}"
        is_manual = int(rng.random() < 0.35)
        lines = [
            _make_line("6122", debit=amount),
            _make_line("5161", credit=amount),
        ]
    else:  # OD_REGULARISATION
        amount = round(float(rng.uniform(500, 12_000)), 2)
        journal = "OD"
        is_manual = 1
        counterparty = str(rng.choice(SUPPLIERS))
        if rng.random() < 0.35:
            desc = "Acquisition matériel informatique (simplifiée HT)"
            lines = [
                _make_line("2355", debit=amount),
                _make_line("4411", credit=amount),
            ]
        else:
            desc = "Régularisation de charges constatées / FNP simplifiée"
            lines = [
                _make_line("6122", debit=amount),
                _make_line("4411", credit=amount),
            ]

    return {
        "Posting_Date": posting_date,
        "Document_Date": document_date,
        "Entry_Time": entry_time,
        "Journal_Code": journal,
        "Description": desc,
        "User_ID": user_id,
        "Is_Manual": is_manual,
        "Reversal_Flag": reversal_flag,
        "Counterparty_ID": counterparty,
        "Scenario_Label": "NORMAL",
        "Is_Injected_Flag": 0,
        "Lines": lines,
    }


def _generate_anomaly_entries(
    rng: np.random.Generator,
    weekdays: list[date],
    weekends: list[date],
    month_end_weekdays: list[date],
) -> list[dict[str, Any]]:
    """Injecte 90 scénarios inhabituels documentés (cibles de revue d'audit)."""
    scenarios: list[tuple[str, int]] = [
        ("WEEKEND_POSTING", 18),
        ("DIRECT_CHARGE_TO_BANK", 18),
        ("ROUND_HIGH_AMOUNT", 16),
        ("BACKDATED_ENTRY", 14),
        ("MANUAL_OD_REVERSAL", 12),
        ("HIGH_CASH_PAYMENT", 12),
    ]

    entries: list[dict[str, Any]] = []
    for scenario, count in scenarios:
        for _ in range(count):
            user_id = (
                PRIVILEGED_OR_TEMP_USER
                if rng.random() < 0.45
                else str(rng.choice(REGULAR_USERS))
            )
            supplier = str(rng.choice(SUPPLIERS))
            reversal_flag = 0
            is_manual = 1

            if scenario == "WEEKEND_POSTING":
                posting_date = weekends[int(rng.integers(0, len(weekends)))]
                document_date = posting_date - timedelta(days=int(rng.integers(0, 5)))
                entry_time = _random_time(rng, off_hours=bool(rng.random() < 0.7))
                amount = round(float(rng.uniform(12_000, 68_000)), 2)
                journal = str(rng.choice(["OD", "ACH", "BQ"]))
                desc = f"Saisie week-end à vérifier ({supplier})"
                lines = [
                    _make_line("6122", debit=amount),
                    _make_line("4411", credit=amount),
                ]
            elif scenario == "DIRECT_CHARGE_TO_BANK":
                posting_date = weekdays[int(rng.integers(0, len(weekdays)))]
                document_date = posting_date
                entry_time = _random_time(rng, off_hours=bool(rng.random() < 0.25))
                amount = round(float(rng.uniform(45_000, 145_000)), 2)
                journal = "BQ"
                charge_code = str(rng.choice(["6111", "6122", "6131"]))
                desc = f"Décaissement direct charge sans compte fournisseur ({supplier})"
                lines = [
                    _make_line(charge_code, debit=amount),
                    _make_line("5141", credit=amount),
                ]
            elif scenario == "ROUND_HIGH_AMOUNT":
                posting_date = weekdays[int(rng.integers(0, len(weekdays)))]
                document_date = posting_date - timedelta(days=int(rng.integers(0, 3)))
                entry_time = _random_time(rng, off_hours=bool(rng.random() < 0.3))
                amount = float(rng.choice([50_000, 75_000, 100_000, 120_000, 150_000, 200_000]))
                journal = str(rng.choice(["OD", "ACH", "BQ"]))
                desc = f"Prestation ou régularisation montant rond élevé ({supplier})"
                if journal == "BQ":
                    lines = [
                        _make_line("4411", debit=amount),
                        _make_line("5141", credit=amount),
                    ]
                else:
                    lines = [
                        _make_line("6122", debit=amount),
                        _make_line("4411", credit=amount),
                    ]
            elif scenario == "BACKDATED_ENTRY":
                posting_date = weekdays[int(rng.integers(0, len(weekdays)))]
                lag_days = int(rng.integers(35, 95))
                document_date = posting_date - timedelta(days=lag_days)
                entry_time = _random_time(rng, off_hours=bool(rng.random() < 0.25))
                amount = round(float(rng.uniform(18_000, 92_000)), 2)
                journal = str(rng.choice(["ACH", "OD"]))
                desc = f"Comptabilisation différée pièce ancienne ({supplier})"
                lines = [
                    _make_line("6111", debit=amount),
                    _make_line("4411", credit=amount),
                ]
            elif scenario == "MANUAL_OD_REVERSAL":
                posting_date = month_end_weekdays[
                    int(rng.integers(0, len(month_end_weekdays)))
                ]
                document_date = posting_date - timedelta(days=int(rng.integers(5, 25)))
                entry_time = _random_time(rng, off_hours=True)
                amount = round(float(rng.uniform(25_000, 110_000)), 2)
                journal = "OD"
                reversal_flag = 1
                desc = f"Extourne manuelle fin de période à documenter ({supplier})"
                lines = [
                    _make_line("4411", debit=amount),
                    _make_line("6122", credit=amount),
                ]
            else:  # HIGH_CASH_PAYMENT
                posting_date = weekdays[int(rng.integers(0, len(weekdays)))]
                document_date = posting_date
                entry_time = _random_time(rng, off_hours=False)
                amount = round(float(rng.uniform(12_000, 48_000)), 2)
                journal = "CAI"
                desc = f"Règlement espèces montant élevé hors politique caisse ({supplier})"
                lines = [
                    _make_line("6122", debit=amount),
                    _make_line("5161", credit=amount),
                ]

            entries.append(
                {
                    "Posting_Date": posting_date,
                    "Document_Date": document_date,
                    "Entry_Time": entry_time,
                    "Journal_Code": journal,
                    "Description": desc,
                    "User_ID": user_id,
                    "Is_Manual": is_manual,
                    "Reversal_Flag": reversal_flag,
                    "Counterparty_ID": supplier,
                    "Scenario_Label": scenario,
                    "Is_Injected_Flag": 1,
                    "Lines": lines,
                }
            )
    return entries


def build_synthetic_dataset(
    total_normal_random: int = 1398, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble, trie chronologiquement et numérote le grand journal synthétique."""
    rng = np.random.default_rng(seed)
    weekdays, weekends, month_end_weekdays = _build_calendar(SIMULATION_YEAR)

    raw_entries: list[dict[str, Any]] = []
    raw_entries.extend(_generate_normal_payroll_entries(rng, weekdays))
    for _ in range(total_normal_random):
        raw_entries.append(_generate_normal_entry(rng, weekdays))
    raw_entries.extend(
        _generate_anomaly_entries(rng, weekdays, weekends, month_end_weekdays)
    )

    # Tri chronologique avant attribution des numéros séquentiels d'écriture
    raw_entries.sort(key=lambda e: (e["Posting_Date"], e["Entry_Time"]))

    journal_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(raw_entries, start=1):
        entry_id = f"JRN-{SIMULATION_YEAR}-{idx:05d}"
        posting_date_obj: date = entry["Posting_Date"]
        posting_str = posting_date_obj.isoformat()
        doc_str = entry["Document_Date"].isoformat()
        fiscal_period = posting_date_obj.strftime("%Y-%m")

        for line_idx, line in enumerate(entry["Lines"], start=1):
            journal_rows.append(
                {
                    "Entry_ID": entry_id,
                    "Line_ID": line_idx,
                    "Posting_Date": posting_str,
                    "Document_Date": doc_str,
                    "Entry_Time": entry["Entry_Time"],
                    "Fiscal_Period": fiscal_period,
                    "Journal_Code": entry["Journal_Code"],
                    "Account_Code": line["Account_Code"],
                    "Account_Label": line["Account_Label"],
                    "Account_Class": line["Account_Class"],
                    "Debit": line["Debit"],
                    "Credit": line["Credit"],
                    "Currency": DEFAULT_CURRENCY,
                    "Description": entry["Description"],
                    "User_ID": entry["User_ID"],
                    "Is_Manual": entry["Is_Manual"],
                    "Reversal_Flag": entry["Reversal_Flag"],
                    "Counterparty_ID": entry["Counterparty_ID"],
                }
            )

        label_rows.append(
            {
                "Entry_ID": entry_id,
                "Scenario_Label": entry["Scenario_Label"],
                "Is_Injected_Flag": entry["Is_Injected_Flag"],
            }
        )

    journal_df = pd.DataFrame(journal_rows)
    labels_df = pd.DataFrame(label_rows)
    return journal_df, labels_df


def validate_dataset(journal_df: pd.DataFrame, labels_df: pd.DataFrame) -> None:
    """Contrôles d'intégrité comptable et anti-Data Leakage."""
    forbidden_cols = {"Scenario_Label", "Is_Injected_Flag"}
    overlap = forbidden_cols.intersection(journal_df.columns)
    if overlap:
        raise ValueError(f"Fuite de labels détectée dans journal_df : {overlap}")

    both_positive = ((journal_df["Debit"] > 0) & (journal_df["Credit"] > 0)).any()
    both_zero = ((journal_df["Debit"] == 0) & (journal_df["Credit"] == 0)).any()
    if both_positive or both_zero:
        raise ValueError("Chaque ligne doit avoir soit Débit > 0 soit Crédit > 0.")

    grouped = journal_df.groupby("Entry_ID", as_index=True).agg(
        total_debit=("Debit", "sum"),
        total_credit=("Credit", "sum"),
        n_lines=("Line_ID", "count"),
    )
    if (grouped["n_lines"] < 2).any():
        raise ValueError("Certaines écritures comportent moins de 2 lignes.")

    max_diff = (grouped["total_debit"] - grouped["total_credit"]).abs().max()
    if max_diff > BALANCE_TOLERANCE:
        raise ValueError(
            f"Déséquilibre partie double détecté (écart max = {max_diff:.4f} MAD)."
        )

    if set(grouped.index) != set(labels_df["Entry_ID"]):
        raise ValueError("Incohérence des Entry_ID entre journal et labels d'évaluation.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère le grand journal synthétique PCGM et les labels d'évaluation séparés."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Autorise l'écrasement des fichiers bruts existants.",
    )
    args = parser.parse_args()

    if not args.force and (RAW_JOURNAL_FILE.exists() or EVAL_LABELS_FILE.exists()):
        raise FileExistsError(
            "Des fichiers existent déjà dans data/raw/. Utilisez --force pour régénérer."
        )

    journal_df, labels_df = build_synthetic_dataset()
    validate_dataset(journal_df, labels_df)

    RAW_JOURNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    journal_df.to_csv(RAW_JOURNAL_FILE, index=False, encoding="utf-8")
    labels_df.to_csv(EVAL_LABELS_FILE, index=False, encoding="utf-8")

    n_entries = journal_df["Entry_ID"].nunique()
    n_lines = len(journal_df)
    print("Génération terminée et validée :")
    print(f"  - Écritures générées : {n_entries}")
    print(f"  - Lignes comptables  : {n_lines}")
    print(f"  - Total Débit (MAD)  : {journal_df['Debit'].sum():,.2f}")
    print(f"  - Total Crédit (MAD) : {journal_df['Credit'].sum():,.2f}")
    print(f"  - Journal brut       : {RAW_JOURNAL_FILE}")
    print(f"  - Labels séparés     : {EVAL_LABELS_FILE}")
    print("\nRépartition des scénarios (fichier séparé d'évaluation) :")
    print(labels_df["Scenario_Label"].value_counts().to_string())


if __name__ == "__main__":
    main()