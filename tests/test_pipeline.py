"""Tests automatises d'integrite comptable, de non-fuite et de coherence du pipeline."""

from __future__ import annotations

import ast
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import (
    BALANCE_TOLERANCE,
    CLEAN_JOURNAL_FILE,
    FEATURES_FILE,
    MODELS_DIR,
    PROJECT_ROOT,
    RAW_JOURNAL_FILE,
    SCORED_ENTRIES_FILE,
)
from src.data_processing import audit_journal, load_raw_journal
from src.evaluation import (
    compute_benford_diagnostic,
    compute_ranking_metrics,
    compute_scenario_breakdown,
    load_evaluation_frame,
)
from src.feature_engineering import MODEL_FEATURE_COLUMNS
from src.risk_scoring import _validate_anomaly_input, compute_risk_scores
import src.app_dashboard as app_dashboard

FORBIDDEN_LABELS: frozenset[str] = frozenset({"Scenario_Label", "Is_Injected_Flag"})
PIPELINE_MODULES: tuple[str, ...] = (
    "data_processing.py",
    "feature_engineering.py",
    "anomaly_detection.py",
    "risk_scoring.py",
    "app_dashboard.py",
)


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """Identifie les noeuds ast.Constant correspondant a des docstrings."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _defensive_constant_nodes(tree: ast.AST) -> set[int]:
    """Autorise les constantes de definitions defensives anti-fuite."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            target_name = node.target.id if isinstance(node.target, ast.Name) else ""
            if "FORBIDDEN" in target_name:
                if isinstance(node.value, ast.Call):
                    value_nodes = ast.walk(node.value)
                elif isinstance(node.value, (ast.Set, ast.Tuple, ast.List)):
                    value_nodes = ast.walk(node.value)
                else:
                    value_nodes = ()
                for child in value_nodes:
                    if isinstance(child, ast.Constant) and isinstance(child.value, str):
                        ids.add(id(child))
    return ids


def test_anti_leakage_in_pipeline_code() -> None:
    """Verifie qu'aucun module d'entrainement/scoring ne reference les labels."""
    forbidden_names = frozenset(
        {"EVAL_LABELS_FILE", "Scenario_Label", "Is_Injected_Flag"}
    )
    forbidden_literals = (
        "synthetic_eval_labels.csv",
        "Scenario_Label",
        "Is_Injected_Flag",
    )
    src_dir: Path = PROJECT_ROOT / "src"
    for filename in PIPELINE_MODULES:
        source = (src_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        docs = _docstring_nodes(tree)
        defensive_constants = _defensive_constant_nodes(tree)

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (
                    node.module == "evaluation"
                    or node.module == "src.evaluation"
                    or node.module == "src.config"
                    and "EVAL_LABELS_FILE" in {alias.name for alias in node.names}
                ), f"Import interdit dans {filename}"
                imported = {alias.name for alias in node.names}
                assert forbidden_names.isdisjoint(imported), (
                    f"Import interdit dans {filename}"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in {"evaluation", "src.evaluation"}, (
                        f"Import module interdit dans {filename}"
                    )

            if isinstance(node, ast.Name):
                assert node.id not in forbidden_names, (
                    f"Reference interdite dans {filename}: {node.id}"
                )
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_names, (
                    f"Attribut interdit dans {filename}: {node.attr}"
                )

            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docs or id(node) in defensive_constants:
                    continue
                assert not any(
                    forbidden in node.value for forbidden in forbidden_literals
                ), f"Chaine interdite hors docstring dans {filename}"

            if isinstance(node, ast.JoinedStr):
                if id(node) in docs:
                    continue
                parts = [
                    value.value
                    for value in node.values
                    if isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                ]
                static_text = "".join(parts)
                assert not any(
                    forbidden in static_text for forbidden in forbidden_literals
                ), f"F-string interdite dans {filename}"

            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                try:
                    static_value = ast.literal_eval(node)
                except Exception:
                    static_value = None
                if isinstance(static_value, str):
                    assert not any(
                        forbidden in static_value
                        for forbidden in forbidden_literals
                    ), f"Concatenation interdite dans {filename}"


def test_raw_journal_passes_accounting_audit() -> None:
    """Le journal brut ne contient aucune erreur bloquante ni labels."""
    raw_df = load_raw_journal(RAW_JOURNAL_FILE)
    report = audit_journal(raw_df)
    assert report["schema_valid"] is True
    assert report["errors"] == []
    assert report["max_balance_diff"] <= BALANCE_TOLERANCE
    assert FORBIDDEN_LABELS.isdisjoint(raw_df.columns)


def test_clean_journal_preserves_volume_and_balance() -> None:
    """Le journal nettoye conserve toutes les ecritures et l'equilibre Debit=Credit."""
    raw_df = load_raw_journal(RAW_JOURNAL_FILE)
    clean_df = pd.read_csv(CLEAN_JOURNAL_FILE, dtype={"Entry_ID": "str"}, encoding="utf-8")
    assert len(clean_df) == len(raw_df)
    assert clean_df["Entry_ID"].nunique() == raw_df["Entry_ID"].nunique()
    entry_diff = (
        clean_df.groupby("Entry_ID")["Debit"].sum()
        - clean_df.groupby("Entry_ID")["Credit"].sum()
    ).abs()
    assert float(entry_diff.max()) <= BALANCE_TOLERANCE


def test_features_matrix_is_clean_and_leak_free() -> None:
    """La matrice des features est finie, unique par Entry_ID et sans labels."""
    df = pd.read_csv(FEATURES_FILE, dtype={"Entry_ID": "str"}, encoding="utf-8")
    assert FORBIDDEN_LABELS.isdisjoint(df.columns)
    assert not df["Entry_ID"].duplicated().any()
    matrix = df.loc[:, list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype="float64")
    assert matrix.shape[1] == len(MODEL_FEATURE_COLUMNS)
    assert np.isfinite(matrix).all()


def test_risk_scores_formula_bounds_and_exemption() -> None:
    """Controle la formule hybride, le classement, les reason codes et l'exemption PAIE."""
    df = pd.read_csv(
        SCORED_ENTRIES_FILE,
        dtype={"Entry_ID": "str", "Journal_Code": "str", "reason_codes": "str", "risk_level": "str"},
        keep_default_na=False,
        encoding="utf-8",
    )
    assert FORBIDDEN_LABELS.isdisjoint(df.columns)
    assert not df["Entry_ID"].duplicated().any()
    assert ((df["risk_score"] >= 0.0) & (df["risk_score"] <= 100.0)).all()

    expected = np.minimum(100.0, df["ml_component"] + df["rule_component"])
    assert np.allclose(df["risk_score"], expected, atol=0.02)
    assert df["priority_rank"].tolist() == list(range(1, len(df) + 1))
    assert (df["reason_codes"].str.strip() != "").all()

    # Verification des seuils de niveau
    for _, row in df.iterrows():
        s = float(row["risk_score"])
        lvl = row["risk_level"]
        if s >= 70.0:
            assert lvl == "CRITIQUE"
        elif s >= 50.0:
            assert lvl == "ELEVE"
        elif s >= 35.0:
            assert lvl == "MODERE"
        else:
            assert lvl == "FAIBLE"

    # Exemption documentee pour PAIE
    paie_df = df.loc[df["Journal_Code"] == "PAIE"]
    assert not paie_df.empty
    assert (paie_df["is_known_batch_paie"] == 1).all()
    assert not paie_df["reason_codes"].str.contains("HIGH_AMOUNT_OUTLIER|RARE_ACCOUNT_PATTERN").any()


def test_saved_model_artifact_contents() -> None:
    """Verifie que le pipeline modele serialise contient tous les composants requis."""
    artifact_path = MODELS_DIR / "anomaly_pipeline.joblib"
    assert artifact_path.exists()
    artifact = joblib.load(artifact_path)
    for key in ("scaler", "isolation_forest", "kmeans", "feature_columns"):
        assert key in artifact
    assert tuple(artifact["feature_columns"]) == MODEL_FEATURE_COLUMNS


def test_risk_scoring_empty_and_invalid_inputs() -> None:
    """Valide les entrees vides, textuelles, NaN et hors bornes du risque."""
    with pytest.raises(ValueError):
        _validate_anomaly_input(pd.DataFrame())

    invalid_amount = pd.DataFrame(
        {
            "Journal_Code": ["ACH"],
            "Account_Pair_Signature": ["6111->4411"],
            "Posting_Date": ["2025-01-01"],
            "Entry_Time": ["10:00:00"],
            "User_ID": ["USR-01"],
            "total_amount": ["texte"],
            "direct_charge_to_bank": [0],
            "is_weekend": [0],
            "has_cash_5161_credit": [0],
            "posting_lag_days": [0],
            "reversal_flag": [0],
            "is_manual": [0],
            "is_round_1000": [0],
            "is_off_hours": [0],
            "is_month_end": [0],
            "amount_zscore_journal": [0.0],
            "account_pair_freq": [0.1],
            "user_entry_freq": [0.1],
            "iso_anomaly_score": [50.0],
        }
    )
    with pytest.raises(ValueError):
        compute_risk_scores(invalid_amount)

    invalid_score = invalid_amount.copy()
    invalid_score["total_amount"] = [100.0]
    invalid_score["iso_anomaly_score"] = [np.nan]
    with pytest.raises(ValueError):
        compute_risk_scores(invalid_score)


def test_evaluation_metrics_and_benford() -> None:
    """Verifie les bornes AUC, Recall@K, les scenarios et Benford."""
    eval_df = load_evaluation_frame()
    auc_rows, topk_rows = compute_ranking_metrics(eval_df)
    scenario_df = compute_scenario_breakdown(eval_df)
    benford_df, benford_mad = compute_benford_diagnostic(eval_df)

    for row in auc_rows:
        assert 0.0 <= row["roc_auc"] <= 1.0
        assert 0.0 <= row["pr_auc"] <= 1.0

    for scorer in {row["scorer"] for row in topk_rows}:
        recalls = [
            row["recall_at_k"]
            for row in sorted(topk_rows, key=lambda r: r["k"])
            if row["scorer"] == scorer
        ]
        assert all(a <= b for a, b in zip(recalls, recalls[1:]))

    assert len(scenario_df) == 6
    assert int(scenario_df["n_entries"].sum()) == int(
        eval_df["Is_Injected_Flag"].sum()
    )
    assert benford_df["digit"].tolist() == list(range(1, 10))
    assert np.isclose(benford_df["observed_pct"].sum(), 100.0, atol=0.2)
    assert benford_mad >= 0.0


def test_dashboard_helpers_and_csv_sanitization(tmp_path: Path) -> None:
    """Teste les helpers dashboard, la sanitisation CSV et le chargement garde."""
    assert app_dashboard._sanitize_csv_value("=SUM(A1:A2)").startswith("'")
    assert app_dashboard._sanitize_csv_value("+123").startswith("'")
    assert app_dashboard._sanitize_csv_value("-123").startswith("'")
    assert app_dashboard._sanitize_csv_value("@commande").startswith("'")
    assert app_dashboard._sanitize_csv_value("  =SUM(A1:A2)").startswith("'")
    assert app_dashboard._sanitize_csv_value("Texte normal") == "Texte normal"
    assert app_dashboard._sanitize_csv_value(-15.5) == -15.5

    export_df = pd.DataFrame(
        {
            "Description": ["=SUM(A1:A2)", "Texte normal"],
            "Montant": [-15.5, 42.0],
        }
    )
    csv_bytes = app_dashboard._prepare_csv_export(
        export_df, ["Description", "Montant"]
    )
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "'=SUM(A1:A2)" in csv_text
    assert "-15.5" in csv_text

    scored_loader = app_dashboard.load_scored_entries
    assert hasattr(scored_loader, "__wrapped__")
    scored_loader.__wrapped__(SCORED_ENTRIES_FILE)

    clean_loader = app_dashboard.load_clean_journal
    assert hasattr(clean_loader, "__wrapped__")
    clean_loader.__wrapped__(CLEAN_JOURNAL_FILE)

    scored_df = pd.read_csv(
        SCORED_ENTRIES_FILE,
        dtype={"Entry_ID": "str", "reason_codes": "str"},
        keep_default_na=False,
        encoding="utf-8",
    )
    assert FORBIDDEN_LABELS.isdisjoint(scored_df.columns)
    assert not app_dashboard._count_reason_codes(scored_df).empty

    missing = tmp_path / "fichier_absent.csv"
    try:
        app_dashboard.load_scored_entries.__wrapped__(missing)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("FileNotFoundError attendu pour un fichier absent")