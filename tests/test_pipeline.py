"""Tests automatises d'integrite comptable, de non-fuite et de coherence du pipeline."""

from __future__ import annotations

import ast
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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
from src.feature_engineering import MODEL_FEATURE_COLUMNS

FORBIDDEN_LABELS: frozenset[str] = frozenset({"Scenario_Label", "Is_Injected_Flag"})
PIPELINE_MODULES: tuple[str, ...] = (
    "data_processing.py",
    "feature_engineering.py",
    "anomaly_detection.py",
    "risk_scoring.py",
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


def test_anti_leakage_in_pipeline_code() -> None:
    """Verifie qu'aucun module d'entrainement/scoring ne reference les labels."""
    src_dir: Path = PROJECT_ROOT / "src"
    for filename in PIPELINE_MODULES:
        source = (src_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        docs = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = {alias.name for alias in node.names}
                assert "EVAL_LABELS_FILE" not in imported, f"Import interdit dans {filename}"
            if isinstance(node, ast.Name):
                assert node.id != "EVAL_LABELS_FILE", f"Reference interdite dans {filename}"
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docs
            ):
                assert "synthetic_eval_labels.csv" not in node.value, (
                    f"Chemin labels detecte hors docstring dans {filename}"
                )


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