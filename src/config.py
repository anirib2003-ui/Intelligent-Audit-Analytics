"""Configuration centrale du projet Intelligent-Audit-Analytics.

Regroupe les chemins du projet, les paramètres de reproductibilité
et les constantes comptables de référence (PCGM / CGNC Maroc).
"""

from pathlib import Path

# Racine du projet calculée dynamiquement depuis l'emplacement de ce fichier
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Arborescence des données (data/raw est strictement en lecture seule)
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

# Autres dossiers du projet
DOCS_DIR: Path = PROJECT_ROOT / "docs"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# Fichiers principaux du pipeline
RAW_JOURNAL_FILE: Path = RAW_DATA_DIR / "journal_entries_raw.csv"
EVAL_LABELS_FILE: Path = RAW_DATA_DIR / "synthetic_eval_labels.csv"
CLEAN_JOURNAL_FILE: Path = PROCESSED_DATA_DIR / "journal_entries_clean.csv"
FEATURES_FILE: Path = PROCESSED_DATA_DIR / "journal_features.csv"
SCORED_ENTRIES_FILE: Path = PROCESSED_DATA_DIR / "audit_risk_scores.csv"

# Reproductibilité des simulations et des modèles Machine Learning
RANDOM_STATE: int = 42

# Constantes comptables de référence (PCGM / Maroc)
DEFAULT_CURRENCY: str = "MAD"
JOURNAL_CODES: tuple[str, ...] = ("ACH", "VTE", "BQ", "CAI", "PAIE", "OD")
BALANCE_TOLERANCE: float = 0.01  # Tolérance d'arrondi Débit / Crédit en MAD

# Seuils métier initiaux pour la priorisation d'audit (à documenter et ajuster)
BUSINESS_HOUR_START: int = 8
BUSINESS_HOUR_END: int = 19
ROUND_AMOUNT_MODULO: int = 1000
HIGH_VALUE_QUANTILE: float = 0.95


def verify_directories() -> dict[str, bool]:
    """Vérifie l'existence des répertoires clés du projet."""
    expected_dirs = {
        "data/raw": RAW_DATA_DIR,
        "data/processed": PROCESSED_DATA_DIR,
        "docs": DOCS_DIR,
        "models": MODELS_DIR,
        "reports": REPORTS_DIR,
    }
    return {name: path.exists() for name, path in expected_dirs.items()}


if __name__ == "__main__":
    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print("Vérification de l'arborescence :")
    for name, exists in verify_directories().items():
        status = "OK" if exists else "MANQUANT"
        print(f"  - {name}: {status}")