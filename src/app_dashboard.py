"""Tableau de bord interactif Streamlit — Intelligent-Audit-Analytics.

Interface opérationnelle d'aide à la priorisation de revue d'audit interne
(PCGM / CGNC) construite exclusivement sur les sorties non supervisées :
  - data/processed/audit_risk_scores.csv
  - data/processed/journal_entries_clean.csv

Règle anti-Data Leakage :
  - Ne charge jamais le fichier séparé des labels d'évaluation.
  - Les figures d'evaluation hors ligne (reports/figures/*.png) sont uniquement
    proposees en lecture optionnelle dans l'onglet Gouvernance.

Lancement :
  streamlit run src/app_dashboard.py
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Garantie d'import du package `src` quel que soit le répertoire de lancement
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLEAN_JOURNAL_FILE, REPORTS_DIR, SCORED_ENTRIES_FILE
from src.risk_scoring import (
    CASH_POLICY_THRESHOLD_MAD,
    CRITICAL_THRESHOLD,
    HIGH_THRESHOLD,
    MAX_RULE_POINTS,
    ML_WEIGHT,
    MODERATE_THRESHOLD,
    RULE_LABELS,
)

FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {"Scenario_Label", "Is_Injected_Flag"}
)
CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r", "\n")
# Valeurs techniques exactes présentes dans audit_risk_scores.csv
LEVEL_ORDER: list[str] = ["CRITIQUE", "ELEVE", "MODERE", "FAIBLE"]
LEVEL_COLORS: dict[str, str] = {
    "CRITIQUE": "#B91C1C",
    "ELEVE": "#EA580C",
    "MODERE": "#CA8A04",
    "FAIBLE": "#2563EB",
}
FIGURES_DIR: Path = REPORTS_DIR / "figures"

SCORED_STRING_COLS: dict[str, str] = {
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
    "risk_level": "str",
    "reason_codes": "str",
    "reason_details": "str",
    "recommended_action": "str",
}

CLEAN_STRING_COLS: dict[str, str] = {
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


def _stretch_kwargs(func: Any) -> dict[str, Any]:
    """Compatibilité propre width='stretch' / use_container_width selon Streamlit."""
    params = inspect.signature(func).parameters
    if "width" in params:
        if "use_container_width" not in params or isinstance(
            params["width"].default, str
        ):
            return {"width": "stretch"}
    return {"use_container_width": True}


def _format_space_float(value: Any) -> str:
    """Formate un nombre avec espace comme séparateur des milliers (2 décimales)."""
    if pd.isna(value):
        return ""
    return f"{float(value):,.2f}".replace(",", " ")


def _format_mad(value: float) -> str:
    """Formate un montant en dirhams marocains."""
    return f"{_format_space_float(value)} MAD"


def _sanitize_csv_value(value: Any) -> Any:
    """Neutralise les cellules texte susceptibles d'etre interpretees comme formules Excel."""
    if isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)):
        return value
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if stripped.startswith(CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def _prepare_csv_export(df: pd.DataFrame, columns: list[str]) -> bytes:
    """Prepare un export CSV Excel avec cellules texte neutralisees."""
    export_df = df.loc[:, columns].copy()
    for col in export_df.columns:
        if not pd.api.types.is_numeric_dtype(export_df[col]):
            export_df[col] = export_df[col].map(_sanitize_csv_value)
    return export_df.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner=False)
def load_scored_entries(path: Path = SCORED_ENTRIES_FILE) -> pd.DataFrame:
    """Charge la file de priorisation en vérifiant l'absence de fuite de labels."""
    df = pd.read_csv(
        path, dtype=SCORED_STRING_COLS, keep_default_na=False, encoding="utf-8"
    )
    leakage = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leakage:
        raise ValueError(
            f"Colonnes de labels interdites détectées dans audit_risk_scores : {leakage}"
        )

    num_cols = (
        "priority_rank",
        "total_amount",
        "amount_zscore_journal",
        "posting_lag_days",
        "is_manual",
        "is_weekend",
        "is_off_hours",
        "is_known_batch_paie",
        "iso_anomaly_score",
        "iso_is_anomaly",
        "cluster_id",
        "cluster_size",
        "cluster_share_pct",
        "ml_component",
        "rule_score_raw",
        "rule_component",
        "rule_count",
        "risk_score",
    )
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_clean_journal(path: Path = CLEAN_JOURNAL_FILE) -> pd.DataFrame:
    """Charge le journal validé pour afficher le détail Débit/Crédit PCGM."""
    df = pd.read_csv(
        path, dtype=CLEAN_STRING_COLS, keep_default_na=False, encoding="utf-8"
    )
    leakage = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leakage:
        raise ValueError(
            f"Colonnes de labels interdites détectées dans journal_entries_clean : {leakage}"
        )
    for col in ("Line_ID", "Account_Class", "Is_Manual", "Reversal_Flag"):
        df[col] = pd.to_numeric(df[col]).astype("int64")
    for col in ("Debit", "Credit"):
        df[col] = pd.to_numeric(df[col]).astype("float64")
    return df


def _extract_unique_reason_codes(series: pd.Series) -> list[str]:
    """Extrait tous les Reason Codes distincts présents dans le dataset."""
    codes: set[str] = set()
    for cell in series:
        if not cell or cell == "AUCUNE_REGLE":
            continue
        for token in str(cell).split("; "):
            if token.strip():
                codes.add(token.strip())
    return sorted(codes)


def _count_reason_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Compte les occurrences de chaque Reason Code dans le périmètre filtré."""
    counts: dict[str, int] = {}
    for cell in df["reason_codes"]:
        if not cell or cell == "AUCUNE_REGLE":
            continue
        for token in str(cell).split("; "):
            code = token.strip()
            if code:
                counts[code] = counts.get(code, 0) + 1
    if not counts:
        return pd.DataFrame(columns=["reason_code", "count", "description"])
    rows = [
        {
            "reason_code": code,
            "count": cnt,
            "description": RULE_LABELS.get(code, code),
        }
        for code, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    ]
    return pd.DataFrame(rows)


def _render_missing_data_guide() -> None:
    st.error("Les fichiers de données traités sont introuvables en local.")
    st.markdown(
        """
        Les fichiers `data/raw/*` et `data/processed/*` sont exclus de Git (`.gitignore`).
        Exécutez d'abord le pipeline dans votre terminal depuis la racine du projet :

        ```powershell
        python -m src.generate_data
        python -m src.data_processing
        python -m src.feature_engineering
        python -m src.anomaly_detection
        python -m src.risk_scoring
        ```
        """
    )


def _apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Construit la barre latérale de filtres et retourne le sous-ensemble."""
    st.sidebar.header("Filtres d'audit")

    selected_levels = st.sidebar.multiselect(
        "Niveau de priorité",
        options=LEVEL_ORDER,
        default=LEVEL_ORDER,
    )
    journal_options = sorted(df["Journal_Code"].unique().tolist())
    selected_journals = st.sidebar.multiselect(
        "Journal comptable",
        options=journal_options,
        default=journal_options,
    )
    period_options = sorted(df["Fiscal_Period"].unique().tolist())
    selected_periods = st.sidebar.multiselect(
        "Période fiscale",
        options=period_options,
        default=period_options,
    )
    min_score = st.sidebar.slider(
        "Score de risque minimal",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=1.0,
    )
    all_codes = _extract_unique_reason_codes(df["reason_codes"])
    selected_codes = st.sidebar.multiselect(
        "Filtrer par Reason Code (au moins 1)",
        options=all_codes,
        default=[],
    )
    cluster_options = sorted(df["cluster_id"].dropna().astype(int).unique().tolist())
    selected_clusters = st.sidebar.multiselect(
        "Cluster K-Means",
        options=cluster_options,
        default=cluster_options,
    )
    exclude_paie = st.sidebar.checkbox(
        "Masquer la paie mensuelle (PAIE)",
        value=False,
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Prototype pédagogique (données 100% synthétiques, conformité PCGM/CGNC). "
        "Un score élevé signale une atypie à vérifier — jamais une preuve de fraude."
    )

    mask = (
        df["risk_level"].isin(selected_levels)
        & df["Journal_Code"].isin(selected_journals)
        & df["Fiscal_Period"].isin(selected_periods)
        & (df["risk_score"] >= min_score)
        & df["cluster_id"].astype(int).isin(selected_clusters)
    )
    if exclude_paie:
        mask &= df["is_known_batch_paie"] == 0
    if selected_codes:
        target_set = set(selected_codes)
        code_mask = df["reason_codes"].apply(
            lambda cell: bool(target_set.intersection(str(cell).split("; ")))
        )
        mask &= code_mask

    return (
        df.loc[mask]
        .sort_values(by=["priority_rank"], ascending=True)
        .reset_index(drop=True)
    )


def _render_kpis(filtered_df: pd.DataFrame, total_entries: int) -> None:
    """Affiche le bandeau de KPIs opérationnels."""
    n_filt = len(filtered_df)
    n_crit = int((filtered_df["risk_level"] == "CRITIQUE").sum())
    n_high = int((filtered_df["risk_level"] == "ELEVE").sum())
    avg_score = float(filtered_df["risk_score"].mean()) if n_filt > 0 else 0.0
    exposed_amount = float(
        filtered_df.loc[
            filtered_df["risk_level"].isin(["CRITIQUE", "ELEVE"]), "total_amount"
        ].sum()
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Écritures affichées",
        f"{n_filt:,} / {total_entries:,}".replace(",", " "),
    )
    c2.metric("CRITIQUE (>= 70)", f"{n_crit}")
    c3.metric("ÉLEVÉ (50 - 69.99)", f"{n_high}")
    c4.metric("Score moyen", f"{avg_score:.2f} / 100")
    c5.metric("Montant CRITIQUE+ÉLEVÉ", _format_mad(exposed_amount))


def _render_priority_tab(
    filtered_df: pd.DataFrame, clean_df: pd.DataFrame
) -> None:
    """Onglet 1 : File de revue triée, export CSV et drill-down Débit/Crédit."""
    st.subheader("File de priorisation des écritures")

    display_cols = [
        "priority_rank",
        "Entry_ID",
        "Posting_Date",
        "Journal_Code",
        "User_ID",
        "total_amount",
        "risk_score",
        "risk_level",
        "ml_component",
        "rule_component",
        "cluster_id",
        "reason_codes",
        "recommended_action",
    ]
    export_cols = display_cols + [
        "Document_Date",
        "Entry_Time",
        "Counterparty_ID",
        "Account_Pair_Signature",
        "iso_anomaly_score",
        "top_z_drivers",
        "reason_details",
        "Description",
    ]

    top_row_left, top_row_right = st.columns([3, 1])
    top_row_left.caption(
        "Triée par ordre de priorité décroissant (score hybride, nombre de règles, montant)."
    )
    csv_bytes = _prepare_csv_export(filtered_df, export_cols)
    top_row_right.download_button(
        label="Exporter CSV (Excel)",
        data=csv_bytes,
        file_name="file_de_revue_audit.csv",
        mime="text/csv",
    )

    styled_queue = filtered_df[display_cols].style.format(
        {
            "total_amount": _format_space_float,
            "risk_score": "{:.2f}",
            "ml_component": "{:.2f}",
            "rule_component": "{:.2f}",
        }
    )
    st.dataframe(
        styled_queue,
        hide_index=True,
        column_config={
            "priority_rank": st.column_config.NumberColumn("Rang", format="%d"),
            "total_amount": "Montant (MAD)",
            "risk_score": "Risk Score",
            "ml_component": "ML (max 45)",
            "rule_component": "Règles (max 55)",
            "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
            "reason_codes": st.column_config.TextColumn("Reason Codes", width="large"),
            "recommended_action": st.column_config.TextColumn(
                "Action recommandée", width="large"
            ),
        },
        **_stretch_kwargs(st.dataframe),
    )

    st.markdown("### Inspection détaillée d'une écriture — Drill-down PCGM")
    entry_options = filtered_df["Entry_ID"].tolist()
    selected_entry_id = st.selectbox(
        "Sélectionnez un Entry_ID à inspecter",
        options=entry_options,
        index=0,
    )
    row = filtered_df.loc[filtered_df["Entry_ID"] == selected_entry_id].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Score", f"{float(row['risk_score']):.2f} ({row['risk_level']})")
    m2.metric("Contribution ML", f"{float(row['ml_component']):.2f} / 45")
    m3.metric("Contribution Règles", f"{float(row['rule_component']):.2f} / 55")
    m4.metric("Montant écriture", _format_mad(float(row["total_amount"])))

    left_info, right_info = st.columns(2)
    with left_info:
        tiers_txt = (
            row["Counterparty_ID"]
            if row["Counterparty_ID"]
            else "(aucun tiers — paie centralisée)"
        )
        manuel_txt = "Oui" if int(row["is_manual"]) == 1 else "Non"
        st.markdown(
            f"""
            **Métadonnées de saisie**
            * **Date comptable / pièce :** `{row['Posting_Date']}` / `{row['Document_Date']}` (écart : `{int(row['posting_lag_days'])} j`)
            * **Heure / Journal :** `{row['Entry_Time']}` | `{row['Journal_Code']}` | Manuel : `{manuel_txt}`
            * **Utilisateur / Tiers :** `{row['User_ID']}` | `{tiers_txt}`
            * **Signature comptable :** `{row['Account_Pair_Signature']}` (Cluster `{int(row['cluster_id'])}`)
            * **Libellé :** {row['Description']}
            """
        )
    with right_info:
        st.markdown(
            f"""
            **Explicabilité & action d'audit**
            * **Reason Codes :** `{row['reason_codes']}`
            * **Détails règles :** {row['reason_details']}
            * **Score Isolation Forest :** `{float(row['iso_anomaly_score']):.2f} / 100` (`top_z_drivers` : `{row['top_z_drivers']}`)
            * **Action recommandée :** {row['recommended_action']}
            """
        )

    lines_df = (
        clean_df.loc[clean_df["Entry_ID"] == selected_entry_id]
        .sort_values("Line_ID")
        .reset_index(drop=True)
    )
    total_debit = float(lines_df["Debit"].sum())
    total_credit = float(lines_df["Credit"].sum())
    balance_diff = abs(total_debit - total_credit)

    st.caption(
        f"Détail des lignes du livre journal ({len(lines_df)} lignes) — "
        f"Total Débit : {_format_mad(total_debit)} | "
        f"Total Crédit : {_format_mad(total_credit)} | "
        f"Écart partie double : {balance_diff:.4f} MAD"
    )
    lines_cols = [
        "Line_ID",
        "Account_Code",
        "Account_Class",
        "Account_Label",
        "Debit",
        "Credit",
        "Counterparty_ID",
        "Description",
    ]
    styled_lines = lines_df[lines_cols].style.format(
        {"Debit": _format_space_float, "Credit": _format_space_float}
    )
    st.dataframe(
        styled_lines,
        hide_index=True,
        column_config={
            "Line_ID": st.column_config.NumberColumn("Ligne", format="%d"),
            "Account_Class": st.column_config.NumberColumn("Classe", format="%d"),
            "Debit": "Débit (MAD)",
            "Credit": "Crédit (MAD)",
        },
        **_stretch_kwargs(st.dataframe),
    )


def _render_analytics_tab(filtered_df: pd.DataFrame) -> None:
    """Onglet 2 : Distribution, complémentarité ML vs Règles et Reason Codes."""
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribution du Risk Score")
        fig_hist = px.histogram(
            filtered_df,
            x="risk_score",
            color="risk_level",
            nbins=30,
            category_orders={"risk_level": LEVEL_ORDER},
            color_discrete_map=LEVEL_COLORS,
            labels={"risk_score": "Risk Score (0 - 100)", "count": "Écritures"},
        )
        for thresh, color, label in (
            (MODERATE_THRESHOLD, "#CA8A04", "35"),
            (HIGH_THRESHOLD, "#EA580C", "50"),
            (CRITICAL_THRESHOLD, "#B91C1C", "70"),
        ):
            fig_hist.add_vline(
                x=thresh,
                line_dash="dash",
                line_color=color,
                annotation_text=f"Seuil {label}",
                annotation_position="top",
            )
        fig_hist.update_layout(barmode="stack", height=380, legend_title_text="Niveau")
        st.plotly_chart(fig_hist, **_stretch_kwargs(st.plotly_chart))

    with col2:
        st.subheader("Complémentarité ML vs Règles métier")
        fig_scatter = px.scatter(
            filtered_df,
            x="iso_anomaly_score",
            y="rule_component",
            color="risk_level",
            size=np.clip(filtered_df["total_amount"], 100, 150000),
            size_max=18,
            category_orders={"risk_level": LEVEL_ORDER},
            color_discrete_map=LEVEL_COLORS,
            hover_data={
                "Entry_ID": True,
                "Posting_Date": True,
                "Journal_Code": True,
                "User_ID": True,
                "total_amount": ":,.2f",
                "risk_score": ":.2f",
                "reason_codes": True,
            },
            labels={
                "iso_anomaly_score": "Score Isolation Forest (0 - 100)",
                "rule_component": f"Score Règles plafonné (0 - {int(MAX_RULE_POINTS)})",
            },
        )
        fig_scatter.update_layout(height=380, legend_title_text="Niveau")
        st.plotly_chart(fig_scatter, **_stretch_kwargs(st.plotly_chart))

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Fréquence des Reason Codes")
        rc_df = _count_reason_codes(filtered_df)
        if rc_df.empty:
            st.info("Aucun Reason Code déclenché dans le périmètre filtré.")
        else:
            fig_rc = px.bar(
                rc_df.sort_values("count", ascending=True),
                x="count",
                y="reason_code",
                orientation="h",
                hover_data={"description": True},
                labels={"count": "Écritures touchées", "reason_code": ""},
                color_discrete_sequence=["#1D4ED8"],
            )
            fig_rc.update_layout(height=380)
            st.plotly_chart(fig_rc, **_stretch_kwargs(st.plotly_chart))

    with col4:
        st.subheader("Répartition des priorités par journal")
        j_df = (
            filtered_df.groupby(["Journal_Code", "risk_level"], as_index=False)
            .size()
            .rename(columns={"size": "n_entries"})
        )
        fig_j = px.bar(
            j_df,
            x="Journal_Code",
            y="n_entries",
            color="risk_level",
            category_orders={"risk_level": LEVEL_ORDER},
            color_discrete_map=LEVEL_COLORS,
            labels={"Journal_Code": "Journal", "n_entries": "Nombre d'écritures"},
        )
        fig_j.update_layout(barmode="stack", height=380, legend_title_text="Niveau")
        st.plotly_chart(fig_j, **_stretch_kwargs(st.plotly_chart))


def _render_clusters_tab(filtered_df: pd.DataFrame) -> None:
    """Onglet 3 : Profils K-Means, évolution mensuelle et activité utilisateurs."""
    st.subheader("Profils des clusters K-Means (périmètre filtré)")

    cluster_df = (
        filtered_df.groupby("cluster_id", as_index=False)
        .agg(
            n_entries=("Entry_ID", "count"),
            dominant_journal=("Journal_Code", lambda s: str(s.mode().iloc[0])),
            median_amount_mad=("total_amount", "median"),
            mean_iso_score=("iso_anomaly_score", "mean"),
            mean_risk_score=("risk_score", "mean"),
            n_crit_high=(
                "risk_level",
                lambda s: int(s.isin(["CRITIQUE", "ELEVE"]).sum()),
            ),
        )
        .sort_values("mean_risk_score", ascending=False)
        .reset_index(drop=True)
    )
    cluster_df["share_pct"] = (
        cluster_df["n_entries"] / len(filtered_df) * 100.0
    ).round(2)

    cluster_cols = [
        "cluster_id",
        "n_entries",
        "share_pct",
        "dominant_journal",
        "median_amount_mad",
        "mean_iso_score",
        "mean_risk_score",
        "n_crit_high",
    ]
    styled_clusters = cluster_df[cluster_cols].style.format(
        {
            "share_pct": "{:.2f}",
            "median_amount_mad": _format_space_float,
            "mean_iso_score": "{:.2f}",
            "mean_risk_score": "{:.2f}",
        }
    )
    st.dataframe(
        styled_clusters,
        hide_index=True,
        column_config={
            "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
            "n_entries": st.column_config.NumberColumn("Effectif", format="%d"),
            "share_pct": "Part (%)",
            "median_amount_mad": "Médiane (MAD)",
            "mean_iso_score": "ISO moy.",
            "mean_risk_score": "Risk Score moy.",
            "n_crit_high": st.column_config.NumberColumn("CRITIQUE/ÉLEVÉ", format="%d"),
        },
        **_stretch_kwargs(st.dataframe),
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Comparaison ISO vs Risk Score par cluster")
        melted = cluster_df.assign(
            cluster_label="C" + cluster_df["cluster_id"].astype(str)
        ).melt(
            id_vars=["cluster_label"],
            value_vars=["mean_iso_score", "mean_risk_score"],
            var_name="indicateur",
            value_name="score_moyen",
        )
        melted["indicateur"] = melted["indicateur"].map(
            {
                "mean_iso_score": "Score ISO moyen",
                "mean_risk_score": "Risk Score hybride moyen",
            }
        )
        fig_cl = px.bar(
            melted,
            x="cluster_label",
            y="score_moyen",
            color="indicateur",
            barmode="group",
            labels={"cluster_label": "Cluster", "score_moyen": "Score moyen (0 - 100)"},
            color_discrete_sequence=["#0F766E", "#1D4ED8"],
        )
        fig_cl.update_layout(height=360, legend_title_text="")
        st.plotly_chart(fig_cl, **_stretch_kwargs(st.plotly_chart))

    with col2:
        st.subheader("Alertes mensuelles (CRITIQUE + ÉLEVÉ)")
        monthly_df = (
            filtered_df.assign(
                is_crit_high=filtered_df["risk_level"]
                .isin(["CRITIQUE", "ELEVE"])
                .astype("int64")
            )
            .groupby("Fiscal_Period", as_index=False)
            .agg(
                total_entries=("Entry_ID", "count"),
                crit_high_entries=("is_crit_high", "sum"),
                mean_risk=("risk_score", "mean"),
            )
            .sort_values("Fiscal_Period")
        )
        fig_m = px.bar(
            monthly_df,
            x="Fiscal_Period",
            y="crit_high_entries",
            hover_data={"total_entries": True, "mean_risk": ":.2f"},
            labels={
                "Fiscal_Period": "Période fiscale",
                "crit_high_entries": "Écritures CRITIQUE/ÉLEVÉ",
            },
            color_discrete_sequence=["#DC2626"],
        )
        fig_m.update_layout(height=360)
        st.plotly_chart(fig_m, **_stretch_kwargs(st.plotly_chart))

    st.subheader("Activité et profil de risque par utilisateur (User_ID)")
    user_df = (
        filtered_df.assign(
            is_crit_high=filtered_df["risk_level"]
            .isin(["CRITIQUE", "ELEVE"])
            .astype("int64")
        )
        .groupby("User_ID", as_index=False)
        .agg(
            n_entries=("Entry_ID", "count"),
            n_crit_high=("is_crit_high", "sum"),
            mean_risk=("risk_score", "mean"),
            total_amount_mad=("total_amount", "sum"),
        )
        .sort_values(["n_crit_high", "mean_risk"], ascending=[False, False])
        .reset_index(drop=True)
    )
    user_df["pct_crit_high"] = (
        user_df["n_crit_high"] / user_df["n_entries"] * 100.0
    ).round(2)

    user_cols = [
        "User_ID",
        "n_entries",
        "n_crit_high",
        "pct_crit_high",
        "mean_risk",
        "total_amount_mad",
    ]
    styled_users = user_df[user_cols].style.format(
        {
            "pct_crit_high": "{:.2f}",
            "mean_risk": "{:.2f}",
            "total_amount_mad": _format_space_float,
        }
    )
    st.dataframe(
        styled_users,
        hide_index=True,
        column_config={
            "n_entries": st.column_config.NumberColumn("Écritures", format="%d"),
            "n_crit_high": st.column_config.NumberColumn("CRITIQUE/ÉLEVÉ", format="%d"),
            "pct_crit_high": "% Prioritaires",
            "mean_risk": "Risk Score moy.",
            "total_amount_mad": "Volume (MAD)",
        },
        **_stretch_kwargs(st.dataframe),
    )


def _render_governance_tab() -> None:
    """Onglet 4 : Gouvernance, formule, limites et figures hors ligne."""
    st.subheader("Gouvernance méthodologique & garde-fous")
    st.markdown(
        f"""
        * **Formule du score hybride :** `risk_score = min(100, {ML_WEIGHT:.2f} × iso_anomaly_score + min({MAX_RULE_POINTS:.0f}, somme_regles))`
        * **Niveaux de priorité :** `CRITIQUE >= {CRITICAL_THRESHOLD:.0f}` | `ÉLEVÉ >= {HIGH_THRESHOLD:.0f}` | `MODÉRÉ >= {MODERATE_THRESHOLD:.0f}` | `FAIBLE < {MODERATE_THRESHOLD:.0f}`
        * **Isolation stricte anti-Data Leakage :** ce tableau de bord lit uniquement `audit_risk_scores.csv` et `journal_entries_clean.csv`. Le fichier de labels d'évaluation séparés n'est jamais chargé ici.
        * **Seuil de caisse pédagogique :** `CASH_POLICY_THRESHOLD_MAD = {_format_space_float(CASH_POLICY_THRESHOLD_MAD)[:-3]} MAD` (paramètre interne configurable, non une prescription légale ou fiscale figée).
        * **Exemption documentée `PAIE` :** la centralisation mensuelle de la paie est exemptée uniquement des règles de rareté/montant relatif (`HIGH_AMOUNT_OUTLIER`, `RARE_ACCOUNT_PATTERN`) ; les contrôles forts (week-end, hors horaires, extourne manuelle, délai > 30 j) restent actifs.
        * **Limites honnêtes :** données 100% synthétiques, mode batch rétrospectif sur un exercice clos, et risque de *Synthetic Rule-Learning Bias* dans l'évaluation hors ligne.
        """
    )

    with st.expander("Figures d'évaluation hors ligne (générées par src/evaluation.py)"):
        st.caption(
            "Section informative en lecture seule : les métriques représentent la sensibilité "
            "sur des scénarios synthétiques injectés, pas une performance sur fraude réelle."
        )
        figure_specs = (
            (
                "01_risk_score_distribution.png",
                "Distribution du Risk Score (NORMAL vs Scénarios injectés)",
            ),
            (
                "02_scenario_recall_comparison.png",
                "Taux de capture par scénario synthétique",
            ),
            (
                "03_ranking_curves_and_cm.png",
                "Courbes Precision-Recall et matrice de confusion",
            ),
        )
        found_any = False
        for filename, caption in figure_specs:
            fig_path = FIGURES_DIR / filename
            if fig_path.exists():
                found_any = True
                st.image(str(fig_path), caption=caption, **_stretch_kwargs(st.image))
        if not found_any:
            st.info(
                "Aucune figure trouvée dans `reports/figures/`. Exécutez `python -m src.evaluation` pour les générer."
            )

    st.markdown(
        """
        **Rapports Markdown disponibles dans le dépôt :**
        * `reports/data_audit_report.md` — Audit qualité et équilibre partie double
        * `reports/anomaly_detection_summary.md` — Résultats `Isolation Forest` et `K-Means`
        * `reports/audit_priority_queue.md` — Synthèse de la file de priorisation
        * `reports/evaluation_report.md` — Évaluation hors ligne séparée
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Intelligent-Audit-Analytics | PCGM",
        page_icon="🔍",
        layout="wide",
    )
    st.title("Intelligent-Audit-Analytics — Poste de revue d'audit interne")
    st.caption(
        "Priorisation explicable des écritures comptables PCGM / CGNC "
        "(Isolation Forest + K-Means + Règles de contrôle interne)"
    )

    if not SCORED_ENTRIES_FILE.exists() or not CLEAN_JOURNAL_FILE.exists():
        _render_missing_data_guide()
        return

    scored_df = load_scored_entries(SCORED_ENTRIES_FILE)
    clean_df = load_clean_journal(CLEAN_JOURNAL_FILE)

    filtered_df = _apply_sidebar_filters(scored_df)
    _render_kpis(filtered_df, total_entries=len(scored_df))

    if filtered_df.empty:
        st.warning("Aucune écriture ne correspond aux filtres sélectionnés.")
        return

    tab_queue, tab_analytics, tab_clusters, tab_gov = st.tabs(
        [
            "File de priorisation",
            "Analyse & Complémentarité ML",
            "Clusters & Comportement",
            "Gouvernance & Rapports",
        ]
    )
    with tab_queue:
        _render_priority_tab(filtered_df, clean_df)
    with tab_analytics:
        _render_analytics_tab(filtered_df)
    with tab_clusters:
        _render_clusters_tab(filtered_df)
    with tab_gov:
        _render_governance_tab()


if __name__ == "__main__":
    main()