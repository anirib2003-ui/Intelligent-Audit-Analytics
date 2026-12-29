# Synthese de detection d'anomalies (non supervise) — Intelligent-Audit-Analytics

> **Date d'execution :** 2026-12-29 19:33 UTC  
> **Source :** `data/processed/journal_features.csv` (1,500 ecritures, 24 features)  
> **Labels d'evaluation :** **non consultes** (aucun Data Leakage)  
> **Limite :** Les scores mesurent une atypie statistique pour prioriser la revue ; ils ne prouvent ni erreur ni fraude.

## 1. Isolation Forest

| Parametre / Resultat | Valeur |
|---|---|
| Nombre d'arbres (`n_estimators`) | 300 |
| Seuil a priori (`contamination`) | 0.05 (budget revue ~5%, independant du jeu synthetique) |
| Ecritures marquees atypiques (`-1`) | 75 (5.00%) |
| Score `0-100` (Mediane / P95 / Max) | 18.01 / 69.87 / 100.00 |

## 2. Selection du nombre de clusters K-Means (Silhouette Score)

| `k` | Silhouette Score | Inertie | Statut |
|---:|---:|---:|---|
| 3 | 0.3488 | 26,376.00 | - |
| 4 | 0.3500 | 22,920.97 | - |
| 5 | 0.3452 | 20,977.97 | - |
| 6 | 0.3624 | 18,931.60 | - |
| 7 | 0.3316 | 17,374.48 | - |
| 8 | 0.3728 | 15,433.03 | Retenu |

## 3. Profils metier des clusters K-Means

> Note : un petit cluster regroupant uniquement des ecritures inhabituelles peut avoir une distance au centroide faible. La taille du cluster (`share_pct`) doit toujours etre analysee avec le score `Isolation Forest`.

| Cluster | Effectif | Part (%) | Journal dom. | Mediane (MAD) | Score ISO moy. | % ISO=-1 | % WE | % Manuel | % Chg->BQ | % Caisse | % Ext. |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 284 | 18.93 | `BQ` | 9,140.82 | 31.55 | 2.1% | 0.0% | 20.1% | 0.0% | 0.0% | 0.0% |
| 1 | 1041 | 69.40 | `ACH` | 8,175.77 | 15.05 | 0.0% | 0.0% | 7.8% | 0.0% | 0.0% | 0.0% |
| 2 | 55 | 3.67 | `ACH` | 15,000.00 | 72.54 | 52.7% | 0.0% | 29.1% | 0.0% | 0.0% | 0.0% |
| 3 | 12 | 0.80 | `OD` | 67,095.10 | 95.99 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| 4 | 60 | 4.00 | `CAI` | 1,190.79 | 51.16 | 0.0% | 0.0% | 36.7% | 0.0% | 100.0% | 0.0% |
| 5 | 18 | 1.20 | `BQ` | 41,382.04 | 70.73 | 55.6% | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| 6 | 12 | 0.80 | `PAIE` | 89,554.55 | 63.89 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 7 | 18 | 1.20 | `BQ` | 87,154.36 | 82.75 | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.0% |

## 4. Top 10 ecritures les plus atypiques (Isolation Forest)

| Entry_ID | Date | Journal | Montant (MAD) | Score ISO | Cluster | Top ecarts statistiques (z-score) |
|---|---|---|---:|---:|---:|---|
| `JRN-2025-01474` | 2025-12-26 | `OD` | 66,073.86 | 100.00 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-01346` | 2025-11-27 | `OD` | 101,894.70 | 99.59 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-00097` | 2025-01-27 | `OD` | 60,496.07 | 99.40 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-00978` | 2025-08-26 | `OD` | 200,000.00 | 98.51 | 2 | is_round_5000 (z=+7.1), is_round_1000 (z=+5.0), is_off_hours (z=+4.6) |
| `JRN-2025-00731` | 2025-06-30 | `BQ` | 74,584.46 | 97.76 | 7 | direct_charge_to_bank (z=+9.1), is_off_hours (z=+4.6), user_entry_freq (z=-4.5) |
| `JRN-2025-00210` | 2025-02-28 | `OD` | 105,208.98 | 97.63 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-00974` | 2025-08-26 | `OD` | 90,517.09 | 95.75 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-00862` | 2025-07-29 | `OD` | 63,141.48 | 95.67 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-00863` | 2025-07-29 | `OD` | 105,806.12 | 95.41 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
| `JRN-2025-00473` | 2025-04-30 | `OD` | 39,972.55 | 95.33 | 3 | has_class_6_credit (z=+11.1), reversal_flag (z=+11.1), is_off_hours (z=+4.6) |
