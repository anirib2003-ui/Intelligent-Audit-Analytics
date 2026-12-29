# Rapport d'evaluation finale — Intelligent-Audit-Analytics

> **Date d'execution :** 2026-12-29 19:40 UTC  
> **Population evaluee :** 1,500 ecritures (90 scenarios injectes = 6.00%)  
> **Isolation stricte :** `synthetic_eval_labels.csv` a ete charge uniquement ici, apres la generation des scores.

> **Avertissement methodologique important (Synthetic Rule-Learning Bias) :** les metriques ci-dessous mesurent uniquement la sensibilite face a des anomalies **synthetiques injectees**. Certaines regles metier de controle interne partagent des definitions proches des scenarios simules (week-end, charge directe banque, delai piece). Ces scores ne constituent **pas** une estimation de performance reelle sur fraude comptable en entreprise.

## 1. Comparaison des detecteurs (seuils binaires)

| Systeme | Signales | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest seul (-1) | 75 | 62 | 13 | 28 | 1397 | 82.7% | 68.9% | 75.2% |
| Regles seules (>= 20 pts) | 89 | 87 | 2 | 3 | 1408 | 97.8% | 96.7% | 97.2% |
| Hybride CRITIQUE (>= 70) | 33 | 33 | 0 | 57 | 1410 | 100.0% | 36.7% | 53.7% |
| Hybride ELEVE+CRITIQUE (>= 50) | 73 | 73 | 0 | 17 | 1410 | 100.0% | 81.1% | 89.6% |
| Hybride MODERE+ (>= 35) | 96 | 90 | 6 | 0 | 1404 | 93.8% | 100.0% | 96.8% |

## 2. Qualite du classement (metriques independantes du seuil)

| Score continu | ROC-AUC | PR-AUC |
|---|---:|---:|
| Isolation Forest (iso_anomaly_score) | 0.9827 | 0.8345 |
| Regles brutes (rule_score_raw) | 0.9997 | 0.9934 |
| Hybride (risk_score) | 1.0000 | 0.9999 |

### Capture selon le budget de revue (`Recall@K` / `Precision@K`)

| Score continu | K | Vrais positifs | Precision@K | Recall@K |
|---|---:|---:|---:|---:|
| Isolation Forest (iso_anomaly_score) | 30 | 30 | 100.0% | 33.3% |
| Isolation Forest (iso_anomaly_score) | 50 | 48 | 96.0% | 53.3% |
| Isolation Forest (iso_anomaly_score) | 75 | 62 | 82.7% | 68.9% |
| Isolation Forest (iso_anomaly_score) | 90 | 66 | 73.3% | 73.3% |
| Isolation Forest (iso_anomaly_score) | 100 | 67 | 67.0% | 74.4% |
| Isolation Forest (iso_anomaly_score) | 120 | 71 | 59.2% | 78.9% |
| Regles brutes (rule_score_raw) | 30 | 30 | 100.0% | 33.3% |
| Regles brutes (rule_score_raw) | 50 | 50 | 100.0% | 55.6% |
| Regles brutes (rule_score_raw) | 75 | 73 | 97.3% | 81.1% |
| Regles brutes (rule_score_raw) | 90 | 88 | 97.8% | 97.8% |
| Regles brutes (rule_score_raw) | 100 | 90 | 90.0% | 100.0% |
| Regles brutes (rule_score_raw) | 120 | 90 | 75.0% | 100.0% |
| Hybride (risk_score) | 30 | 30 | 100.0% | 33.3% |
| Hybride (risk_score) | 50 | 50 | 100.0% | 55.6% |
| Hybride (risk_score) | 75 | 75 | 100.0% | 83.3% |
| Hybride (risk_score) | 90 | 89 | 98.9% | 98.9% |
| Hybride (risk_score) | 100 | 90 | 90.0% | 100.0% |
| Hybride (risk_score) | 120 | 90 | 75.0% | 100.0% |

## 3. Taux de capture par scenario synthetique

| Scenario | n | Score ISO moy. | Risk Score moy. | ISO seul (-1) | Regles >= 20 | Hybride >= 50 | Hybride >= 35 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BACKDATED_ENTRY` | 14 | 65.39 | 61.57 | 42.9% | 100.0% | 85.7% | 100.0% |
| `DIRECT_CHARGE_TO_BANK` | 18 | 82.75 | 79.57 | 100.0% | 100.0% | 100.0% | 100.0% |
| `HIGH_CASH_PAYMENT` | 12 | 50.85 | 45.72 | 0.0% | 100.0% | 33.3% | 100.0% |
| `MANUAL_OD_REVERSAL` | 12 | 95.99 | 87.28 | 100.0% | 100.0% | 100.0% | 100.0% |
| `ROUND_HIGH_AMOUNT` | 16 | 86.33 | 61.04 | 100.0% | 81.2% | 87.5% | 100.0% |
| `WEEKEND_POSTING` | 18 | 70.73 | 59.66 | 55.6% | 100.0% | 72.2% | 100.0% |

## 4. Analyse des Faux Positifs (`NORMAL` avec `risk_score >= 50`, total = 0)

- Aucun faux positif au seuil `>= 50`.

## 5. Analyse des Faux Negatifs (scenarios injectes avec `risk_score < 50`, total = 17)

| Entry_ID | Scenario | Journal | Montant (MAD) | Score | Reason Codes |
|---|---|---|---:|---:|---|
| `JRN-2025-00839` | `BACKDATED_ENTRY` | `OD` | 48,908.40 | 49.45 | BACKDATED_ENTRY; RARE_ACCOUNT_PATTERN |
| `JRN-2025-00495` | `WEEKEND_POSTING` | `OD` | 31,186.18 | 48.19 | WEEKEND_POSTING |
| `JRN-2025-01036` | `ROUND_HIGH_AMOUNT` | `OD` | 200,000.00 | 47.07 | ROUND_HIGH_AMOUNT |
| `JRN-2025-00951` | `BACKDATED_ENTRY` | `OD` | 28,975.48 | 46.90 | BACKDATED_ENTRY; RARE_ACCOUNT_PATTERN |
| `JRN-2025-00189` | `WEEKEND_POSTING` | `BQ` | 62,155.08 | 45.30 | WEEKEND_POSTING |
| `JRN-2025-00980` | `HIGH_CASH_PAYMENT` | `CAI` | 20,577.25 | 45.17 | HIGH_CASH_DISBURSEMENT |
| `JRN-2025-01152` | `ROUND_HIGH_AMOUNT` | `OD` | 50,000.00 | 44.98 | ROUND_HIGH_AMOUNT |
| `JRN-2025-00935` | `WEEKEND_POSTING` | `BQ` | 58,894.18 | 44.95 | WEEKEND_POSTING |
| `JRN-2025-00787` | `WEEKEND_POSTING` | `OD` | 15,257.94 | 43.50 | WEEKEND_POSTING |
| `JRN-2025-01328` | `WEEKEND_POSTING` | `BQ` | 12,647.85 | 43.32 | WEEKEND_POSTING |
| `JRN-2025-00383` | `HIGH_CASH_PAYMENT` | `CAI` | 17,542.52 | 41.63 | HIGH_CASH_DISBURSEMENT |
| `JRN-2025-00399` | `HIGH_CASH_PAYMENT` | `CAI` | 22,846.45 | 41.52 | HIGH_CASH_DISBURSEMENT |

## 6. Diagnostic exploratoire : loi de Benford (1er chiffre significatif)

> Ecart absolu moyen (MAD) observe vs theorique : **1.74 points de %**.  
> Note : sur un jeu synthetique genere par lois log-normales bornees et montants fixes, cet indicateur reste strictement descriptif.

| Chiffre | Effectif | Observe (%) | Benford (%) | Ecart absolu (pp) |
|---:|---:|---:|---:|---:|
| 1 | 513 | 34.20% | 30.10% | 4.10 |
| 2 | 232 | 15.47% | 17.61% | 2.14 |
| 3 | 145 | 9.67% | 12.49% | 2.83 |
| 4 | 107 | 7.13% | 9.69% | 2.56 |
| 5 | 114 | 7.60% | 7.92% | 0.32 |
| 6 | 114 | 7.60% | 6.69% | 0.91 |
| 7 | 101 | 6.73% | 5.80% | 0.93 |
| 8 | 85 | 5.67% | 5.12% | 0.55 |
| 9 | 89 | 5.93% | 4.58% | 1.36 |

## 7. Figures generees

- `reports/figures/01_risk_score_distribution.png`
- `reports/figures/02_scenario_recall_comparison.png`
- `reports/figures/03_ranking_curves_and_cm.png`
