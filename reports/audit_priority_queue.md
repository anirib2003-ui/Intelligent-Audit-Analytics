# File de priorisation d'audit (Risk Scoring hybride) — Intelligent-Audit-Analytics

> **Date d'execution :** 2026-12-29 19:35 UTC  
> **Formule :** `risk_score = min(100, 0.45 * iso_anomaly_score + min(55, somme_regles))`  
> **Seuil dynamique P90 (`ROUND_HIGH_AMOUNT`) :** 30,544.23 MAD  
> **Labels d'evaluation :** **non consultes** (aucun Data Leakage)  
> **Portee :** Prototype d'aide a la priorisation de revue — ne conclut jamais seul a une fraude ou a une erreur.

## 1. Repartition par niveau de priorite

| Niveau | Plage score | Ecritures | Part (%) | Action recommandee |
|---|---|---:|---:|---|
| **CRITIQUE** | 70 - 100 | 33 | 2.20% | Revue prioritaire immediate : verifier piece justificative, approbation et trace de paiement. |
| **ELEVE** | 50 - 69.99 | 40 | 2.67% | Revue ciblee : controler le respect de la procedure interne et la justification de l'atypie. |
| **MODERE** | 35 - 49.99 | 23 | 1.53% | Verification contextuelle sur echantillon selon le budget d'audit. |
| **FAIBLE** | < 35 | 1,404 | 93.60% | Suivi standard (aucune priorisation particuliere). |

## 2. Frequence de declenchement des regles (`Reason Codes`)

| Reason Code | Ecritures touchees | Description metier |
|---|---:|---|
| `OFF_HOURS_POSTING` | 68 | Saisie effectuee hors horaires habituels de bureau |
| `LOW_FREQ_USER` | 61 | Utilisateur peu frequent (< 5% des ecritures) |
| `RARE_ACCOUNT_PATTERN` | 61 | Schema comptable rare (< 2% des ecritures) |
| `HIGH_AMOUNT_OUTLIER` | 47 | Montant atypique dans son journal (z-score >= 2.0) |
| `MONTH_END_MANUAL_OD` | 22 | Operation diverse (OD) manuelle en fin de periode (>= jour 26) |
| `DIRECT_CHARGE_TO_BANK` | 18 | Charge (classe 6) reglee directement par banque (5141) sans compte fournisseur (4411) |
| `ROUND_HIGH_AMOUNT` | 18 | Montant rond (multiple de 1 000 MAD) dans le decile superieur (P90) |
| `WEEKEND_POSTING` | 18 | Ecriture comptabilisee un week-end |
| `BACKDATED_ENTRY` | 14 | Delai piece-saisie > 30 jours |
| `HIGH_CASH_DISBURSEMENT` | 12 | Decaissement en especes (5161) >= seuil interne pedagogique (10,000 MAD) |
| `MANUAL_REVERSAL` | 12 | Extourne / annulation saisie manuellement |

## 3. Synthese par cluster K-Means (comparaison ISO vs Risk Score)

| Cluster | Effectif | Journal dom. | Score ISO moy. | Risk Score moy. | CRITIQUE/ELEVE |
|---:|---:|---|---:|---:|---:|
| 3 | 12 | `OD` | 95.99 | 87.28 | 12 |
| 7 | 18 | `BQ` | 82.75 | 79.57 | 18 |
| 5 | 18 | `BQ` | 70.73 | 59.66 | 13 |
| 2 | 55 | `ACH` | 72.54 | 39.10 | 14 |
| 6 | 12 | `PAIE` | 63.89 | 28.75 | 0 |
| 4 | 60 | `CAI` | 51.16 | 27.97 | 4 |
| 0 | 284 | `BQ` | 31.55 | 16.62 | 12 |
| 1 | 1041 | `ACH` | 15.05 | 7.18 | 0 |

## 4. Top 15 des ecritures prioritaires a revoir

| Rang | Entry_ID | Date | Journal | Montant (MAD) | Score | Niveau | ML / Regles | Reason Codes |
|---:|---|---|---|---:|---:|---|---|---|
| 1 | `JRN-2025-01329` | 2025-11-24 | `BQ` | 144,896.90 | **94.80** | CRITIQUE | 42.8 / 52.0 | DIRECT_CHARGE_TO_BANK; OFF_HOURS_POSTING; HIGH_AMOUNT_OUTLIER; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 2 | `JRN-2025-00948` | 2025-08-19 | `BQ` | 88,823.45 | **92.65** | CRITIQUE | 40.6 / 52.0 | DIRECT_CHARGE_TO_BANK; OFF_HOURS_POSTING; HIGH_AMOUNT_OUTLIER; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 3 | `JRN-2025-01474` | 2025-12-26 | `OD` | 66,073.86 | **92.00** | CRITIQUE | 45.0 / 47.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 4 | `JRN-2025-01346` | 2025-11-27 | `OD` | 101,894.70 | **91.82** | CRITIQUE | 44.8 / 47.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 5 | `JRN-2025-00210` | 2025-02-28 | `OD` | 105,208.98 | **90.93** | CRITIQUE | 43.9 / 47.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 6 | `JRN-2025-00862` | 2025-07-29 | `OD` | 63,141.48 | **90.05** | CRITIQUE | 43.0 / 47.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 7 | `JRN-2025-00473` | 2025-04-30 | `OD` | 39,972.55 | **89.90** | CRITIQUE | 42.9 / 47.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 8 | `JRN-2025-00731` | 2025-06-30 | `BQ` | 74,584.46 | **87.99** | CRITIQUE | 44.0 / 44.0 | DIRECT_CHARGE_TO_BANK; OFF_HOURS_POSTING; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |
| 9 | `JRN-2025-00748` | 2025-07-03 | `BQ` | 137,288.48 | **86.78** | CRITIQUE | 39.8 / 47.0 | DIRECT_CHARGE_TO_BANK; OFF_HOURS_POSTING; HIGH_AMOUNT_OUTLIER; RARE_ACCOUNT_PATTERN |
| 10 | `JRN-2025-00097` | 2025-01-27 | `OD` | 60,496.07 | **86.73** | CRITIQUE | 44.7 / 42.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN |
| 11 | `JRN-2025-00974` | 2025-08-26 | `OD` | 90,517.09 | **85.09** | CRITIQUE | 43.1 / 42.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN |
| 12 | `JRN-2025-00863` | 2025-07-29 | `OD` | 105,806.12 | **84.93** | CRITIQUE | 42.9 / 42.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN |
| 13 | `JRN-2025-00584` | 2025-05-28 | `OD` | 80,721.54 | **84.85** | CRITIQUE | 42.9 / 42.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN |
| 14 | `JRN-2025-00590` | 2025-05-29 | `OD` | 42,195.93 | **84.74** | CRITIQUE | 42.7 / 42.0 | MANUAL_REVERSAL; OFF_HOURS_POSTING; MONTH_END_MANUAL_OD; RARE_ACCOUNT_PATTERN |
| 15 | `JRN-2025-00890` | 2025-08-06 | `BQ` | 75,065.65 | **84.53** | CRITIQUE | 40.5 / 44.0 | DIRECT_CHARGE_TO_BANK; OFF_HOURS_POSTING; RARE_ACCOUNT_PATTERN; LOW_FREQ_USER |

## 5. Notes methodologiques

- Le seuil `CASH_POLICY_THRESHOLD_MAD = 10,000 MAD` est un **parametre interne pedagogique** configurable et ne represente pas une regle fiscale ou legale figee.
- Les ecritures du journal `PAIE` disposent d'une **exemption documentee** (`is_known_batch_paie = 1`) uniquement sur les regles de rarete/montant relatif (`HIGH_AMOUNT_OUTLIER`, `RARE_ACCOUNT_PATTERN`) afin d'eviter de saturer la file avec la paie mensuelle habituelle. Les controles forts (week-end, extourne manuelle, hors horaires, delai > 30 j) restent actifs sur `PAIE`.
- L'evaluation de sensibilite face aux scenarios synthetiques injectes sera conduite separement lors de la phase finale d'evaluation.
