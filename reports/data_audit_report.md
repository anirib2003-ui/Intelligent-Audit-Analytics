# Rapport d'audit des donnees — Intelligent-Audit-Analytics

> **Date d'execution :** 2026-12-29 12:45 UTC  
> **Source (lecture seule) :** `data/raw/journal_entries_raw.csv`  
> **Statut du controle :** **VALIDE (0 erreur bloquante)**  
> **Nature des donnees :** Jeu synthétique conforme au PCGM (sans labels d'evaluation).

## 1. Synthese du volume

| Indicateur | Valeur |
|---|---|
| Nombre d'ecritures (`Entry_ID`) | 1,500 |
| Nombre de lignes comptables | 4,053 |
| Periode couverte (`Posting_Date`) | 2025-01-01 -> 2025-12-31 |
| Comptes PCGM mouvements | 15 |
| Utilisateurs distincts | 6 |
| Ecritures manuelles (`Is_Manual = 1`) | 224 |
| Ecritures d'extourne (`Reversal_Flag = 1`) | 12 |
| Total Debit (MAD) | 22,783,213.02 |
| Total Credit (MAD) | 22,783,213.02 |
| Ecart global Debit - Credit (MAD) | 0.0000 |

## 2. Controles d'integrite comptable et qualite

| Controle | Resultat | Statut |
|---|---|---|
| Ecritures desequilibrees (> 0.01 MAD) | 0 (ecart max : 0.0000) | OK |
| Ecritures < 2 lignes | 0 | OK |
| Lignes strictement dupliquees | 0 | OK |
| Cles `(Entry_ID, Line_ID)` dupliquees | 0 | OK |
| `Counterparty_ID` absent (journal `PAIE`, attendu) | 36 | INFO |
| `Counterparty_ID` absent (hors `PAIE`) | 0 | OK |
| Pieces avec `Document_Date > Posting_Date` | 0 | OK |

## 3. Montant par ecriture (calcul sur total Debit de chaque `Entry_ID`)

| Statistique | Montant (MAD) |
|---|---|
| Minimum | 240.38 |
| 25e percentile (Q1) | 4,335.72 |
| Mediane (Q2) | 8,910.33 |
| Moyenne | 15,188.81 |
| 95e percentile (P95) | 56,388.71 |
| Maximum | 200,000.00 |

## 4. Repartition des ecritures par journal

| Journal | Nombre d'ecritures |
|---|---|
| `ACH` | 641 |
| `VTE` | 457 |
| `BQ` | 258 |
| `OD` | 72 |
| `CAI` | 60 |
| `PAIE` | 12 |

## 5. Top 6 comptes PCGM les plus mouvementes

| Compte | Intitule PCGM | Lignes | Total Debit (MAD) | Total Credit (MAD) |
|---|---|---:|---:|---:|
| `4411` | Fournisseurs | 851 | 2,557,322.84 | 8,443,136.19 |
| `34552` | État - TVA récupérable sur charges | 584 | 785,220.60 | 0.00 |
| `3421` | Clients | 559 | 7,209,514.08 | 1,445,647.55 |
| `4455` | État - TVA facturée | 457 | 0.00 | 1,201,585.65 |
| `6122` | Achats de matières et fournitures consommables | 377 | 4,097,769.99 | 867,942.31 |
| `6111` | Achats de marchandises | 363 | 4,607,748.63 | 0.00 |

## 6. Alertes et erreurs

- Aucune erreur bloquante ni alerte detectee.
