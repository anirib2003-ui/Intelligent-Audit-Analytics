# Dictionnaire de données — Intelligent-Audit-Analytics

> **Statut :** Jeu synthétique complet et audité : 1 500 écritures, 4 053 lignes, 15 comptes PCGM, 6 journaux, écart partie double 0.0000 MAD.  
> **Référentiel comptable :** Plan Comptable Général Marocain (PCGM / CGNC).

## 1. Fichier principal : `data/raw/journal_entries_raw.csv`

Chaque ligne représente **une ligne d'écriture comptable** (et non une écriture complète). Plusieurs lignes partagent le même `Entry_ID` et doivent respecter le principe de la **partie double** (`SUM(Debit) == SUM(Credit)` à `±0.01 MAD`).

Ce fichier est **strictement en lecture seule** après génération.

| Colonne | Type | Contrainte / Format | Rôle métier & Audit |
|---|---|---|---|
| `Entry_ID` | string | Ex. `JRN-2025-00001` | Identifiant unique de l'écriture (pièce) |
| `Line_ID` | int | `1, 2, 3...` par `Entry_ID` | Numéro de ligne dans l'écriture |
| `Posting_Date` | date | `YYYY-MM-DD` | Date de comptabilisation effective |
| `Document_Date` | date | `YYYY-MM-DD` | Date de la pièce justificative (facture, relevé) |
| `Entry_Time` | time | `HH:MM:SS` | Heure de saisie (détection hors horaires) |
| `Fiscal_Period` | string | `YYYY-MM` | Période comptable |
| `Journal_Code` | string | `ACH`, `VTE`, `BQ`, `CAI`, `PAIE`, `OD` | Journal auxiliaire |
| `Account_Code` | string | Code PCGM (4 à 5 chiffres) | Compte comptable mouvementé |
| `Account_Label` | string | Texte | Intitulé du compte PCGM |
| `Account_Class` | int | `1` à `7` | Classe PCGM (premier chiffre du compte) |
| `Debit` | float | `>= 0` (MAD) | Montant au débit |
| `Credit` | float | `>= 0` (MAD) | Montant au crédit |
| `Currency` | string | `MAD` | Devise de comptabilisation |
| `Description` | string | Texte libre | Libellé de l'opération |
| `User_ID` | string | Ex. `USR-01` (anonymisé) | Utilisateur ayant saisi l'écriture |
| `Is_Manual` | int | `0` (auto) / `1` (manuel) | Indicateur de saisie manuelle (risque accru) |
| `Reversal_Flag` | int | `0` / `1` | Indicateur d'extourne / annulation |
| `Counterparty_ID` | string | Ex. `FRN-012`, `CLI-045` ou vide | Tiers concerné (fournisseur, client, vide si non applicable) |

## 2. Fichier séparé d'évaluation : `data/raw/synthetic_eval_labels.csv`

> **Règle anti-Data Leakage :** Ce fichier contient uniquement les étiquettes des scénarios synthétiques injectés pour tester la sensibilité du système à la fin du projet. Il ne doit **jamais** être utilisé comme variable d'entrée ni chargé lors de l'entraînement des modèles non supervisés (`Isolation Forest`, `K-Means`).

| Colonne | Type | Description |
|---|---|---|
| `Entry_ID` | string | Clé de jointure avec le journal (évaluation uniquement) |
| `Scenario_Label` | string | Ex. `NORMAL`, `WEEKEND_POSTING`, `DIRECT_CHARGE_TO_BANK`, `ROUND_HIGH_AMOUNT`, `BACKDATED_ENTRY`, `MANUAL_OD_REVERSAL` |
| `Is_Injected_Flag` | int | `0` (opération normale) / `1` (scénario inhabituel simulé) |

## 3. Extrait des comptes PCGM utilisés

| Code | Intitulé PCGM | Classe |
|---|---|---|
| `2355` | Matériel informatique | 2 |
| `3421` | Clients | 3 |
| `34552` | État - TVA récupérable sur charges | 3 |
| `4411` | Fournisseurs | 4 |
| `4432` | Rémunérations dues au personnel | 4 |
| `4441` | CNSS | 4 |
| `4455` | État - TVA facturée | 4 |
| `5141` | Banques (solde débiteur) | 5 |
| `5161` | Caisse | 5 |
| `6111` | Achats de marchandises | 6 |
| `6122` | Achats de matières et fournitures consommables | 6 |
| `6131` | Locations et charges locatives | 6 |
| `6171` | Rémunérations du personnel | 6 |
| `7111` | Ventes de marchandises | 7 |
| `7121` | Ventes de biens produits | 7 |