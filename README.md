# Intelligent-Audit-Analytics

> **Système hybride d'analyse comptable, de détection d'anomalies et de priorisation des revues d'audit interne conforme au PCGM / CGNC (Maroc).**  
> **Statut :** Prototype analytique complet, testé et accompagné d'un tableau de bord interactif `Streamlit` (données 100% synthétiques — **non destiné à la production**).  
> **Principe directeur :** L'outil assiste l'auditeur interne dans la priorisation des vérifications humaines ; **il ne conclut jamais seul à l'existence d'une erreur ou d'une fraude.**

---

## 1. Contexte métier & problématique

Dans une mission d'audit interne ou de révision comptable, le contrôle exhaustif de milliers d'écritures du livre journal est coûteux et peu réaliste. Les approches purement manuelles ou reposant uniquement sur des seuils fixes peinent à repérer les **combinaisons atypiques** (montant inhabituel pour un journal donné, saisie hors horaires, utilisateur peu fréquent, schéma comptable rare).

**Objectif du projet :** Concevoir un pipeline Python modulaire et reproductible qui :
1. **Audite** la qualité et l'équilibre partie double (`Débit = Crédit`) du livre journal selon le **Plan Comptable Général Marocain (PCGM)** ;
2. **Transforme** les lignes d'écritures en indicateurs métier à l'échelle de la pièce (`Entry_ID`) ;
3. **Détecte** les atypies statistiques via **Machine Learning non supervisé** (`Isolation Forest` + profilage `K-Means`) sans étiquettes ;
4. **Priorise** les écritures avec un **score hybride explicable (`0–100`)** assorti de **`Reason Codes`** métier, d'une action d'audit recommandée et d'une **interface interactive de revue (`Streamlit`)**.

---

## 2. Architecture du projet

```text
Intelligent-Audit-Analytics/
├── data/
│   ├── raw/                  # Lecture seule — exclu de Git (.gitignore)
│   └── processed/            # Sorties intermédiaires — exclu de Git (.gitignore)
├── docs/
│   └── data_dictionary.md    # Schéma PCGM, règles anti-leakage et comptes de référence
├── models/                   # Pipeline joblib entraîné — exclu de Git (.gitignore)
├── notebooks/                # Réservé à l'exploration interactive (prochaine itération)
├── reports/
│   ├── data_audit_report.md
│   ├── anomaly_detection_summary.md
│   ├── audit_priority_queue.md
│   ├── evaluation_report.md
│   └── figures/
│       ├── 01_risk_score_distribution.png
│       ├── 02_scenario_recall_comparison.png
│       ├── 03_ranking_curves_and_cm.png
│       └── 04_dashboard_preview.png
├── src/
│   ├── config.py             # Chemins dynamiques, constantes PCGM et reproductibilité
│   ├── generate_data.py      # Générateur synthétique PCGM + labels séparés
│   ├── data_processing.py    # Audit qualité & validation comptable (lecture seule)
│   ├── feature_engineering.py# 24 features ML à l'échelle Entry_ID
│   ├── anomaly_detection.py  # Isolation Forest + K-Means (Silhouette Score)
│   ├── risk_scoring.py       # Score hybride 0-100 + Reason Codes explicables
│   ├── evaluation.py         # SEUL module autorisé à lire les labels d'évaluation
│   └── app_dashboard.py      # Tableau de bord interactif Streamlit (sans labels)
├── tests/
│   └── test_pipeline.py      # 9 tests pytest (intégrité, formule, anti-leakage AST incl. dashboard)
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

**Flux du pipeline :**
`generate_data.py` → `data_processing.py` → `feature_engineering.py` → `anomaly_detection.py` → `risk_scoring.py` → `app_dashboard.py` (revue interactive) | `evaluation.py` (évaluation hors ligne, isolée)

---

## 3. Stack technique

* **Langage :** Python 3.13
* **Data & ML :** Pandas, NumPy, Scikit-learn (`IsolationForest`, `KMeans`, `StandardScaler`), Joblib
* **Interface & Visualisation :** Streamlit (`1.69.0`), Plotly (`7.3.0`), Matplotlib, Seaborn
* **Qualité & Gouvernance :** `pytest` (incluant analyse statique `AST` anti-Data Leakage couvrant le pipeline et le dashboard), Git / `.gitignore`

---

## 4. Données & garde-fous méthodologiques

* **Volume synthétique (exercice 2025) :** `1 500` écritures (`Entry_ID`), `4 053` lignes comptables, `15` comptes PCGM répartis sur `6` journaux (`ACH`, `VTE`, `BQ`, `CAI`, `PAIE`, `OD`).
* **Intégrité comptable :** écart partie double maximum de **`0.0000 MAD`** ; **`36` lignes `PAIE` sans `Counterparty_ID`** conservées telles quelles sans imputation silencieuse (comportement attendu d'une paie centralisée).
* **Distribution par écriture :** médiane **`8 910,33 MAD`**, 95e percentile **`56 388,71 MAD`** (asymétrie à droite justifiant `log1p` et le Z-score intra-journal).
* **Répartition simulée :** `1 410` écritures `NORMAL` et `90` scénarios inhabituels injectés (`6,00%`) sur 6 familles (`WEEKEND_POSTING`, `DIRECT_CHARGE_TO_BANK`, `ROUND_HIGH_AMOUNT`, `BACKDATED_ENTRY`, `MANUAL_OD_REVERSAL`, `HIGH_CASH_PAYMENT`).
* **Séparation stricte anti-Data Leakage :** les labels sont stockés dans un fichier distinct (`data/raw/synthetic_eval_labels.csv`) et **jamais** chargés dans les modules de traitement, d'entraînement, de scoring ou de tableau de bord — contrôle vérifié automatiquement par `pytest` (`AST`).

---

## 5. Résultats clés

### File de priorisation hybride (`0.45 × ISO + min(55, règles)`)

| Niveau | Plage score | Écritures | Part (%) |
|---|---|---:|---:|
| **CRITIQUE** | 70 – 100 | 33 | 2,20% |
| **ÉLEVÉ** | 50 – 69,99 | 40 | 2,67% |
| **MODÉRÉ** | 35 – 49,99 | 23 | 1,53% |
| **FAIBLE** | < 35 | 1 404 | 93,60% |

* **Exposition prioritaire (`CRITIQUE + ÉLEVÉ`, 73 écritures) :** **`5 598 889.76 MAD`**.
* **Périmètre `score >= 35` (`CRITIQUE + ÉLEVÉ + MODÉRÉ`) :** `96 / 1 500` écritures (score moyen **`64.26 / 100`**).
* **Observation d'audit (concentration utilisateur) :** **`8` des `10` écritures les plus prioritaires** (rangs 1 à 8) relèvent de `USR-06`, réparties sur les clusters `7` (`BQ`) et `3` (`OD`) — signal typique justifiant une revue des habilitations (*Segregation of Duties*).
* **Isolation Forest (`n_estimators=300`, `contamination=0.05`) :** `75` écritures signalées (`-1`).
* **Profilage K-Means :** `k = 8` retenu (`Silhouette = 0.3728`).
* **Seuil dynamique P90 (`ROUND_HIGH_AMOUNT`) :** `30 544,23 MAD`.

### Évaluation hors ligne (scénarios synthétiques injectés)

| Système | Signalés | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest seul (`-1`) | 75 | 62 | 13 | 28 | 1 397 | 82,7% | 68,9% | 75,2% |
| Règles seules (`>= 20 pts`) | 89 | 87 | 2 | 3 | 1 408 | 97,8% | 96,7% | 97,2% |
| Hybride `CRITIQUE` (`>= 70`) | 33 | 33 | 0 | 57 | 1 410 | 100,0% | 36,7% | 53,7% |
| Hybride `ÉLEVÉ+CRITIQUE` (`>= 50`) | 73 | 73 | 0 | 17 | 1 410 | 100,0% | 81,1% | 89,6% |
| Hybride `MODÉRÉ+` (`>= 35`) | 96 | 90 | 6 | 0 | 1 404 | 93,8% | 100,0% | 96,8% |

**Qualité de classement (indépendante du seuil) :**
* `Isolation Forest` : ROC-AUC `0.9827` | PR-AUC `0.8345`
* `Règles brutes` : ROC-AUC `0.9997` | PR-AUC `0.9934`
* `Hybride (Risk Score)` : ROC-AUC `0.999992` | PR-AUC `0.999878`

**Complémentarité observée (Recall par scénario) :**
* **`ROUND_HIGH_AMOUNT` (16)** : les règles seules (`>= 20 pts`) capturent **`81,25%`**, tandis qu'`Isolation Forest` seul capture **`100,0%`** (score ISO moyen `86,33`), élevant l'hybride `>= 50` à **`87,5%`**.
* **`HIGH_CASH_PAYMENT` (12)** : `Isolation Forest` seul échoue à **`0,0%`** dans le top 5%, alors que l'ajout de la règle métier interne de caisse (`10 000 MAD`) permet à l'hybride `>= 35` d'atteindre **`100,0%`**.
* **Diagnostic Benford (descriptif) :** `MAD = 1,74 pp` (sur données synthétiques log-normales bornées, strictement exploratoire).

### Visualisations d'évaluation

![Distribution du Risk Score](reports/figures/01_risk_score_distribution.png)

![Comparaison du Recall par scénario](reports/figures/02_scenario_recall_comparison.png)

![Courbes Precision-Recall et matrice de confusion](reports/figures/03_ranking_curves_and_cm.png)

---

## 6. Interface interactive de revue (`src/app_dashboard.py`)

Le tableau de bord **`Streamlit` + `Plotly`** permet d'explorer les écritures priorisées en local (sans jamais lire les labels d'évaluation) :

* **Barre latérale de filtres :** niveau de priorité, journal comptable, période fiscale, score minimal, `Reason Codes`, clusters `K-Means` et masquage optionnel de la paie mensuelle (`PAIE`).
* **Onglet 1 — `File de priorisation` :** file triée avec montants formatés, export **CSV compatible Excel** (`utf-8-sig`) et **Drill-down PCGM** affichant les lignes `Débit / Crédit` d'un `Entry_ID` avec vérification d'équilibre partie double.
* **Onglet 2 — `Analyse & Complémentarité ML` :** distribution du `risk_score`, nuage de points interactif `Isolation Forest vs Règles`, fréquence des `Reason Codes` et répartition par journal.
* **Onglet 3 — `Clusters & Comportement` :** profils `K-Means` (comparaison ISO vs Risk Score hybride), évolution mensuelle des alertes `CRITIQUE/ÉLEVÉ` et synthèse par utilisateur (`User_ID`).
* **Onglet 4 — `Gouvernance & Rapports` :** rappel transparent de la formule, des limites et affichage optionnel des figures d'évaluation hors ligne.

![Tableau de bord Streamlit — Intelligent-Audit-Analytics](reports/figures/04_dashboard_preview.png)

---

## 7. Limites honnêtes & prochaines étapes

* **Biais synthétique (`Synthetic Rule-Learning Bias`) :** les métriques élevées reflètent uniquement la sensibilité sur des scénarios injectés dont certaines règles de contrôle sont proches de la définition métier. Elles **ne représentent pas** une performance attendue sur des données comptables réelles.
* **Règles simplifiées :** le taux de cotisation `CNSS` (`4,5%` hors IR/AMO) et le seuil de caisse (`10 000 MAD`) sont des paramètres pédagogiques configurables, non des prescriptions légales ou fiscales figées.
* **Mode batch rétrospectif :** les fréquences comportementales (`account_pair_freq`, `user_entry_freq`) sont calculées sur un exercice clos. En production / temps réel, elles devraient être ajustées uniquement sur une période de référence (`train`).
* **Tests automatisés :** `9/9` tests `pytest` réussis (intégrité comptable, anti-fuite AST stricte incluant `app_dashboard.py`, matrice features, formule & exemption `PAIE`, évaluation/Benford, validation du risk scoring et helpers CSV du dashboard).
* **Sécurité d'export :** l'export CSV utilise `utf-8-sig` et neutralise les cellules texte commençant par `=`, `+`, `-`, `@`, tabulation ou retour chariot afin de limiter les injections de formule Excel.
* **Dépendance Styler :** `jinja2` est déclaré explicitement dans `requirements.txt` pour Pandas Styler.

**Prochaines étapes possibles :**
* Exploration visuelle interactive dans un notebook dédié (`notebooks/01_data_exploration.ipynb`) ;
* Comparaison pédagogique supervisée (`Decision Tree` / `Random Forest`) avec validation croisée Out-Of-Time sur données réelles anonymisées autorisées ;
* Ajout de tests de dérive temporelle (*data drift*) et export des dossiers de revue vers Excel (`.xlsx`) ;
* Déploiement de démonstration optionnel sur **Streamlit Community Cloud** à partir des données synthétiques.

---

## 8. Exécution locale (Windows PowerShell)

```powershell
# 1. Cloner le dépôt et activer l'environnement virtuel
git clone https://github.com/anirib2003-ui/Intelligent-Audit-Analytics.git
cd Intelligent-Audit-Analytics
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt

# 2. Lancer le pipeline complet
python -m src.generate_data
python -m src.data_processing
python -m src.feature_engineering
python -m src.anomaly_detection
python -m src.risk_scoring
python -m src.evaluation

# 3. Lancer la suite de tests automatisés
python -m pytest -v

# 4. Lancer le tableau de bord interactif Streamlit (http://localhost:8501)
streamlit run src/app_dashboard.py
```

---

## 9. Auteur

**Anir Ibariken** — Comptabilité & Gestion | Audit interne · Contrôle interne · Data Analytics & ML  
GitHub : [@anirib2003-ui](https://github.com/anirib2003-ui)