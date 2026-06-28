# Walmart Sales Prediction

Projet de prédiction des ventes hebdomadaires Walmart à partir de variables structurelles, conjoncturelles et calendaires.

Réalisé dans le cadre de la certification Concepteur Développeur en Science de Données (Jedha), pour la validation du Bloc 3 — Analyse prédictive de données structurées par l'IA.

## Contexte

Walmart souhaite anticiper ses ventes hebdomadaires au niveau de chaque magasin, pour optimiser la gestion des stocks, le staffing et la trésorerie. L'objectif est de construire un modèle de régression capable d'estimer ces ventes en fonction de variables macroéconomiques (chômage, prix du carburant, indice des prix), météo (température), et calendaires (date, fêtes).

## Données

Le dataset utilisé est une version réduite (150 lignes) du jeu Walmart Recruiting de Kaggle, fournie par Jedha. Il couvre 20 magasins sur 3 années (2010-2012).

Colonnes :
- `Store` : identifiant du magasin (1-20)
- `Date` : date de la semaine
- `Weekly_Sales` : ventes hebdomadaires (variable cible)
- `Holiday_Flag` : 1 si semaine fériée, 0 sinon
- `Temperature`, `Fuel_Price`, `CPI`, `Unemployment` : variables conjoncturelles

## Démarche

Le notebook suit la structure du sujet en 3 parties :

**Part 1 — EDA et preprocessing**
- Diagnostic des valeurs manquantes
- Exploration multi-métriques (Pearson, Spearman, Mutual Information)
- Feature engineering temporel (Year, Month, Day, DayOfWeek)
- Suppression des outliers par méthode 3-sigma
- Diagnostic de multicolinéarité par VIF

**Part 2 — Régression linéaire (baseline)**
- Pipeline scikit-learn avec ColumnTransformer
- Train/test split + cross-validation 5-fold
- Évaluation sur R², RMSE, MAE
- Interprétation des coefficients

**Part 3 — Régularisation**
- Ridge avec GridSearchCV sur alpha
- Lasso avec GridSearchCV sur alpha
- Comparaison des 3 modèles
- Analyse des résidus

## Résultats

| Modèle | R² test | RMSE test | MAE test |
|--------|---------|-----------|----------|
| OLS (baseline) | 0.932 | 152 052 $ | 106 981 $ |
| Ridge (α=0.1) | 0.921 | 164 242 $ | 111 342 $ |
| Lasso (α=1000) | 0.918 | 166 660 $ | 118 325 $ |

R² CV 5-fold (estimation robuste) : 0.901 ± 0.048

Sur ce dataset, la régularisation n'apporte pas de gain significatif. L'écart entre les 3 modèles (~0.01 sur R²) est plus petit que la variance entre les folds de cross-validation (~0.05). Les modèles sont donc statistiquement équivalents.

L'identité du magasin est le facteur le plus prédictif (coefficients jusqu'à ±1M$), loin devant les variables macroéconomiques et la saisonnalité.

## Structure du projet

```
.
├── data/
│   └── Walmart_Store_sales.csv
├── notebooks/
│   └── walmart_sales_prediction.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/<username>/walmart-sales-prediction.git
cd walmart-sales-prediction
python -m venv venv
source venv/bin/activate  # ou venv\Scripts\activate sur Windows
pip install -r requirements.txt
jupyter notebook notebooks/walmart_sales_prediction.ipynb
```

## Limites et pistes d'amélioration

- Dataset très réduit (110 lignes après nettoyage) : variance d'estimation élevée
- Données non i.i.d. : panel temporel (magasin × semaine) traité ici en cross-section
- Couverture inégale par magasin et par année

Pistes :
- Reproduire l'analyse sur le dataset complet (~420k lignes)
- Tester des modèles non-linéaires (Random Forest, XGBoost)
- Approche time-series (ARIMA, Prophet)
- Feature engineering avancé (encodage cyclique, lag features)
- Modèle à effets fixes pour respecter la structure panel
