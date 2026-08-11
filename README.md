# Walmart Sales Prediction

Projet réalisé dans le cadre de la certification Concepteur Développeur en Science de Données (Jedha), pour la validation du Bloc 3 — Analyse prédictive de données structurées par l'IA.

L'objectif est de prédire les ventes hebdomadaires de magasins Walmart à partir de variables macroéconomiques (chômage, prix du carburant, indice des prix), météo (température) et calendaires (date, fêtes).

## Données

Version réduite du dataset Walmart Recruiting de Kaggle, fournie par Jedha : 150 lignes, 20 magasins sur 3 années (2010-2012).

Variable cible : `Weekly_Sales` (ventes hebdomadaires en dollars).

## Démarche

Le notebook suit la structure demandée par le sujet, en 3 parties :

1. **EDA et preprocessing** — exploration des données, feature engineering temporel, suppression des outliers (méthode 3-sigma), diagnostic de multicolinéarité (VIF).
2. **Régression linéaire (baseline)** — pipeline scikit-learn, train/test split, cross-validation, évaluation.
3. **Régularisation** — Ridge et Lasso avec GridSearchCV sur alpha, comparaison avec le baseline.

## Résultats

| Modèle | R² test | MAE test |
|--------|---------|----------|
| OLS (baseline) | 0.932 | 106 981 $ |
| Ridge (α=0.1) | 0.921 | 111 342 $ |
| Lasso (α=1000) | 0.918 | 118 325 $ |

R² CV 5-fold : 0.901 ± 0.048

Les trois modèles ont des performances très proches. La régularisation n'apporte pas de gain notable sur ce dataset. L'identité du magasin ressort comme le facteur le plus prédictif des ventes.

## Structure

```
├── data/
│   └── Walmart_Store_sales.csv
├── notebooks/
│   └── walmart_sales_prediction.ipynb
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
jupyter notebook notebooks/walmart_sales_prediction.ipynb
```
