# TP MLOps – Collaboration et Optimisation des modèles de Machine
## Learning avec GitHub, Optuna et MLflow
### I. Objectif du TP
Dans un environnement professionnel, le développement d’un modèle de Machine Learning implique
plusieurs intervenants qui doivent collaborer, partager leur code, expérimenter différentes
configurations et comparer les performances de leurs modèles.
Dans ce TP, vous allez travailler en binôme sur un projet de prédiction du désabonnement des clients
(Customer Churn Prediction). Vous allez utiliser le dataset « Telco Customer Churn » de Kaggle. Le
dataset contient des informations sur les clients d’un opérateur téléphonique et la variable cible est
« Churn ». Le problème consiste à prédire si un client risque de quitter son opérateur.
Vous devrez mettre en place un environnement collaboratif permettant de :
1. Gérer le code source avec Git et GitHub.
2. Développer et optimiser un modèle de Machine Learning avec Optuna.
3. Suivre et comparer les expériences avec MLflow.
4. Identifier et évaluer le meilleur modèle obtenu.
L’objectif du TP est de reproduire un workflow de développement collaboratif proche de celui utilisé
dans une équipe Data Science.

> Étape importante: télécharger le dataset sur https://www.kaggle.com/code/amrbakr95/telco-customer-churn-logistic-regression/input?select=WA_Fn-UseC_-Telco-Customer-Churn.csv