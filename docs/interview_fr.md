# Présenter TransferTime en entretien

## Pitch en anglais, environ 90 secondes

Imagine a new electricity meter with very little training history. Can we reuse a model trained on other meters, and how should we choose them?

TransferTime compares three neural architectures on electricity, traffic, weather and exchange rates. The models read 96 observations and predict the next 24. Source and target channels are separate. All methods forecast the same dates, and the source rankings are fixed before evaluating the forecasts.

At ten percent of the available training windows, fine-tuning a temporal convolutional network on electricity reduced mean absolute error by about 25 percent compared with training from scratch for the same 150 updates. Switching the source to exchange rates increased error by 39 percent.

The interesting part is what happens when we challenge the comparison. A simple daily forecast beat the adapted network on electricity. Giving the scratch model more training also reversed the result. Pretraining can therefore be useful when adaptation time is limited.

A spectral rule identified the best source for three of the four targets, but it always chose the target’s own domain. Four domains are too few to establish a general rule. My next experiment would compare selection policies on new sites, with an explicit compute budget and a seasonal baseline.

## Démo en cinq minutes

| Temps | Manipulation et idée |
| --- | --- |
| 0–1 min | Ouvrir demo/index.html. Commencer par Electricity vers Traffic. Montrer les quatre fenêtres de 24 heures et distinguer la courbe du canal 706 du gain du panel. |
| 1–2 min | Choisir TCN, Fine-tuning, 10 %. Cliquer sur Electricity vers Electricity, puis Exchange vers Electricity. La vérité et le scratch restent identiques. Seule la source change. |
| 2–3 min | Comparer Zero-shot, Frozen et Fine. Expliquer pourquoi le gel avec une tête réinitialisée peut être moins bon que le modèle source intact. |
| 3–4 min | Ouvrir la figure 07. Donner le regret spectral de 0,27 point contre 13,77 pour le hasard. Montrer que choisir le même domaine donne exactement le même résultat. |
| 4–5 min | Montrer le tableau des baselines du README. Terminer sur le contrôle exploratoire à 6 000 mises à jour et sur le coût du préentraînement. |

## Douze questions techniques

1. **Pourquoi un TCN ?** Six couches causales de noyau 3 et de dilatations 1 à 32 couvrent 127 positions. Cela suffit pour 96 entrées. Le TCN est le modèle principal fixé avant le test. Le LSTM et N-BEATS vérifient la sensibilité à l’architecture.
2. **Que signifie 10 % ?** Sur Electricity, 1 829 origines d’apprentissage consécutives consomment 1 948 points par canal, contexte et sorties compris. Les fenêtres d’apprentissage se chevauchent.
3. **Comment éviter la fuite ?** Chaque entrée est normalisée avec ses 96 valeurs passées. La sélection des poids source se limite à S. La calibration de T ne règle aucun hyperparamètre. Une mesure déjà réalisée peut servir de contexte au test suivant.
4. **Le zero-shot voit-il la cible ?** Il utilise le contexte d’inférence sans changer les poids. Une sélection par spectre exige en plus un historique cible. Ce coût d’information doit être annoncé.
5. **Comment lire le gain ?** Pour une MAE de 4 qui devient 3, le gain vaut 25 %. On calcule le ratio par canal et graine avant de moyenner. Une MAE proche de zéro rend ce pourcentage instable.
6. **Pourquoi le transfert négatif ?** Exchange vers Electricity donne −39,33 % à 10 % avec le TCN. La structure temporelle et l’optimisation sont des explications possibles. Le protocole ne sépare pas leurs effets causaux.
7. **À quoi sert la MMD ?** Elle pénalise la distance entre moyennes de représentations dans un espace à noyau gaussien. La version biaisée inclut la diagonale. Deux distributions latentes proches peuvent cacher des dynamiques futures différentes.
8. **Que vaut l’économie de données ?** Sur les huit cibles Electricity, le TCN adapté du même domaine atteint dès 1 % le seuil du scratch à 100 % entraîné 150 pas. Cela représente 301 points par canal. Le seuil dépend du comparateur et ne garantit aucune économie sur un autre site.
9. **Quel est le coût ?** Sur ce CPU, les médianes TCN sont proches de 2,47 s pour le préentraînement, 0,40 s pour l’adaptation et 0,89 s avec MMD. Ce sont des temps de tâches concurrentes. La source peut être réutilisée.
10. **Le transfert reste-t-il gagnant si on entraîne plus longtemps ?** Le contrôle exploratoire à 6 000 mises à jour inverse la comparaison. À 10 %, l’erreur du TCN adapté est supérieure de 6,77 % sur Electricity et de 18,89 % sur Traffic. Les budgets de calcul et la validation diffèrent. Aucune convergence théorique n’est démontrée.
11. **Peut-on généraliser les intervalles ?** Les blocs communs de sept origines gardent une partie de la dépendance temporelle. Les intervalles conditionnent sur les poids. Les graines et les canaux ne constituent pas des domaines indépendants.
12. **Que faire avec de nouvelles données ?** Geler la règle, tester sur un autre site, inclure une baseline saisonnière et Ridge, comparer à temps de calcul égal, puis suivre dérive et erreur par horizon avant toute mise en service.

Le code, les calculs et les contrôles ont été réalisés avec assistance automatisée. En entretien, distinguer les observations vérifiables des interprétations et expliquer les éléments du code que tu maîtrises.
