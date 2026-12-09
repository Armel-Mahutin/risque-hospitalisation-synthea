# Risque d'hospitalisation ou de passage aux urgences à 12 mois (données Synthea)

Ce projet prédit, pour des adultes suivis en soins primaires, le risque d'au moins une hospitalisation ou d'un passage aux urgences dans l'année, à partir de leur dossier médical. Il compare une régression logistique et un modèle de gradient boosting, et vérifie si le modèle est aussi juste pour tous les groupes (sexe, revenu). Analyse rapportée selon TRIPOD+AI (développement et validation interne).

Auteur : Armel Mahutin KANHONOU · [Portfolio](https://armel-mahutin.github.io) · ORCID [0009-0005-1764-1327](https://orcid.org/0009-0005-1764-1327)

## Données

[Synthea](https://github.com/synthetichealth/synthea) (MITRE) est un générateur open source de dossiers médicaux **synthétiques** mais réalistes : naissances, consultations, maladies chroniques, traitements, examens et hospitalisations, simulés à partir de statistiques de santé publiques. Aucune personne réelle n'y figure, ce qui permet de publier les données.

- Population générée : 4 596 patients du Massachusetts, 10 ans d'historique (graine 2026).
- Cohorte analysée : **3 058 adultes** vivants et vus au moins une fois dans les 2 ans précédant la date de référence (23/11/2025).
- Issue : au moins une hospitalisation ou un passage aux urgences dans les 12 mois suivants : **509 adultes (16,6 %)**.
- 20 personnes sont décédées pendant le suivi (risque concurrent) : une analyse de sensibilité les exclut.

## Variables (toutes mesurées avant la date de référence)

Âge, sexe, revenu, IMC, pression artérielle systolique, tabagisme actuel ou ancien, nombre de maladies chroniques actives, diabète, hypertension, insuffisance cardiaque, BPCO, insuffisance rénale chronique, asthme, dépression, nombre de médicaments en cours, hospitalisations, passages aux urgences et consultations des 12 mois précédents. Aucune information postérieure à la date de référence n'entre dans les variables.

## Démarche (fixée à l'avance)

1. **Tout l'échantillon sert au développement.** Avec 509 événements, couper un petit jeu de test donne des estimations instables (Steyerberg, 2019). La performance est estimée par **validation croisée répétée** (5 plis × 10 répétitions), puis **corrigée de l'optimisme par bootstrap** (Harrell, 200 rééchantillonnages).
2. **Choix du modèle par validation croisée uniquement**, règle annoncée : régression logistique, sauf si le gradient boosting gagne au moins 0,01 d'AUC.
3. **Prétraitement dans un pipeline** appris sur les seules données d'apprentissage de chaque pli : comptes très asymétriques (jusqu'à 175 consultations par an) passés en log(1 + x), spline cubique sur l'âge, imputation, standardisation.
4. **Mesures** : AUC, score de Brier standardisé, calibration (intercept, pente, rapport observé/attendu), courbe de décision, avec IC 95 % par bootstrap.
5. **Équité** : rapport observé/attendu et AUC par sexe et par quintile de revenu, sur les prédictions hors échantillon, avec IC 95 %.

## Résultats

En validation croisée répétée, la régression logistique fait mieux que le boosting (AUC 0,675 contre 0,660 ; le boosting ne gagne que dans 12 % des plis) : **la régression logistique est retenue**.

| Mesure (régression logistique) | Hors échantillon, validation croisée répétée (IC 95 %) | Corrigée de l'optimisme (bootstrap) |
|---|---|---|
| AUC | **0,676** (0,647 – 0,703) | 0,676 |
| Pente de calibration | 0,93 (0,78 – 1,08) | 0,94 |
| Intercept de calibration | 0,00 (−0,10 – 0,09) | 0,00 |
| Observé / attendu | 1,00 (0,92 – 1,07) | 1,00 |
| Brier standardisé | 0,07 (0,05 – 0,10) | 0,07 |

Sans les 20 personnes décédées pendant le suivi, l'AUC vaut 0,665 : le résultat ne dépend pas d'elles.

![Discrimination, calibration et décision](1%20discrimination%20et%20calibration.png)

![Importance des variables](2%20importance%20des%20variables.png)

![Équité par sous-groupe](3%20equite%20par%20sous-groupe.png)

## Lecture

- **La prédiction est modeste (AUC ≈ 0,68), et ce chiffre est solide** : deux méthodes indépendantes (validation croisée répétée, bootstrap) donnent la même valeur. Le recours aux urgences dépend aussi d'événements aigus imprévisibles à partir du dossier.
- **La calibration est bonne** : pente proche de 1, observé/attendu de 1,00.
- **Équité** : le modèle est bien calibré dans chaque groupe. Le rapport observé/attendu va de 0,94 à 1,10 selon le quintile de revenu et vaut 1,01 chez les femmes et 0,99 chez les hommes ; tous les IC contiennent 1. La discrimination est un peu plus faible chez les hommes (AUC 0,64 ; 0,60 – 0,69) que chez les femmes (0,68 ; 0,65 – 0,72), avec des IC qui se chevauchent.

## Correction par rapport à la version précédente

- La version précédente **choisissait le modèle en regardant le jeu de test**, ce qui rendait ce test optimiste. Le choix se fait maintenant en validation croisée.
- Elle concluait que le boosting faisait mieux (AUC de test 0,659 contre 0,585). Cet écart venait de comptes non transformés, qui pénalisaient la régression logistique, et d'un jeu de test de 765 personnes seulement. Une fois les comptes transformés, la régression logistique fait mieux.
- Elle signalait un écart de calibration entre femmes et hommes. Sur toute la cohorte, avec des IC, cet écart disparaît : il tenait au petit jeu de test.

## Limites

- Données synthétiques : les relations reflètent les règles du simulateur, pas forcément la réalité. Le projet sert à montrer la démarche, pas à produire un outil clinique.
- Cohorte modeste (509 événements) : une population Synthea plus grande est la prochaine étape.
- Le tabagisme actif est très rare dans cette population simulée, d'où le regroupement « actuel ou ancien ».
- Pas de validation externe.

## Reproduire l'analyse

1. Générer la population avec Synthea (Java 17), version `5441eef` :

```bash
java -jar synthea-with-dependencies.jar -s 2026 -r 20261123 -p 4000 \
  --exporter.csv.export=true --exporter.fhir.export=false \
  --exporter.years_of_history=10 Massachusetts
```

2. Construire la cohorte, puis modéliser (environ une minute) :

```bash
pip install -r requirements.txt
python "construire cohorte.py" output/csv
python modeliser.py
```

La cohorte obtenue (`cohorte synthea.csv`) est fournie pour lancer directement `modeliser.py` ; la reconstruire à partir des fichiers Synthea redonne exactement la même.

## Fichiers

```
construire cohorte.py    cohorte et variables à partir des CSV de Synthea
modeliser.py             modèles, validation, calibration, équité, figures
cohorte synthea.csv      cohorte analysée (3 058 adultes)
performances.json        résultats détaillés
*.png                    figures
```
