# World Cup 2026 Predictor — Projet Django

Application Django qui expose ton notebook `Predictions_World_Cup_2026.ipynb`
sous forme d'un vrai site web : tu choisis deux équipes, l'app te donne le
résultat probable, le score exact prédit et les probabilités
victoire / nul / défaite.

Les modèles utilisés sont **exactement** ceux entraînés dans le notebook
(chargés depuis les `.pkl` que tu as fournis, aucun ré-entraînement) :

| Fichier | Rôle |
|---|---|
| `predictor/ml_models/winner_model.pkl` | `LogisticRegression` — prédit le résultat (1 = victoire domicile, 0 = nul, -1 = victoire extérieur) |
| `predictor/ml_models/home_score_model.pkl` | `RandomForestRegressor` — score de l'équipe à domicile |
| `predictor/ml_models/away_score_model.pkl` | `RandomForestRegressor` — score de l'équipe à l'extérieur |
| `predictor/ml_models/rank.pkl` | classement FIFA historique (issu de `fifa_ranking-2024-06-20.csv`) |
| `predictor/ml_models/score_data.pkl` | historique des matchs avec toutes les features déjà calculées |

La logique de `predictor/ml_service.py` est un portage **fidèle** des
cellules 96 à 99 du notebook (`get_team_info`, `build_features`,
`predict_match_one_side`, `predict_match`), adapté pour tourner côté serveur
sans dépendance à un notebook.

## Structure du projet

```
worldcup_predictor/
├── manage.py
├── requirements.txt
├── worldcup_predictor/        # config Django (settings, urls, wsgi)
├── static/predictor/css/style.css
└── predictor/                 # l'app
    ├── ml_models/              # les .pkl (modèles + données)
    ├── ml_service.py           # chargement des modèles + logique de prédiction
    ├── forms.py                # formulaire de sélection des équipes
    ├── views.py                # vue HTML + endpoint JSON
    ├── urls.py
    └── templates/predictor/
        ├── base.html
        └── index.html
```

## Installation

```bash
python3 -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

pip install -r requirements.txt

python manage.py migrate
python manage.py runserver
```

Puis ouvre **http://127.0.0.1:8000/**.

> ⚠️ Les modèles `home_score_model.pkl` et `away_score_model.pkl` font
> ~200 Mo chacun (RandomForest à 200 arbres) : premier chargement un peu
> long (quelques secondes), ensuite ils restent en mémoire (singleton dans
> `ml_service.py`) pour ne pas les recharger à chaque requête.

## Utilisation

### Interface web
Va sur `/`, choisis deux équipes dans les menus déroulants (la liste vient
directement du classement FIFA chargé dans `rank.pkl`), coche ou décoche
"terrain neutre", clique sur *Prédire le match*.

### API JSON
```
GET /api/predict/?team1=France&team2=Spain&neutral=true
```

Réponse :
```json
{
  "team1": "France",
  "team2": "Spain",
  "neutral": true,
  "winner": "Match nul",
  "score1": 1,
  "score2": 1,
  "proba_team1": 28.66,
  "proba_draw": 40.15,
  "proba_team2": 31.19
}
```

## Notes importantes

- Une équipe absente du classement FIFA (`rank.pkl`) ou sans historique de
  matchs dans `score_data.pkl` déclenche une erreur explicite
  (`PredictionError`), affichée proprement dans le formulaire plutôt qu'un
  crash serveur.
- Les deux équipes doivent être différentes (validé côté formulaire).
- `SECRET_KEY` et `DEBUG=True` dans `settings.py` sont les valeurs par
  défaut générées par `django-admin startproject` : **à changer avant tout
  déploiement en production** (variables d'environnement, `DEBUG=False`,
  `ALLOWED_HOSTS`, etc.).
- Les fichiers `.pkl` ne sont pas versionnés dans un vrai `.gitignore` de
  projet Django habituellement (trop lourds pour Git) — ici ils sont inclus
  tels quels pour que le projet tourne immédiatement après extraction.

## Aller plus loin

- Ajouter un `models.py` + migration pour historiser les prédictions faites
  (équipes, date, résultat prédit) dans une vraie base de données.
- Ajouter du cache (Redis / `django.core.cache`) sur `get_available_teams()`
  et sur les prédictions déjà calculées pour une paire d'équipes.
- Ré-entraîner périodiquement les modèles avec des données FIFA à jour et
  remplacer les `.pkl` dans `predictor/ml_models/`.
