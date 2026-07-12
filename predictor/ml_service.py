"""
Service de prédiction de matchs de football.

Ce module recharge tel quel le pipeline construit dans le notebook
`Predictions_World_Cup_2026.ipynb` :

- `rank.pkl`         -> classement FIFA historique (issu de fifa_ranking-2024-06-20.csv)
- `score_data.pkl`   -> historique de matchs avec toutes les features déjà calculées
- `winner_model.pkl`      -> LogisticRegression : prédit résultat (1 domicile / 0 nul / -1 extérieur)
- `home_score_model.pkl`  -> RandomForestRegressor : prédit le score de l'équipe à domicile
- `away_score_model.pkl`  -> RandomForestRegressor : prédit le score de l'équipe à l'extérieur

Les modèles/données sont chargés une seule fois en mémoire (singleton),
au premier appel, afin d'éviter de recharger ~400 Mo de RandomForest
à chaque requête HTTP.
"""

import os
import threading

import joblib
import numpy as np
import pandas as pd
from django.conf import settings

ML_DIR = os.path.join(settings.BASE_DIR, "predictor", "ml_models")

_lock = threading.Lock()
_state = {
    "rank": None,
    "score_data": None,
    "winner_model": None,
    "home_score_model": None,
    "away_score_model": None,
    "teams": None,
}


class PredictionError(Exception):
    """Erreur métier levée quand une prédiction ne peut pas être faite
    (ex : équipe absente du classement FIFA / sans historique de matchs)."""

import os
import gdown

def download_if_missing(file_id, output_path):
    if not os.path.exists(output_path):
        url = f"https://drive.google.com/uc?id={file_id}"
        result = gdown.download(url, output_path, quiet=False)

        if result is None:
            raise RuntimeError(
                f"Impossible de télécharger le fichier Google Drive : {file_id}"
            )

def _load():
    if _state["rank"] is None:
        _state["rank"] = joblib.load(os.path.join(ML_DIR, "rank.pkl"))
        _state["teams"] = sorted(
            _state["rank"]["country_full"].dropna().unique().tolist()
        )

    if _state["winner_model"] is None:
        _state["score_data"] = joblib.load(os.path.join(ML_DIR, "score_data.pkl"))
        _state["winner_model"] = joblib.load(os.path.join(ML_DIR, "winner_model.pkl"))
        home_path = os.path.join(ML_DIR, "home_score_model.pkl")
        away_path = os.path.join(ML_DIR, "away_score_model.pkl")

        download_if_missing(
            "14jtG794q57jOWAOIzU3J-I-X4Z3JrcIy",
            home_path
        )

        download_if_missing(
            "1NuizrQRA_YSXJVfL7pvZAB5VRAgQePAT",
            away_path
        )

        _state["home_score_model"] = joblib.load(home_path)
        _state["away_score_model"] = joblib.load(away_path)


def get_available_teams():
    """Retourne la liste triée des équipes présentes dans le classement FIFA."""
    _load()
    return _state["teams"]


def _get_team_info(team, is_home=True):
    """Reproduit get_team_info() du notebook : dernier classement FIFA connu
    de l'équipe + stats calculées sur ses 5 derniers matchs (à domicile ou à
    l'extérieur selon `is_home`)."""
    rank = _state["rank"]
    score_data = _state["score_data"]

    team_rank_rows = rank[rank["country_full"] == team]
    if team_rank_rows.empty:
        raise PredictionError(
            f"« {team} » n'a aucun classement FIFA connu dans les données."
        )
    fifa = team_rank_rows.sort_values("rank_date").iloc[-1]

    if is_home:
        matches = (
            score_data[score_data["home_team"] == team]
            .sort_values("date")
            .tail(5)
        )
    else:
        matches = (
            score_data[score_data["away_team"] == team]
            .sort_values("date")
            .tail(5)
        )

    wins = draws = losses = 0
    goals = 0
    conceded = 0

    for _, row in matches.iterrows():
        if is_home:
            gf, ga = row["home_score"], row["away_score"]
        else:
            gf, ga = row["away_score"], row["home_score"]

        goals += gf
        conceded += ga

        if gf > ga:
            wins += 1
        elif gf == ga:
            draws += 1
        else:
            losses += 1

    n = len(matches)

    stats = {
        "wins_last5": wins,
        "draws_last5": draws,
        "losses_last5": losses,
        "form_points_last5": wins * 3 + draws,
        "avg_goals_last5": goals / n if n > 0 else 0.0,
        "avg_conceded_last5": conceded / n if n > 0 else 0.0,
    }

    return fifa, stats


def _build_features(home_team, away_team, neutral=True):
    """Reproduit build_features() du notebook : construit les deux DataFrames
    d'entrée (un pour le modèle de résultat, un pour les modèles de score)."""
    home, home_stats = _get_team_info(home_team, is_home=True)
    away, away_stats = _get_team_info(away_team, is_home=False)

    match_result = pd.DataFrame({
        "rank_difference": [away["rank"] - home["rank"]],
        "points_difference": [home["total_points"] - away["total_points"]],
        "form_difference": [
            home_stats["form_points_last5"] - away_stats["form_points_last5"]
        ],
        "attack_difference": [
            home_stats["avg_goals_last5"] - away_stats["avg_goals_last5"]
        ],
        "defense_difference": [
            home_stats["avg_conceded_last5"] - away_stats["avg_conceded_last5"]
        ],
        "home_wins_last5": [home_stats["wins_last5"]],
        "away_wins_last5": [away_stats["wins_last5"]],
        "home_form_points_last5": [home_stats["form_points_last5"]],
        "away_form_points_last5": [away_stats["form_points_last5"]],
        "neutral": [int(neutral)],
    })

    match_score = pd.DataFrame({
        "home_rank": [home["rank"]],
        "away_rank": [away["rank"]],
        "home_points": [home["total_points"]],
        "away_points": [away["total_points"]],
        "home_wins_last5": [home_stats["wins_last5"]],
        "away_wins_last5": [away_stats["wins_last5"]],
        "home_form_points_last5": [home_stats["form_points_last5"]],
        "away_form_points_last5": [away_stats["form_points_last5"]],
        "home_avg_goals_last5": [home_stats["avg_goals_last5"]],
        "away_avg_goals_last5": [away_stats["avg_goals_last5"]],
        "home_avg_conceded_last5": [home_stats["avg_conceded_last5"]],
        "away_avg_conceded_last5": [away_stats["avg_conceded_last5"]],
        "neutral": [int(neutral)],
    })

    return match_result, match_score


def _predict_match_one_side(home_team, away_team, neutral=True):
    """Reproduit predict_match_one_side() du notebook."""
    match_result, match_score = _build_features(home_team, away_team, neutral)

    winner_model = _state["winner_model"]
    home_score_model = _state["home_score_model"]
    away_score_model = _state["away_score_model"]

    proba = winner_model.predict_proba(match_result)[0]
    prediction = winner_model.predict(match_result)[0]

    home_score = round(home_score_model.predict(match_score)[0])
    away_score = round(away_score_model.predict(match_score)[0])

    return {
        "prediction": prediction,
        "probabilities": proba,
        "home_score": home_score,
        "away_score": away_score,
    }


def predict_match(team1, team2, neutral=True):
    """Reproduit predict_match() du notebook : simule le match dans les deux
    sens (team1 à domicile, puis team2 à domicile) et fusionne les résultats
    pour neutraliser l'avantage du terrain quand `neutral=True`.

    Retourne un dict :
        {
            "team1": str, "team2": str,
            "winner": str,          # nom de l'équipe gagnante ou "Match nul"
            "score1": int, "score2": int,
            "proba_team1": float,   # en % (0-100)
            "proba_draw": float,
            "proba_team2": float,
        }
    """
    _load()

    pred1 = _predict_match_one_side(team1, team2, neutral)
    pred2 = _predict_match_one_side(team2, team1, neutral)

    p1 = pred1["probabilities"]
    p2 = pred2["probabilities"]

    # Fusion des probabilités (classes du modèle : [-1, 0, 1])
    team1_win = (p1[2] + p2[0]) / 2
    draw = (p1[1] + p2[1]) / 2
    team2_win = (p1[0] + p2[2]) / 2

    probs = np.array([team1_win, draw, team2_win])
    idx = int(np.argmax(probs))

    if idx == 0:
        winner = team1
    elif idx == 1:
        winner = "Match nul"
    else:
        winner = team2

    # Moyenne brute des scores (avant correction de cohérence)
    raw_score1 = (pred1["home_score"] + pred2["away_score"]) / 2
    raw_score2 = (pred1["away_score"] + pred2["home_score"]) / 2

    # Correction de cohérence entre classification et score : le modèle de
    # classification et les modèles de régression sont indépendants, donc on
    # force le score arrondi à respecter la classe prédite.
    if winner == "Match nul":
        avg_goals = round((raw_score1 + raw_score2) / 2)
        score1 = score2 = avg_goals
    else:
        score1 = round(raw_score1)
        score2 = round(raw_score2)

        if winner == team1 and score1 <= score2:
            score1 = score2 + 1
        elif winner == team2 and score2 <= score1:
            score2 = score1 + 1

    return {
        "team1": team1,
        "team2": team2,
        "neutral": neutral,
        "winner": winner,
        "score1": score1,
        "score2": score2,
        "proba_team1": round(team1_win * 100, 2),
        "proba_draw": round(draw * 100, 2),
        "proba_team2": round(team2_win * 100, 2),
    }
