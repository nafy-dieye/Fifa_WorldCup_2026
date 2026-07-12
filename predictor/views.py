from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import render

from . import ml_service
from .forms import MatchPredictionForm


def predict_view(request):
    result = None

    if request.method == "POST":
        form = MatchPredictionForm(request.POST)
        if form.is_valid():
            team1 = form.cleaned_data["team1"]
            team2 = form.cleaned_data["team2"]
            neutral = form.cleaned_data["neutral"]
            try:
                result = ml_service.predict_match(team1, team2, neutral=neutral)
            except ml_service.PredictionError as exc:
                messages.error(request, str(exc))
    else:
        form = MatchPredictionForm()

    return render(
        request,
        "predictor/index.html",
        {"form": form, "result": result},
    )


def api_predict(request):
    """Petit endpoint JSON, pratique pour tester/consommer les predictions
    sans passer par le formulaire HTML (ex: fetch() cote JS, curl, etc.)."""
    team1 = request.GET.get("team1")
    team2 = request.GET.get("team2")
    neutral = request.GET.get("neutral", "true").lower() != "false"

    if not team1 or not team2:
        return JsonResponse(
            {"error": "Parametres 'team1' et 'team2' requis."}, status=400
        )
    if team1 == team2:
        return JsonResponse(
            {"error": "team1 et team2 doivent etre differentes."}, status=400
        )

    try:
        result = ml_service.predict_match(team1, team2, neutral=neutral)
    except ml_service.PredictionError as exc:
        return JsonResponse({"error": str(exc)}, status=404)

    return JsonResponse(result)
