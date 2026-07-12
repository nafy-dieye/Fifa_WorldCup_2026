from django import forms

from . import ml_service


class MatchPredictionForm(forms.Form):
    team1 = forms.ChoiceField(label="Équipe 1")
    team2 = forms.ChoiceField(label="Équipe 2")
    neutral = forms.BooleanField(
        label="Terrain neutre (aucune des deux équipes ne joue à domicile)",
        required=False,
        initial=True,
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        teams = ml_service.get_available_teams() or []

        choices = [(t, t) for t in teams]

        self.fields["team1"].choices = choices
        self.fields["team2"].choices = choices

    def clean(self):
        cleaned_data = super().clean()
        team1 = cleaned_data.get("team1")
        team2 = cleaned_data.get("team2")
        if team1 and team2 and team1 == team2:
            raise forms.ValidationError(
                "Choisis deux équipes différentes pour lancer une prédiction."
            )
        return cleaned_data
