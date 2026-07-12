# ⚽ FIFA World Cup 2026 Predictor

Une application web développée avec **Django** et **Machine Learning** permettant de prédire le résultat d'un match international de football.

## 🚀 Démonstration

🌐 Application en ligne :
https://fifa-worldcup-2026-coja.onrender.com


---

## ✨ Fonctionnalités

- 🌍 Sélection de deux équipes nationales
- ⚽ Prédiction du vainqueur
- 📊 Probabilités de victoire, match nul et défaite
- 🥅 Prédiction du score
- 🏆 Basé sur le classement FIFA et les performances récentes

---

## 🧠 Machine Learning

Le projet utilise plusieurs modèles entraînés avec **Scikit-learn** :

- Logistic Regression → Prédiction du vainqueur
- Random Forest Regressor → Prédiction du score de l'équipe à domicile
- Random Forest Regressor → Prédiction du score de l'équipe à l'extérieur

Les modèles ont été optimisés afin de réduire leur taille tout en conservant de bonnes performances.

---

## 🛠️ Technologies utilisées

- Python
- Django
- Scikit-learn
- Pandas
- NumPy
- Joblib
- HTML
- CSS
- Bootstrap
- Gunicorn
- WhiteNoise
- Render
- Git & GitHub

---

## 📁 Structure du projet

```
worldcup_predictor/
│
├── predictor/
│   ├── ml_models/
│   ├── templates/
│   ├── static/
│   ├── forms.py
│   ├── views.py
│   └── ml_service.py
│
├── worldcup_predictor/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── requirements.txt
└── manage.py
```

---

## ⚙️ Installation

### Cloner le projet

```bash
git clone https://github.com/nafy-dieye/Fifa_WorldCup_2026.git
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

### Lancer le serveur

```bash
python manage.py runserver
```

---

## 📊 Exemple de prédiction

**Match**

```
France 🇫🇷 vs Brésil 🇧🇷
```

**Résultat**

```
🏆 Vainqueur : France

Probabilités

France : 40.85 %
Match nul : 27.95 %
Brésil : 31.20 %

Score prédit

France 2 - 1 Brésil
```

---

## 🎯 Objectif du projet

Ce projet a été réalisé dans le cadre de mon Master 1 Big Data / Intelligence Artificielle afin de mettre en pratique :

- le Machine Learning
- le développement web avec Django
- le déploiement d'une application
- l'intégration d'un modèle de Machine Learning dans une application web

---

## 👩‍💻 À propos

**Adja Nafi DIEYE**

🎓 Master 1 Big Data & Intelligence Artificielle

🔗 GitHub :
https://github.com/nafy-dieye

---

## ⭐ Si ce projet vous plaît

N'hésitez pas à laisser une ⭐ sur le dépôt GitHub !
