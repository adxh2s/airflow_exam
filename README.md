# Airflow Weather Prediction Exam

Ce projet implémente un pipeline ELT complet orchestré par Airflow 2.10, incluant la récupération de données météo, leur transformation, et un pipeline de Machine Learning avec sélection automatique du meilleur modèle.

## 🏗 Architecture
- **src/etl.py** : Gestion de l'API OpenWeatherMap et transformation JSON -> CSV.
- **src/ml.py** : Pipeline Scikit-Learn (Imputer, Scaler, Model) avec `RandomizedSearchCV`.
- **dags/** : Définition pure du DAG (Orchestration).
- **Docker** : Environnement isolé avec gestion des volumes `/app`.

## 🚀 Démarrage Rapide

### Pré-requis
- Docker et Docker Compose
- Une clé API OpenWeatherMap

### Installation
1. Configurer la variable d'environnement pour votre UID (Linux/Mac) :

`echo "AIRFLOW_UID=$(id -u)" > .env`

2. Lancer l'initialisation et le service :

`docker compose up airflow-init`
`docker compose up -d`

3. Accéder à l'interface : `http://localhost:8080` (login: airflow / airflow).

### Configuration Airflow
Dans l'interface (Admin -> Variables), ajoutez :
- `OPENWEATHER_API_KEY` : Votre clé API.
- `cities` : `["paris", "london", "washington"]` (déjà défini par défaut dans docker-compose).

## 🧪 Développement Local avec `uv`

Pour travailler sur les scripts `src/` sans Docker :

uv venv
source .venv/bin/activate
uv sync

### Structure
```

airflow-exam/
├── dags/
│   └── weather_prediction_dag.py   # Définition du DAG uniquement
├── src/
│   ├── __init__.py
│   ├── etl.py                      # Classes pour l'Extraction et la Transformation
│   └── ml.py                       # Classes pour le Machine Learning (Pipeline & Search)
├── data/                           # Dossier monté sur /app dans le conteneur
│   ├── raw_files/
│   └── clean_data/
├── Dockerfile                      # Image personnalisée avec Scikit-learn
├── docker-compose.yaml             # Orchestration des conteneurs
├── requirements.txt                # Dépendances Python
└── README.md                       # Documentation


```

