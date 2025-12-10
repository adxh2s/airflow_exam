from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable
from airflow.utils.task_group import TaskGroup
from datetime import datetime, timedelta
import sys
import os

# Ajout du dossier src au path pour l'import des classes
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from etl import WeatherFetcher, DataTransformer
from ml import WeatherMLPipeline

# Arguments par défaut (Best Practice)
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=1),
}

# Wrapper functions pour instancier les classes dans les tâches
def task_fetch_weather(**kwargs):
    cities = Variable.get("cities", deserialize_json=True)
    api_key = Variable.get("OPENWEATHER_API_KEY")
    fetcher = WeatherFetcher(api_key=api_key)
    fetcher.fetch_and_save(cities)

def task_transform_dashboard(**kwargs):
    transformer = DataTransformer()
    transformer.process(n_files=20, output_filename='data.csv')

def task_transform_ml(**kwargs):
    transformer = DataTransformer()
    transformer.process(n_files=None, output_filename='fulldata.csv')

def task_train_model(model_type, **kwargs):
    trainer = WeatherMLPipeline()
    score = trainer.train_and_evaluate(model_type)
    # Push du score dans XCom
    kwargs['ti'].xcom_push(key=f'score_{model_type}', value=score)

def task_select_best(**kwargs):
    ti = kwargs['ti']
    # Récupération des scores via XCom
    score_linear = ti.xcom_pull(key='score_linear', task_ids='training_group.train_linear')
    score_tree = ti.xcom_pull(key='score_tree', task_ids='training_group.train_tree')
    score_forest = ti.xcom_pull(key='score_forest', task_ids='training_group.train_forest')
    
    scores = {
        'linear': score_linear, 
        'tree': score_tree, 
        'forest': score_forest
    }
    
    # Filtrer les échecs (-999)
    valid_scores = {k: v for k, v in scores.items() if v is not None and v > -999}
    
    if not valid_scores:
        print("Aucun modèle valide entraîné.")
        return

    # 'neg_mean_squared_error' : le plus proche de 0 est le meilleur (le plus grand algébriquement)
    best_model_name = max(valid_scores, key=valid_scores.get)
    print(f"Meilleur modèle : {best_model_name} avec score {valid_scores[best_model_name]}")
    
    # Sauvegarde finale
    pipeline = WeatherMLPipeline()
    pipeline.save_best_model(best_model_name)

with DAG(
    'weather_prediction_dag',
    default_args=default_args,
    description='Examen Airflow ELT + ML Pipeline',
    schedule_interval='* * * * *',  # Toutes les minutes
    start_date=datetime(2025, 1, 1), # Start_date statique (Best Practice)
    catchup=False,
    tags=['exam', 'datascientest'],
) as dag:

    # 1. Extraction
    fetch_weather = PythonOperator(
        task_id='fetch_weather',
        python_callable=task_fetch_weather
    )

    # 2. & 3. Transformations parallèles
    transform_dashboard = PythonOperator(
        task_id='transform_dashboard',
        python_callable=task_transform_dashboard
    )

    transform_ml = PythonOperator(
        task_id='transform_ml',
        python_callable=task_transform_ml
    )

    # 4. Entraînement en parallèle (TaskGroup)
    with TaskGroup("training_group") as training_group:
        train_linear = PythonOperator(
            task_id='train_linear',
            python_callable=task_train_model,
            op_kwargs={'model_type': 'linear'}
        )
        
        train_tree = PythonOperator(
            task_id='train_tree',
            python_callable=task_train_model,
            op_kwargs={'model_type': 'tree'}
        )
        
        train_forest = PythonOperator(
            task_id='train_forest',
            python_callable=task_train_model,
            op_kwargs={'model_type': 'forest'}
        )

    # 5. Sélection et Sauvegarde
    select_best_model = PythonOperator(
        task_id='select_best_model',
        python_callable=task_select_best
    )

    # Ordonnancement
    fetch_weather >> [transform_dashboard, transform_ml]
    transform_ml >> training_group >> select_best_model
