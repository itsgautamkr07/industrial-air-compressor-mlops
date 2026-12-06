import os
from prefect import flow, task
from src.generate_data import main as generate_datasets
from src.data_pipeline import run_data_pipeline
from src.features import materialize_feature_store
from src.train import train_and_register
from src.evaluate import evaluate_locked_tests
@task(name="Generate / Load Dataset")
def task_generate_or_load():
    if not (os.path.exists("data/raw/V1.csv") and os.path.exists("data/raw/V2.csv")):
        generate_datasets()
    else:
        print("Loaded existing versioned datasets: data/raw/V1.csv and data/raw/V2.csv")
@task(name="Preprocess Data")
def task_preprocess():
    run_data_pipeline()
@task(name="Create Features")
def task_create_features():
    materialize_feature_store()
@task(name="Train Models")
def task_train_models():
    train_and_register()
@task(name="Evaluate and Register")
def task_evaluate_and_register():
    evaluate_locked_tests()
@flow(name="Industrial-Compressor-MLOps-Flow")
def compressor_mlops_flow():
    task_generate_or_load()
    task_preprocess()
    task_create_features()
    task_train_models()
    task_evaluate_and_register()
if __name__ == "__main__":
    compressor_mlops_flow()
