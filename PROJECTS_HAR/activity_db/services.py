import json
from django.utils.timezone import now
from .models import Experiment, ModelPerformance
import os
from django.conf import settings

def load_all_metrics():
    dataset_path = os.path.join(settings.BASE_DIR, "ml_engine", "models", "model_report.json")
    real_path = os.path.join(settings.BASE_DIR, "ml_engine", "models", "real_metrics.json")

    dataset = {}
    real = {}

    if os.path.exists(dataset_path):
        with open(dataset_path) as f:
            dataset = json.load(f)

    if os.path.exists(real_path):
        with open(real_path) as f:
            real = json.load(f)

    return dataset, real

def compare_all_models():
    dataset, real = load_all_metrics()

    results = []

    for model in dataset:
        dataset_acc = dataset[model]["accuracy"]
        real_acc = real.get(model, {}).get("accuracy", 0)

        drop = dataset_acc - real_acc

        results.append({
            "model": model,
            "dataset_acc": round(dataset_acc * 100, 2),
            "real_acc": round(real_acc * 100, 2),
            "drop": round(drop * 100, 2)
        })

    return results


def store_results(results):
    experiment_id = now().strftime("%Y%m%d%H%M%S")

    experiment = Experiment.objects.create(experiment_id=experiment_id)

    for r in results:
        ModelPerformance.objects.create(
            experiment=experiment,
            model_name=r["model"],
            dataset_accuracy=r["dataset_acc"],
            real_accuracy=r["real_acc"],
            drop=r["drop"]
        )

    return experiment

# 🚀 NEW: STORE + RETURN
def run_experiment_and_store():
    results = compare_all_models()

    if not results:
        return None, []

    experiment_id = now().strftime("%Y%m%d%H%M%S")
    experiment = Experiment.objects.create(experiment_id=experiment_id)

    for r in results:
        ModelPerformance.objects.create(
            experiment=experiment,
            model_name=r["model"],
            dataset_accuracy=r["dataset_acc"],
            real_accuracy=r["real_acc"],
            drop=r["drop"]
        )

    return experiment, results