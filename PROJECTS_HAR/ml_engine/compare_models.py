import json

def compare_model(model_name="LogisticRegression"):
    with open("ml_engine/model_report.json") as f:
        dataset = json.load(f)

    with open("ml_engine/real_metrics.json") as f:
        real = json.load(f)

    dataset_acc = dataset[model_name]["accuracy"]
    real_acc = real[model_name]["accuracy"]

    return {
        "dataset_accuracy": dataset_acc,
        "real_accuracy": real_acc,
        "drop": dataset_acc - real_acc
    }