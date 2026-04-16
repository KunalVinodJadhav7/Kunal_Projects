from fileinput import filename
import time

from django.shortcuts import render

# Create your views here.
import pandas as pd
import joblib
import os
from django.conf import settings

from ml_engine.har_feature_mapper import extract_har_features


def create_windows(df, window_size=128, step=64):
    windows = []

    for i in range(0, len(df) - window_size, step):
        window = df.iloc[i:i + window_size]
        windows.append(window)

    return windows

from activity_db.models import ActivityLog, ModelVersion

def process_uploaded_data(df, filename_str, user):

    # Load model + feature columns
    model_path = os.path.join(settings.BASE_DIR, "ml_engine", "models", "best_model.pkl")
    cols_path = os.path.join(settings.BASE_DIR, "ml_engine", "models", "feature_columns.pkl")

    model = joblib.load(model_path)
    cols = joblib.load(cols_path)

    windows = create_windows(df)

    results = []

    active_model = ModelVersion.objects.filter(is_active=True).first()

    for w in windows:
        features_df = extract_har_features(w)

        # Align columns
        features_df = features_df.reindex(columns=cols, fill_value=0)

        t_start = time.time()
        pred = model.predict(features_df)[0]
        inf_time = time.time() - t_start

        log_entry = ActivityLog.objects.create(
            user=user if user.is_authenticated else None,
            activity=str(pred),
            inference_time=inf_time,
            model_version=active_model,
            upload_file_name=filename_str
        )

        results.append({
            "id": log_entry.id,
            "activity": pred
        })

    return results

def run_model(request):

    if request.method == "POST":
        file = request.FILES.get("file")

        if not file:
            return render(request, "upload.html", {"error": "Please upload a file"})

        try:
            # ✅ Save uploaded file to server first
            filename = f"{int(time.time())}_{file.name}"
            file_path = os.path.join(settings.UPLOAD_DIR, filename)

            with open(file_path, 'wb+') as destination:
                for chunk in file.chunks():
                    destination.write(chunk)

            # ✅ Read CSV from saved file
            df = pd.read_csv(file_path)

            results = process_uploaded_data(df, filename, request.user)

            return render(request, "result.html", {"results": results, "file_path": file_path})

        except Exception as e:
            return render(request, "upload.html", {"error": str(e)})

    return render(request, "upload.html")



def handle_uploaded_file(f):
    upload_path = os.path.join(settings.MEDIA_ROOT, f.name)

    with open(upload_path, 'wb+') as destination:
        for chunk in f.chunks():
            destination.write(chunk)

    return upload_path