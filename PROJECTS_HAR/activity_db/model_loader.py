import joblib
import os
from django.conf import settings
from .models import ModelVersion

_loaded_models = {}

def get_model(model_obj):

    if model_obj.id not in _loaded_models:

        model_path = os.path.join(
            settings.BASE_DIR,
            model_obj.file_path
        )

        _loaded_models[model_obj.id] = joblib.load(model_path)

    return _loaded_models[model_obj.id]