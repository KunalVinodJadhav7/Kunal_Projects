import random
from .models import ModelVersion

def select_model():

    active_models = ModelVersion.objects.filter(is_active=True)

    if not active_models:
        return None

    rand = random.uniform(0, 100)
    cumulative = 0

    for model in active_models:
        cumulative += model.traffic_percentage
        if rand <= cumulative:
            return model

    return active_models.first()