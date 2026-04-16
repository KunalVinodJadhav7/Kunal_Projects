from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

import numpy as np
import time

from .model_router import select_model
from .model_loader import get_model
from .models import ActivityLog


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def predict_activity(request):

    model_obj = select_model()

    if not model_obj:
        return Response({"error": "No active model"}, status=500)

    model = get_model(model_obj)

    try:
        # ✅ Safe feature extraction
        features = np.array([[
            float(request.data.get('feature1', 0)),
            float(request.data.get('feature2', 0)),
            float(request.data.get('feature3', 0)),
            float(request.data.get('feature4', 0)),
            float(request.data.get('feature5', 0)),
            float(request.data.get('feature6', 0)),
        ]])

        start = time.time()

        prediction = model.predict(features)[0]
        inference_time = time.time() - start

        # ✅ Save log
        ActivityLog.objects.create(
            user=request.user,
            activity=str(prediction),
            inference_time=inference_time,
            model_version=model_obj
        )

        return Response({
            "model_used": model_obj.version,
            "activity": prediction,
            "inference_time": float(f"{inference_time:.5f}")
        })

    except Exception as e:
        return Response({"error": str(e)}, status=400)