from django.db import models
from django.contrib.auth.models import User
from django.db.models.signals import post_save
from django.dispatch import receiver


# ─── USER PROFILE (RBAC) ─────────────────────────────────────────────────────
class UserProfile(models.Model):
    ROLE_CHOICES = [
        ('admin',      'Admin'),
        ('researcher', 'Researcher'),
        ('user',       'User'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default='user', db_index=True)
    # db_index=True on role → showcases single-column B-tree indexing (ADBMS concept)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=['role'], name='idx_userprofile_role'),
        ]

    def __str__(self):
        return f"{self.user.username} [{self.role}]"


@receiver(post_save, sender=User)
def create_user_profile(sender, instance, created, **kwargs):
    """Auto-creates a UserProfile whenever a new User is saved."""
    if created:
        UserProfile.objects.create(user=instance)


@receiver(post_save, sender=User)
def save_user_profile(sender, instance, **kwargs):
    if hasattr(instance, 'profile'):
        instance.profile.save()


# ─── MODEL VERSION (DEPLOYMENT) ───────────────────────────────────────────────
class ModelVersion(models.Model):
    name = models.CharField(max_length=50)
    version = models.CharField(max_length=20)

    file_path = models.CharField(max_length=200)

    # Performance tracking
    dataset_accuracy = models.FloatField()
    real_accuracy = models.FloatField(null=True, blank=True)
    accuracy_drop = models.FloatField(null=True, blank=True)

    # Deployment control
    is_active = models.BooleanField(default=True)
    is_best = models.BooleanField(default=False)
    traffic_percentage = models.FloatField(default=100.0)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.name} v{self.version}"


# USER ACTIVITY LOG
class ActivityLog(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="activity_logs"
    )

    activity = models.CharField(max_length=100, db_index=True)
    # Full timeline for multi-activity recordings e.g. "WALKING_DOWNSTAIRS → STANDING → WALKING_UPSTAIRS"
    activity_timeline = models.CharField(max_length=500, blank=True, null=True)
    # Structured segment data [{activity, start_win, end_win, win_count}]
    activity_segments = models.JSONField(blank=True, null=True)
    STATUS_CHOICES = [
        ('PENDING',    'Pending'),
        ('PROCESSING', 'Processing'),
        ('COMPLETED', 'Completed'),
        ('ERROR',      'Error'),
    ]
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='COMPLETED', db_index=True)
    error_message = models.TextField(blank=True, null=True)

    is_correct = models.BooleanField(null=True, blank=True)
    corrected_activity = models.CharField(max_length=150, blank=True, null=True)
    upload_file_name = models.CharField(max_length=255, blank=True, null=True)
    row_count = models.IntegerField(default=0)

    inference_time = models.FloatField()
    # memory_used_mb = models.FloatField(null=True, blank=True)
    total_windows = models.IntegerField(default=0)
    skipped_windows = models.IntegerField(default=0)
    sudden_events = models.IntegerField(default=0)
    
    # Stores predictions from all other loaded models for comparison
    ensemble_predictions = models.JSONField(blank=True, null=True)

    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)

    model_version = models.ForeignKey(
        ModelVersion,
        on_delete=models.SET_NULL,
        null=True
    )

    class Meta:
        ordering = ["-timestamp"]
        indexes = [
            models.Index(fields=["activity"]),
            models.Index(fields=["timestamp"]),
        ]

    def __str__(self):
        return f"{self.user.username} - {self.activity}"


# PER-WINDOW ACTIVITY LOG (FOR RESEARCHER COMPARISON)
class WindowLog(models.Model):
    activity_log = models.ForeignKey(
        ActivityLog,
        on_delete=models.CASCADE,
        related_name="window_logs"
    )
    window_index = models.IntegerField()
    predicted_activity = models.CharField(max_length=100)
    
    # Feedback
    is_correct = models.BooleanField(null=True, blank=True)
    corrected_activity = models.CharField(max_length=150, blank=True, null=True)
    is_sudden_event = models.BooleanField(default=False)
    model_votes = models.JSONField(blank=True, null=True)
    
    # Intelligence Metrics
    window_std = models.FloatField(default=0.0)
    confidence = models.FloatField(default=0.0)
    profile_dist = models.FloatField(default=0.0)
    
    # No feature_values here; vertically fragmented into WindowLogFeature
    
    class Meta:
        ordering = ["activity_log", "window_index"]
        indexes = [
            models.Index(fields=["predicted_activity"]),
        ]

    def __str__(self):
        return f"Log {self.activity_log.id} - Window {self.window_index}"


# VERTICAL FRAGMENTATION: HEAVY SENSOR DATA
class WindowLogFeature(models.Model):
    window_log = models.OneToOneField(
        WindowLog, 
        on_delete=models.CASCADE, 
        related_name="features"
    )
    feature_values = models.JSONField()

    class Meta:
        # No indexes typically needed here, accessed directly via 1:1 relation
        pass

    def __str__(self):
        return f"Features for {self.window_log}"


# ACTIVE ADBMS: ANOMALY TRIGGER EVENTS
class AnomalyEvent(models.Model):
    window_log = models.ForeignKey(
        WindowLog, 
        on_delete=models.CASCADE, 
        related_name="anomalies"
    )
    feature_name = models.CharField(max_length=150)
    z_score = models.FloatField()
    severity = models.CharField(max_length=50) # 'Outlier' or 'Extreme Outlier'
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-timestamp"]
        indexes = [
            models.Index(fields=["severity"]),
        ]

    def __str__(self):
        return f"{self.severity} on {self.feature_name} (Z={self.z_score})"


# EXPERIMENT TRACKING

class Experiment(models.Model):
    experiment_id = models.CharField(max_length=50, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.experiment_id


# MODEL PERFORMANCE (PER EXPERIMENT)
class ModelPerformance(models.Model):
    experiment = models.ForeignKey(
        Experiment,
        on_delete=models.CASCADE,
        related_name="performances"
    )

    model_name = models.CharField(max_length=50, db_index=True)

    dataset_accuracy = models.FloatField()
    real_accuracy = models.FloatField()
    drop = models.FloatField()

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["model_name", "created_at"]),
            models.Index(fields=["experiment", "model_name"]),
        ]

    def __str__(self):
        return f"{self.model_name} - {self.experiment.experiment_id}"