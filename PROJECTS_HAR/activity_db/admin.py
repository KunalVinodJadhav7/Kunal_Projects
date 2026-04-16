from django.contrib import admin
from .models import ActivityLog, ModelVersion, ModelPerformance, Experiment, UserProfile


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display  = ('user', 'role', 'created_at')
    list_filter   = ('role',)
    search_fields = ('user__username', 'user__email')
    list_editable = ('role',)


@admin.register(ActivityLog)
class ActivityLogAdmin(admin.ModelAdmin):
    list_display   = ('user', 'activity', 'is_correct', 'corrected_activity', 'inference_time', 'timestamp')
    list_filter    = ('activity', 'is_correct')
    search_fields  = ('user__username', 'activity')
    date_hierarchy = 'timestamp'


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display  = ('name', 'version', 'dataset_accuracy', 'is_active', 'is_best', 'traffic_percentage')
    list_filter   = ('is_active', 'is_best')
    list_editable = ('is_active', 'traffic_percentage')


@admin.register(Experiment)
class ExperimentAdmin(admin.ModelAdmin):
    list_display = ('experiment_id', 'created_at')


@admin.register(ModelPerformance)
class ModelPerformanceAdmin(admin.ModelAdmin):
    list_display = ('model_name', 'experiment', 'dataset_accuracy', 'real_accuracy', 'drop')
    list_filter  = ('model_name',)