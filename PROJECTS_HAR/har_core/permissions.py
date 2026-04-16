# har_core/permissions.py

from django.contrib.auth.decorators import user_passes_test

def is_admin(user):
    return user.is_superuser

def is_researcher(user):
    return user.groups.filter(name='Researcher').exists()

def is_student(user):
    return user.groups.filter(name='Student').exists()

admin_required = user_passes_test(is_admin)
researcher_required = user_passes_test(is_researcher)
student_required = user_passes_test(is_student)