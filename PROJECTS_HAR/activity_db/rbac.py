from functools import wraps
from django.shortcuts import redirect
from django.http import HttpResponseForbidden
from django.contrib.auth.decorators import login_required


# ─── ROLE-BASED ACCESS CONTROL DECORATOR ─────────────────────────────────────
# Usage:  @role_required('admin', 'researcher')
# Stack on top of @login_required in views.
# ─────────────────────────────────────────────────────────────────────────────

def role_required(*roles):
    """
    Decorator that restricts a view to users whose UserProfile.role
    is in the provided roles list.

    Example:
        @login_required
        @role_required('admin', 'researcher')
        def my_view(request): ...
    """
    def decorator(view_func):
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            # Must be authenticated first
            if not request.user.is_authenticated:
                return redirect('login')

            # Superusers bypass role checks
            if request.user.is_superuser:
                return view_func(request, *args, **kwargs)

            try:
                user_role = request.user.profile.role
            except Exception:
                return HttpResponseForbidden(
                    "<h2>403 — No role assigned to your account. "
                    "Contact an administrator.</h2>"
                )

            if user_role not in roles:
                return HttpResponseForbidden(
                    f"<h2>403 — Access Denied</h2>"
                    f"<p>Your role (<strong>{user_role}</strong>) does not have "
                    f"permission to access this page.</p>"
                    f"<p>Required role(s): {', '.join(roles)}</p>"
                    f"<p><a href='/dashboard/'>← Back to Dashboard</a></p>"
                )

            return view_func(request, *args, **kwargs)
        return _wrapped
    return decorator


def get_user_role(user):
    """Helper — returns role string or None."""
    try:
        return user.profile.role
    except Exception:
        return None


def is_admin(user):
    return get_user_role(user) == 'admin' or user.is_superuser

def is_researcher(user):
    return get_user_role(user) in ('admin', 'researcher') or user.is_superuser

def is_regular_user(user):
    return get_user_role(user) in ('admin', 'researcher', 'user') or user.is_superuser
