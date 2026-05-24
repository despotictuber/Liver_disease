"""Custom decorators for the auth blueprint.

Provides role-based access control on top of Flask-Login's
``@login_required`` decorator.

Implements Requirement 7.5.
"""

from functools import wraps

from flask import abort
from flask_login import current_user


def role_required(role: str):
    """Decorator that restricts a view to users with a specific role.

    Must be applied *after* ``@login_required`` so that
    ``current_user`` is guaranteed to be authenticated by the time
    this decorator runs.

    Args:
        role: The required role string (e.g. ``"admin"``).

    Returns:
        A decorator that aborts with HTTP 403 if the authenticated
        user's role does not match *role*.

    Example::

        @auth_bp.route("/admin/users")
        @login_required
        @role_required("admin")
        def admin_users():
            ...
    """

    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated or current_user.role != role:
                abort(403)
            return f(*args, **kwargs)

        return decorated_function

    return decorator
