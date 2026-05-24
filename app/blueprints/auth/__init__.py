"""Authentication blueprint — login, logout, register.

Registers the ``auth`` Blueprint and wires up:

- ``login_manager.user_loader`` so Flask-Login can reload the current user
  from the session on every request (Requirement 7.1).
- A ``before_app_request`` hook that marks the session as modified on every
  authenticated request, resetting the 30-minute inactivity timer
  (Requirement 7.6).
"""

from flask import Blueprint, session
from flask_login import current_user

from app.extensions import login_manager

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


# ---------------------------------------------------------------------------
# Flask-Login user loader
# ---------------------------------------------------------------------------


@login_manager.user_loader
def load_user(user_id: str):
    """Reload the :class:`~app.models.user.User` object from the session.

    Flask-Login calls this callback on every request that has an active
    session.  The *user_id* is the string representation of the value
    returned by ``User.get_id()`` (i.e. the integer primary key cast to
    ``str``).

    Args:
        user_id: String primary key stored in the session cookie.

    Returns:
        A :class:`~app.models.user.User` instance, or ``None`` if the user
        no longer exists in the database.
    """
    from app.services.repositories import UserRepository

    repo = UserRepository()
    return repo.find_by_id(int(user_id))


# ---------------------------------------------------------------------------
# Session timeout — Requirement 7.6
# ---------------------------------------------------------------------------


@auth_bp.before_app_request
def refresh_session() -> None:
    """Reset the 30-minute inactivity timer on every authenticated request.

    Setting ``session.modified = True`` causes Flask to re-issue the session
    cookie with a refreshed expiry, so the ``PERMANENT_SESSION_LIFETIME``
    countdown restarts from the most recent activity rather than from login.
    """
    if current_user.is_authenticated:
        session.modified = True


# ---------------------------------------------------------------------------
# Import routes to register them on the blueprint
# ---------------------------------------------------------------------------

from app.blueprints.auth import routes  # noqa: E402, F401
