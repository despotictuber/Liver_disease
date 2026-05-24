"""Admin blueprint — user management and model logs.

Implements Requirements 7.5, 8.3, and 8.4.
"""

import json
import logging

from flask import abort, flash, redirect, render_template, url_for
from flask_login import login_required

from app.blueprints.admin import admin_bp
from app.blueprints.auth.decorators import role_required
from app.services.repositories import (
    ModelLogRepository,
    RepositoryError,
    UserRepository,
)

logger = logging.getLogger(__name__)


@admin_bp.route("/model-logs")
@login_required
@role_required("admin")
def model_logs():
    """List all model training versions with metrics and confusion matrix data.

    Retrieves all :class:`~app.models.model_log.ModelLog` records via
    :meth:`ModelLogRepository.get_all_versions` and renders them with
    per-algorithm accuracy, precision, recall, F1-score, and confusion
    matrix (TP, TN, FP, FN) values.

    Returns HTTP 503 if the database is unreachable.

    Implements Requirements 8.3, 8.4.
    """
    try:
        logs = ModelLogRepository().get_all_versions()
    except RepositoryError as exc:
        logger.error("Admin model-logs: failed to load model versions: %s", exc)
        abort(503)

    # Parse the JSON feature_set for each log so the template can iterate it
    parsed_logs = []
    for log in logs:
        try:
            features = json.loads(log.feature_set) if log.feature_set else []
        except (ValueError, TypeError):
            features = []
        parsed_logs.append({"log": log, "features": features})

    return render_template("admin/model_logs.html", parsed_logs=parsed_logs)


@admin_bp.route("/users")
@login_required
@role_required("admin")
def users():
    """List all user accounts with status and failed-login counts.

    Returns HTTP 503 if the database is unreachable.

    Implements Requirement 7.5.
    """
    try:
        all_users = UserRepository().get_all()
    except RepositoryError as exc:
        logger.error("Admin users: failed to load users: %s", exc)
        abort(503)

    return render_template("admin/users.html", users=all_users)


@admin_bp.route("/users/<int:user_id>/lock", methods=["POST"])
@login_required
@role_required("admin")
def lock_user(user_id: int):
    """Lock a user account.

    Sets the account status to 'locked' via
    :meth:`UserRepository.lock_account`.

    Implements Requirement 7.5.
    """
    try:
        UserRepository().lock_account(user_id)
        flash(f"User account #{user_id} has been locked.", "success")
    except RepositoryError as exc:
        logger.error("Admin lock_user: failed to lock user_id=%s: %s", user_id, exc)
        flash("Failed to lock account due to a database error.", "danger")

    return redirect(url_for("admin.users"))


@admin_bp.route("/users/<int:user_id>/unlock", methods=["POST"])
@login_required
@role_required("admin")
def unlock_user(user_id: int):
    """Unlock a user account and reset the failed-login counter.

    Sets the account status to 'active' and resets ``failed_logins`` to 0
    via :meth:`UserRepository.unlock_account`.

    Implements Requirement 7.5.
    """
    try:
        UserRepository().unlock_account(user_id)
        flash(f"User account #{user_id} has been unlocked.", "success")
    except RepositoryError as exc:
        logger.error(
            "Admin unlock_user: failed to unlock user_id=%s: %s", user_id, exc
        )
        flash("Failed to unlock account due to a database error.", "danger")

    return redirect(url_for("admin.users"))
