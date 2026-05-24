"""Authentication blueprint routes.

Implements:
- GET  /auth/login   — render login form
- POST /auth/login   — authenticate user, handle failed-login counter and
                       account locking (Requirements 7.2, 7.3, 7.4)
- GET  /auth/logout  — invalidate session (Requirement 7.1)
- GET  /auth/register  — admin-only registration form
- POST /auth/register  — create a new user account (admin-only)
"""

import logging

from flask import flash, redirect, render_template, request, session, url_for
from flask_login import login_required, login_user, logout_user, current_user

from app.blueprints.auth import auth_bp
from app.blueprints.auth.decorators import role_required
from app.extensions import bcrypt
from app.models.user import User
from app.services.repositories import RepositoryError, UserRepository

logger = logging.getLogger(__name__)

# Number of consecutive failures before an account is locked (Requirement 7.4)
MAX_FAILED_LOGINS: int = 5


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Render the login form (GET) or authenticate the user (POST).

    On successful authentication the session is made permanent so that
    Flask honours ``PERMANENT_SESSION_LIFETIME`` (30 minutes).

    Returns:
        - GET: rendered ``auth/login.html`` template.
        - POST success: redirect to ``dashboard.index``.
        - POST failure: rendered ``auth/login.html`` with a 401 status and a
          flashed error message.
    """
    # Already authenticated — send straight to dashboard
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        repo = UserRepository()

        try:
            user = repo.find_by_username(username)
        except RepositoryError:
            logger.error("DB error during login for username=%r", username)
            flash("A system error occurred. Please try again later.", "danger")
            return render_template("auth/login.html"), 500

        # Unknown user
        if user is None:
            logger.warning("Login attempt for unknown username=%r", username)
            flash("Invalid username or password.", "danger")
            return render_template("auth/login.html"), 401

        # Locked account — reject before checking password
        if user.status == "locked":
            logger.warning(
                "Login attempt on locked account: username=%r user_id=%s",
                username,
                user.id,
            )
            flash(
                "This account has been locked due to too many failed login attempts. "
                "Please contact an administrator.",
                "danger",
            )
            return render_template("auth/login.html"), 401

        # Verify password
        if bcrypt.check_password_hash(user.password, password):
            # --- Success path ---
            # Reset failed-login counter
            try:
                (
                    repo.find_by_username(username)  # re-fetch is not needed here;
                    # use direct update via a dedicated reset method if available,
                    # otherwise update via ORM directly
                )
                from app.extensions import db

                db.session.query(User).filter(User.id == user.id).update(
                    {User.failed_logins: 0}, synchronize_session="fetch"
                )
                db.session.commit()
            except Exception:
                # Non-fatal — log but don't block login
                logger.warning(
                    "Could not reset failed_logins for user_id=%s", user.id
                )

            login_user(user)
            session.permanent = True  # honour PERMANENT_SESSION_LIFETIME

            logger.info(
                "Successful login: username=%r user_id=%s role=%s",
                user.username,
                user.id,
                user.role,
            )

            # Honour Flask-Login's "next" parameter (safe redirect)
            next_page = request.args.get("next")
            return redirect(next_page or url_for("dashboard.dashboard"))  # noqa: E501

        else:
            # --- Failure path ---
            try:
                repo.increment_failed_logins(user.id)
                # Re-fetch to get the updated counter
                updated_user = repo.find_by_username(username)
                failed_count = updated_user.failed_logins if updated_user else MAX_FAILED_LOGINS
            except RepositoryError:
                logger.error(
                    "DB error incrementing failed_logins for user_id=%s", user.id
                )
                failed_count = MAX_FAILED_LOGINS  # conservative: treat as threshold reached

            logger.warning(
                "Failed login attempt: username=%r user_id=%s failed_logins=%s",
                username,
                user.id,
                failed_count,
            )

            if failed_count >= MAX_FAILED_LOGINS:
                try:
                    repo.lock_account(user.id)
                except RepositoryError:
                    logger.error(
                        "DB error locking account for user_id=%s", user.id
                    )

                logger.warning(
                    "Account locked after %s failed attempts: username=%r user_id=%s",
                    failed_count,
                    username,
                    user.id,
                )
                flash(
                    "Your account has been locked after too many failed login attempts. "
                    "Please contact an administrator.",
                    "danger",
                )
            else:
                flash("Invalid username or password.", "danger")

            return render_template("auth/login.html"), 401

    # GET
    return render_template("auth/login.html")


# ---------------------------------------------------------------------------
# Logout
# ---------------------------------------------------------------------------


@auth_bp.route("/logout")
@login_required
def logout():
    """Invalidate the current session and redirect to the login page.

    Implements Requirement 7.1 (session invalidation on logout).
    """
    logger.info(
        "User logged out: username=%r user_id=%s",
        current_user.username,
        current_user.id,
    )
    logout_user()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("auth.login"))


# ---------------------------------------------------------------------------
# Register (admin-only)
# ---------------------------------------------------------------------------


@auth_bp.route("/register", methods=["GET", "POST"])
@login_required
@role_required("admin")
def register():
    """Render the user registration form (GET) or create a new user (POST).

    Only accessible to users with the ``admin`` role (Requirement 7.5).

    On POST, a new :class:`~app.models.user.User` is created with a
    bcrypt-hashed password and persisted via the ORM.
    """
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "user")

        # Basic server-side validation
        errors = {}
        if not username:
            errors["username"] = "Username is required."
        if not password or len(password) < 8:
            errors["password"] = "Password must be at least 8 characters."
        if role not in ("admin", "user"):
            errors["role"] = "Role must be 'admin' or 'user'."

        if errors:
            for msg in errors.values():
                flash(msg, "danger")
            return render_template("auth/register.html", errors=errors), 400

        # Check for duplicate username
        repo = UserRepository()
        try:
            existing = repo.find_by_username(username)
        except RepositoryError:
            flash("A system error occurred. Please try again later.", "danger")
            return render_template("auth/register.html"), 500

        if existing is not None:
            flash(f"Username '{username}' is already taken.", "danger")
            return render_template("auth/register.html"), 400

        # Hash password and persist
        hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")
        new_user = User(username=username, password=hashed_pw, role=role)

        try:
            from app.extensions import db

            db.session.add(new_user)
            db.session.commit()
        except Exception as exc:
            from app.extensions import db

            db.session.rollback()
            logger.error("Error creating user %r: %s", username, exc)
            flash("A system error occurred while creating the user.", "danger")
            return render_template("auth/register.html"), 500

        logger.info(
            "New user created by admin: username=%r role=%s created_by=%s",
            username,
            role,
            current_user.id,
        )
        flash(f"User '{username}' created successfully.", "success")
        return redirect(url_for("admin.users"))

    # GET
    return render_template("auth/register.html")
