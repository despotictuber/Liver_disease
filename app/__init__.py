"""Flask Application Factory for the Liver Disease Prediction System."""

import logging
import os
import uuid
from datetime import datetime

from flask import Flask, jsonify, redirect, render_template, url_for

from app.config import config_map
from app.extensions import bcrypt, db, login_manager


def create_app(config_name: str = "development") -> Flask:
    """Create and configure the Flask application.

    Args:
        config_name: One of 'development', 'production', or 'testing'.

    Returns:
        A configured Flask application instance.
    """
    app = Flask(__name__, template_folder="templates", static_folder="static")

    # Load configuration
    cfg = config_map.get(config_name, config_map["development"])
    app.config.from_object(cfg)

    # Configure logging
    _configure_logging(app)

    # Initialise extensions (bind to app)
    db.init_app(app)
    login_manager.init_app(app)
    bcrypt.init_app(app)

    # Register blueprints
    _register_blueprints(app)

    # Startup artifact check (Requirement 10.4)
    # Skip during CLI commands (e.g. train-models, init-db) and testing.
    # Also skip if SKIP_ARTIFACT_CHECK env var is set (useful for first-run training).
    skip_check = (
        app.config.get("SKIP_ARTIFACT_CHECK", False)
        or os.environ.get("SKIP_ARTIFACT_CHECK", "").lower() in ("1", "true", "yes")
    )
    if not skip_check:
        _check_prediction_artifacts(app)

    # Root redirect
    @app.route("/")
    def index():
        from flask_login import current_user
        if current_user.is_authenticated:
            return redirect(url_for("dashboard.dashboard"))
        return redirect(url_for("auth.login"))

    # Register global error handlers
    _register_error_handlers(app)

    # Register CLI commands
    _register_cli_commands(app)

    app.logger.info("Application created with config: %s", config_name)
    return app


def _check_prediction_artifacts(app: Flask) -> None:
    """Verify all model artifacts are present and loadable at startup."""
    from app.services.prediction_engine import PredictionEngine

    artifact_dir = app.config.get("ARTIFACT_DIR")
    try:
        PredictionEngine(artifacts_dir=artifact_dir)
        app.logger.info("PredictionEngine startup check passed.")
    except RuntimeError as exc:
        app.logger.critical("PredictionEngine startup check FAILED: %s", exc)
        raise


def _register_cli_commands(app: Flask) -> None:
    """Register Flask CLI commands."""
    import click

    @app.cli.command("init-db")
    def init_db_command() -> None:
        """Create all database tables (users, patients, prediction_results, reports, model_logs).

        Imports all ORM models to ensure SQLAlchemy metadata is fully populated,
        then calls db.create_all() to create any tables that do not yet exist.

        Usage:
            flask init-db
        """
        from app.ml.init_db import init_db

        init_db()
        click.echo("✓ flask init-db complete.")

    @app.cli.command("train-models")
    @click.argument("dataset_path")
    def train_models_command(dataset_path: str) -> None:
        """Train all four ML models on the ILPD dataset.

        DATASET_PATH: Path to the ILPD CSV file.
        """
        from app.ml.trainer import ModelTrainer
        from app.services.repositories import ModelLogRepository

        trainer = ModelTrainer()
        repo = ModelLogRepository()

        click.echo(f"Starting model training on: {dataset_path}")
        results = trainer.train_all(dataset_path, model_log_repo=repo)

        click.echo("\n=== Training Summary ===")
        for algo, trained_model in results.items():
            m = trained_model.metrics
            click.echo(
                f"{algo:25s} | acc={m.accuracy:.4f} | prec={m.precision:.4f} | "
                f"recall={m.recall:.4f} | f1={m.f1_score:.4f} | cv={trained_model.cv_score:.4f}"
            )

        best = max(results, key=lambda a: results[a].metrics.accuracy)
        click.echo(f"\nBest model: {best} (accuracy={results[best].metrics.accuracy:.4f})")
        click.echo("✓ Training complete. Artifacts saved to app/ml/artifacts/")


def _configure_logging(app: Flask) -> None:
    """Set up persistent file-based logging with ISO 8601 timestamps."""
    log_level = logging.DEBUG if app.config.get("DEBUG") else logging.INFO
    log_dir = app.config.get("LOG_DIR", "logs")
    os.makedirs(log_dir, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = logging.FileHandler(os.path.join(log_dir, "app.log"))
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    # Attach to the root logger so all modules benefit
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    if not root_logger.handlers:
        root_logger.addHandler(file_handler)

    app.logger.setLevel(log_level)


def _register_blueprints(app: Flask) -> None:
    """Import and register all application blueprints."""
    from app.blueprints.auth import auth_bp
    from app.blueprints.prediction import prediction_bp
    from app.blueprints.reports import reports_bp
    from app.blueprints.dashboard import dashboard_bp
    from app.blueprints.admin import admin_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(reports_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(admin_bp)


def _register_error_handlers(app: Flask) -> None:
    """Register global HTTP error handlers."""

    @app.errorhandler(401)
    def unauthorized(e):
        app.logger.warning("401 Unauthorized at %s: %s", datetime.utcnow().isoformat(), e)
        return render_template("errors/401.html"), 401

    @app.errorhandler(403)
    def forbidden(e):
        app.logger.warning("403 Forbidden at %s: %s", datetime.utcnow().isoformat(), e)
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(e):
        app.logger.warning("404 Not Found: %s", e)
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def internal_error(e):
        reference_code = str(uuid.uuid4())[:8].upper()
        app.logger.error(
            "500 Internal Server Error [ref=%s] at %s: %s",
            reference_code,
            datetime.utcnow().isoformat(),
            e,
            exc_info=True,
        )
        return render_template("errors/500.html", reference_code=reference_code), 500

    @app.errorhandler(503)
    def service_unavailable(e):
        app.logger.error(
            "503 Service Unavailable (DB connectivity failure) at %s: %s",
            datetime.utcnow().isoformat(),
            e,
        )
        return render_template("errors/503.html"), 503
