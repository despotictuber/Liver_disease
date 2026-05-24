"""Database initialisation script for the Liver Disease Prediction System.

This module can be used in two ways:

1. As a Flask CLI command (preferred):
       flask init-db

   The command is registered automatically by ``create_app()`` in
   ``app/__init__.py``.

2. As a standalone script (convenience):
       python -m app.ml.init_db

   This mode creates a minimal Flask application using the ``FLASK_ENV``
   environment variable (defaults to ``development``) and then calls
   ``db.create_all()``.

Both modes import all five ORM models before calling ``db.create_all()``
so that SQLAlchemy's metadata is fully populated and every table is created.

Tables created:
    - users
    - patients
    - prediction_results
    - reports
    - model_logs

Requirements: 9.1, 9.2, 9.3, 9.4, 9.5
"""

from __future__ import annotations

import os


def init_db() -> None:
    """Import all models and call ``db.create_all()`` within the current app context.

    This function must be called inside an active Flask application context.
    It is invoked by both the Flask CLI command and the standalone entry point.
    """
    # Import all models so SQLAlchemy metadata is fully populated before
    # create_all() is called.  The models package re-exports every model, so a
    # single import is sufficient.
    from app.models import ModelLog, Patient, PredictionResult, Report, User  # noqa: F401
    from app.extensions import db

    db.create_all()

    print("Database initialised — the following tables were created (if not already present):")
    for table_name in sorted(db.metadata.tables.keys()):
        print(f"  • {table_name}")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from app import create_app

    config_name = os.environ.get("FLASK_ENV", "development")
    app = create_app(config_name)

    with app.app_context():
        init_db()
