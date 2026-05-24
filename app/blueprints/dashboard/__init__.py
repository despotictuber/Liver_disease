"""Dashboard blueprint — summary statistics and visualisations."""

from flask import Blueprint

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")

from app.blueprints.dashboard import routes  # noqa: E402, F401
