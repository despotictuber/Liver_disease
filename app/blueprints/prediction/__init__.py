"""Prediction blueprint — patient form and prediction results."""

from flask import Blueprint

prediction_bp = Blueprint("prediction", __name__, url_prefix="/predict")

from app.blueprints.prediction import routes  # noqa: E402, F401
