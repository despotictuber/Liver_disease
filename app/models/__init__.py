"""ORM models package.

Importing from this package exposes all five SQLAlchemy models so that
``from app.models import User, Patient, ...`` works from anywhere in the
application, and so that ``db.create_all()`` can discover every table
without requiring individual imports at the call site.
"""

from app.models.model_log import ModelLog
from app.models.patient import Patient
from app.models.prediction_result import PredictionResult
from app.models.report import Report
from app.models.user import User

__all__ = [
    "User",
    "Patient",
    "PredictionResult",
    "Report",
    "ModelLog",
]
