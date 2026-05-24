"""SQLAlchemy ORM model for the ``prediction_results`` table.

Implements Requirement 9.2: prediction results containing the patient FK,
algorithm used, binary label, probability score, and timestamp.
"""

from datetime import datetime

from app.extensions import db


class PredictionResult(db.Model):
    """Represents the output of a liver disease prediction for a patient."""

    __tablename__ = "prediction_results"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(
        db.Integer, db.ForeignKey("patients.id"), nullable=False
    )
    algorithm = db.Column(db.String(50), nullable=False)
    label = db.Column(db.String(50), nullable=False)
    probability = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    # Relationships
    reports = db.relationship("Report", backref="prediction", lazy=True)

    def __repr__(self) -> str:
        return (
            f"<PredictionResult id={self.id!r} patient_id={self.patient_id!r} "
            f"algorithm={self.algorithm!r} label={self.label!r} "
            f"probability={self.probability!r}>"
        )
