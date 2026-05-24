"""SQLAlchemy ORM model for the ``patients`` table.

Implements Requirement 9.1: patient records containing demographic data and
all ten submitted medical parameter values.
"""

from datetime import datetime

from app.extensions import db


class Patient(db.Model):
    """Represents a patient record submitted for liver disease prediction."""

    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    age = db.Column(db.Integer, nullable=False)
    gender = db.Column(db.Enum("Male", "Female"), nullable=False)

    # Liver function test parameters
    total_bilirubin = db.Column(db.Float, nullable=False)
    direct_bilirubin = db.Column(db.Float, nullable=False)
    alkaline_phosphotase = db.Column(db.Integer, nullable=False)
    alamine_aminotransferase = db.Column(db.Integer, nullable=False)
    aspartate_aminotransferase = db.Column(db.Integer, nullable=False)
    total_proteins = db.Column(db.Float, nullable=False)
    albumin = db.Column(db.Float, nullable=False)
    albumin_globulin_ratio = db.Column(db.Float, nullable=False)

    # Audit fields
    created_by = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    # Relationships
    predictions = db.relationship("PredictionResult", backref="patient", lazy=True)

    def __repr__(self) -> str:
        return (
            f"<Patient id={self.id!r} age={self.age!r} gender={self.gender!r} "
            f"created_by={self.created_by!r}>"
        )
