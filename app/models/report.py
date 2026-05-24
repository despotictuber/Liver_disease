"""SQLAlchemy ORM model for the ``reports`` table.

Implements Requirement 9.4: generated reports with a UUID4 primary key,
prediction FK, optional file path, and generation timestamp.
"""

from datetime import datetime

from app.extensions import db


class Report(db.Model):
    """Represents a generated PDF report linked to a prediction result."""

    __tablename__ = "reports"

    # UUID4 string used as the primary key (VARCHAR(36))
    id = db.Column(db.String(36), primary_key=True)
    prediction_id = db.Column(
        db.Integer, db.ForeignKey("prediction_results.id"), nullable=False
    )
    # NULL when the report is served from memory rather than stored on disk
    file_path = db.Column(db.String(500), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self) -> str:
        return (
            f"<Report id={self.id!r} prediction_id={self.prediction_id!r} "
            f"file_path={self.file_path!r}>"
        )
