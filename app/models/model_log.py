"""SQLAlchemy ORM model for the ``model_logs`` table.

Implements Requirement 9.5: model training logs containing evaluation metrics,
the selected feature set (JSON), training timestamp, and deployment status.
"""

from datetime import datetime

from app.extensions import db


class ModelLog(db.Model):
    """Represents a training run record for a machine learning model version."""

    __tablename__ = "model_logs"

    id = db.Column(db.Integer, primary_key=True)
    algorithm = db.Column(db.String(50), nullable=False)

    # Evaluation metrics
    accuracy = db.Column(db.Float, nullable=False)
    precision_score = db.Column(db.Float, nullable=False)
    recall = db.Column(db.Float, nullable=False)
    f1_score = db.Column(db.Float, nullable=False)

    # Confusion matrix components
    tp = db.Column(db.Integer, nullable=False)
    tn = db.Column(db.Integer, nullable=False)
    fp = db.Column(db.Integer, nullable=False)
    fn = db.Column(db.Integer, nullable=False)

    # JSON array of selected feature names (e.g. '["age", "albumin", ...]')
    feature_set = db.Column(db.Text, nullable=False)

    trained_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    deployed = db.Column(db.Boolean, nullable=False, default=False)

    def __repr__(self) -> str:
        return (
            f"<ModelLog id={self.id!r} algorithm={self.algorithm!r} "
            f"accuracy={self.accuracy!r} deployed={self.deployed!r} "
            f"trained_at={self.trained_at!r}>"
        )
