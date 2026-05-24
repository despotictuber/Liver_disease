"""SQLAlchemy ORM model for the ``users`` table.

Implements Requirement 9.3: user accounts with username, hashed password,
role, account status, and failed-login counter.
"""

from datetime import datetime

from flask_login import UserMixin

from app.extensions import db


class User(db.Model, UserMixin):
    """Represents an authenticated system user (healthcare professional or admin).

    Inherits :class:`flask_login.UserMixin` to satisfy Flask-Login's interface
    (``is_authenticated``, ``is_active``, ``get_id()``, etc.).
    """

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)  # bcrypt hash
    role = db.Column(db.Enum("admin", "user"), nullable=False, default="user")
    status = db.Column(db.Enum("active", "locked"), nullable=False, default="active")
    failed_logins = db.Column(db.Integer, nullable=False, default=0)
    created_at = db.Column(
        db.DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    patients = db.relationship("Patient", backref="creator", lazy=True)

    def __repr__(self) -> str:
        return (
            f"<User id={self.id!r} username={self.username!r} "
            f"role={self.role!r} status={self.status!r}>"
        )
