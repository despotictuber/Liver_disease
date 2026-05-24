"""Repository layer for the Liver Disease Prediction System.

Each repository class encapsulates all database access for its domain entity
using SQLAlchemy ORM operations or ``text()`` with bound parameters — no raw
string interpolation is used anywhere in this module.

Implements Requirements:
- 9.1  Patient records persistence
- 9.2  Prediction results persistence
- 9.3  User account persistence
- 9.4  Report persistence
- 9.5  Model training log persistence
- 9.6  Parameterized queries (SQL injection prevention)
"""

from __future__ import annotations

import logging
from typing import Optional

import sqlalchemy.exc

from app.extensions import db
from app.models.model_log import ModelLog
from app.models.patient import Patient
from app.models.prediction_result import PredictionResult
from app.models.report import Report
from app.models.user import User

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain exception
# ---------------------------------------------------------------------------


class RepositoryError(Exception):
    """Raised when a database operation fails.

    Wraps low-level SQLAlchemy exceptions so that callers do not need to
    import SQLAlchemy directly and so that the error boundary is explicit.
    """


# ---------------------------------------------------------------------------
# PatientRepository
# ---------------------------------------------------------------------------


class PatientRepository:
    """Persistence operations for :class:`~app.models.patient.Patient` records.

    Implements Requirement 9.1.
    """

    def save(self, patient: Patient) -> Patient:
        """Persist a new patient record and return it with its generated PK.

        Args:
            patient: An unsaved :class:`Patient` ORM instance.

        Returns:
            The same instance after ``db.session.commit()`` has populated
            ``patient.id``.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            db.session.add(patient)
            db.session.commit()
            return patient
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error("OperationalError saving patient: %s", exc)
            raise RepositoryError("Database connection error while saving patient") from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error("SQLAlchemyError saving patient: %s", exc)
            raise RepositoryError("Database error while saving patient") from exc

    def find_by_id(self, patient_id: int) -> Optional[Patient]:
        """Return the patient with the given primary key, or ``None``.

        Args:
            patient_id: The integer primary key of the patient.

        Returns:
            A :class:`Patient` instance, or ``None`` if not found.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return db.session.get(Patient, patient_id)
        except sqlalchemy.exc.OperationalError as exc:
            logger.error("OperationalError finding patient by id=%s: %s", patient_id, exc)
            raise RepositoryError("Database connection error while fetching patient") from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error("SQLAlchemyError finding patient by id=%s: %s", patient_id, exc)
            raise RepositoryError("Database error while fetching patient") from exc


# ---------------------------------------------------------------------------
# PredictionRepository
# ---------------------------------------------------------------------------


class PredictionRepository:
    """Persistence operations for :class:`~app.models.prediction_result.PredictionResult`.

    Implements Requirement 9.2.
    """

    #: Label value that counts as a positive (liver disease detected) result.
    POSITIVE_LABEL = "Liver Disease Detected"
    #: Label value that counts as a negative result.
    NEGATIVE_LABEL = "No Liver Disease Detected"

    def save(self, result: PredictionResult) -> PredictionResult:
        """Persist a prediction result and return it with its generated PK.

        Args:
            result: An unsaved :class:`PredictionResult` ORM instance.

        Returns:
            The same instance after commit.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            db.session.add(result)
            db.session.commit()
            return result
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error("OperationalError saving prediction result: %s", exc)
            raise RepositoryError(
                "Database connection error while saving prediction result"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error("SQLAlchemyError saving prediction result: %s", exc)
            raise RepositoryError("Database error while saving prediction result") from exc

    def find_by_id(self, prediction_id: int) -> Optional[PredictionResult]:
        """Return the prediction result with the given primary key, or ``None``.

        Args:
            prediction_id: The integer primary key of the prediction result.

        Returns:
            A :class:`PredictionResult` instance, or ``None`` if not found.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return db.session.get(PredictionResult, prediction_id)
        except sqlalchemy.exc.OperationalError as exc:
            logger.error(
                "OperationalError finding prediction by id=%s: %s", prediction_id, exc
            )
            raise RepositoryError(
                "Database connection error while fetching prediction"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error(
                "SQLAlchemyError finding prediction by id=%s: %s", prediction_id, exc
            )
            raise RepositoryError("Database error while fetching prediction") from exc

    def find_by_patient(self, patient_id: int) -> list[PredictionResult]:
        """Return all prediction results for a given patient, newest first.

        Args:
            patient_id: The FK referencing the patient.

        Returns:
            A (possibly empty) list of :class:`PredictionResult` instances.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return (
                db.session.query(PredictionResult)
                .filter(PredictionResult.patient_id == patient_id)
                .order_by(PredictionResult.created_at.desc())
                .all()
            )
        except sqlalchemy.exc.OperationalError as exc:
            logger.error(
                "OperationalError fetching predictions for patient_id=%s: %s",
                patient_id,
                exc,
            )
            raise RepositoryError(
                "Database connection error while fetching predictions"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error(
                "SQLAlchemyError fetching predictions for patient_id=%s: %s",
                patient_id,
                exc,
            )
            raise RepositoryError("Database error while fetching predictions") from exc

    def get_stats(self) -> dict:
        """Return aggregate prediction statistics.

        Returns a dict with the following keys:

        - ``total_predictions`` (int): total number of stored predictions.
        - ``positive_count`` (int): predictions labelled "Liver Disease Detected".
        - ``negative_count`` (int): predictions labelled "No Liver Disease Detected".
        - ``by_algorithm`` (dict[str, int]): mapping of algorithm name to count.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            total = db.session.query(PredictionResult).count()

            positive = (
                db.session.query(PredictionResult)
                .filter(PredictionResult.label == self.POSITIVE_LABEL)
                .count()
            )

            negative = (
                db.session.query(PredictionResult)
                .filter(PredictionResult.label == self.NEGATIVE_LABEL)
                .count()
            )

            # Group by algorithm using ORM — no raw string interpolation
            algorithm_rows = (
                db.session.query(
                    PredictionResult.algorithm,
                    db.func.count(PredictionResult.id).label("cnt"),
                )
                .group_by(PredictionResult.algorithm)
                .all()
            )
            by_algorithm = {row.algorithm: row.cnt for row in algorithm_rows}

            return {
                "total_predictions": total,
                "positive_count": positive,
                "negative_count": negative,
                "by_algorithm": by_algorithm,
            }
        except sqlalchemy.exc.OperationalError as exc:
            logger.error("OperationalError fetching prediction stats: %s", exc)
            raise RepositoryError(
                "Database connection error while fetching prediction stats"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error("SQLAlchemyError fetching prediction stats: %s", exc)
            raise RepositoryError("Database error while fetching prediction stats") from exc


# ---------------------------------------------------------------------------
# UserRepository
# ---------------------------------------------------------------------------


class UserRepository:
    """Persistence operations for :class:`~app.models.user.User` accounts.

    Implements Requirement 9.3.
    """

    def find_by_id(self, user_id: int) -> Optional[User]:
        """Return the user with the given primary key, or ``None`` if not found.

        Used by Flask-Login's ``user_loader`` callback to reload the user
        from the session on each request.

        Args:
            user_id: The integer primary key of the user account.

        Returns:
            A :class:`User` instance, or ``None``.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return db.session.get(User, user_id)
        except sqlalchemy.exc.OperationalError as exc:
            logger.error(
                "OperationalError finding user by id=%s: %s", user_id, exc
            )
            raise RepositoryError(
                "Database connection error while fetching user"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error(
                "SQLAlchemyError finding user by id=%s: %s", user_id, exc
            )
            raise RepositoryError("Database error while fetching user") from exc

    def find_by_username(self, username: str) -> Optional[User]:
        """Return the user with the given username, or ``None`` if not found.

        Args:
            username: The unique username string.

        Returns:
            A :class:`User` instance, or ``None``.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return (
                db.session.query(User)
                .filter(User.username == username)
                .first()
            )
        except sqlalchemy.exc.OperationalError as exc:
            logger.error(
                "OperationalError finding user by username=%r: %s", username, exc
            )
            raise RepositoryError(
                "Database connection error while fetching user"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error(
                "SQLAlchemyError finding user by username=%r: %s", username, exc
            )
            raise RepositoryError("Database error while fetching user") from exc

    def increment_failed_logins(self, user_id: int) -> None:
        """Atomically increment the failed-login counter for a user.

        Args:
            user_id: The primary key of the user account.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            (
                db.session.query(User)
                .filter(User.id == user_id)
                .update(
                    {User.failed_logins: User.failed_logins + 1},
                    synchronize_session="fetch",
                )
            )
            db.session.commit()
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error(
                "OperationalError incrementing failed_logins for user_id=%s: %s",
                user_id,
                exc,
            )
            raise RepositoryError(
                "Database connection error while updating failed logins"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error(
                "SQLAlchemyError incrementing failed_logins for user_id=%s: %s",
                user_id,
                exc,
            )
            raise RepositoryError("Database error while updating failed logins") from exc

    def lock_account(self, user_id: int) -> None:
        """Set the account status to 'locked' for the given user.

        Args:
            user_id: The primary key of the user account.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            (
                db.session.query(User)
                .filter(User.id == user_id)
                .update({"status": "locked"}, synchronize_session="fetch")
            )
            db.session.commit()
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error(
                "OperationalError locking account for user_id=%s: %s", user_id, exc
            )
            raise RepositoryError(
                "Database connection error while locking account"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error(
                "SQLAlchemyError locking account for user_id=%s: %s", user_id, exc
            )
            raise RepositoryError("Database error while locking account") from exc

    def unlock_account(self, user_id: int) -> None:
        """Set the account status to 'active' and reset failed_logins to 0.

        Args:
            user_id: The primary key of the user account.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            (
                db.session.query(User)
                .filter(User.id == user_id)
                .update(
                    {"status": "active", "failed_logins": 0},
                    synchronize_session="fetch",
                )
            )
            db.session.commit()
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error(
                "OperationalError unlocking account for user_id=%s: %s", user_id, exc
            )
            raise RepositoryError(
                "Database connection error while unlocking account"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error(
                "SQLAlchemyError unlocking account for user_id=%s: %s", user_id, exc
            )
            raise RepositoryError("Database error while unlocking account") from exc

    def get_all(self) -> list[User]:
        """Return all user accounts ordered by username.

        Returns:
            A (possibly empty) list of :class:`User` instances.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return (
                db.session.query(User)
                .order_by(User.username)
                .all()
            )
        except sqlalchemy.exc.OperationalError as exc:
            logger.error("OperationalError fetching all users: %s", exc)
            raise RepositoryError(
                "Database connection error while fetching users"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error("SQLAlchemyError fetching all users: %s", exc)
            raise RepositoryError("Database error while fetching users") from exc


# ---------------------------------------------------------------------------
# ReportRepository
# ---------------------------------------------------------------------------


class ReportRepository:
    """Persistence operations for :class:`~app.models.report.Report` records.

    Implements Requirement 9.4.
    """

    def save(self, report: Report) -> Report:
        """Persist a report record and return it.

        Args:
            report: An unsaved :class:`Report` ORM instance (UUID4 PK must be
                set by the caller before calling this method).

        Returns:
            The same instance after commit.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            db.session.add(report)
            db.session.commit()
            return report
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error("OperationalError saving report: %s", exc)
            raise RepositoryError(
                "Database connection error while saving report"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error("SQLAlchemyError saving report: %s", exc)
            raise RepositoryError("Database error while saving report") from exc

    def find_by_id(self, report_id: str) -> Optional[Report]:
        """Return the report with the given UUID4 primary key, or ``None``.

        Args:
            report_id: The UUID4 string primary key.

        Returns:
            A :class:`Report` instance, or ``None`` if not found.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return db.session.get(Report, report_id)
        except sqlalchemy.exc.OperationalError as exc:
            logger.error(
                "OperationalError finding report by id=%r: %s", report_id, exc
            )
            raise RepositoryError(
                "Database connection error while fetching report"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error(
                "SQLAlchemyError finding report by id=%r: %s", report_id, exc
            )
            raise RepositoryError("Database error while fetching report") from exc

    def find_by_prediction(self, prediction_id: int) -> Optional[Report]:
        """Return the report associated with a prediction result, or ``None``.

        Args:
            prediction_id: The FK referencing the prediction result.

        Returns:
            A :class:`Report` instance, or ``None`` if no report exists yet.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return (
                db.session.query(Report)
                .filter(Report.prediction_id == prediction_id)
                .first()
            )
        except sqlalchemy.exc.OperationalError as exc:
            logger.error(
                "OperationalError finding report for prediction_id=%s: %s",
                prediction_id,
                exc,
            )
            raise RepositoryError(
                "Database connection error while fetching report"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error(
                "SQLAlchemyError finding report for prediction_id=%s: %s",
                prediction_id,
                exc,
            )
            raise RepositoryError("Database error while fetching report") from exc


# ---------------------------------------------------------------------------
# ModelLogRepository
# ---------------------------------------------------------------------------


class ModelLogRepository:
    """Persistence operations for :class:`~app.models.model_log.ModelLog` records.

    Implements Requirement 9.5.
    """

    def save(self, log: ModelLog) -> ModelLog:
        """Persist a model training log and return it with its generated PK.

        Args:
            log: An unsaved :class:`ModelLog` ORM instance.

        Returns:
            The same instance after commit.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            db.session.add(log)
            db.session.commit()
            return log
        except sqlalchemy.exc.OperationalError as exc:
            db.session.rollback()
            logger.error("OperationalError saving model log: %s", exc)
            raise RepositoryError(
                "Database connection error while saving model log"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            db.session.rollback()
            logger.error("SQLAlchemyError saving model log: %s", exc)
            raise RepositoryError("Database error while saving model log") from exc

    def get_latest_deployed(self) -> Optional[ModelLog]:
        """Return the most recently trained deployed model log, or ``None``.

        Queries for all logs where ``deployed=True`` and returns the one with
        the most recent ``trained_at`` timestamp.

        Returns:
            A :class:`ModelLog` instance, or ``None`` if no deployed model exists.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return (
                db.session.query(ModelLog)
                .filter(ModelLog.deployed.is_(True))
                .order_by(ModelLog.trained_at.desc())
                .first()
            )
        except sqlalchemy.exc.OperationalError as exc:
            logger.error("OperationalError fetching latest deployed model: %s", exc)
            raise RepositoryError(
                "Database connection error while fetching deployed model"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error("SQLAlchemyError fetching latest deployed model: %s", exc)
            raise RepositoryError(
                "Database error while fetching deployed model"
            ) from exc

    def get_all_versions(self) -> list[ModelLog]:
        """Return all model training logs ordered by ``trained_at`` descending.

        Returns:
            A (possibly empty) list of :class:`ModelLog` instances, newest first.

        Raises:
            RepositoryError: If the database operation fails.
        """
        try:
            return (
                db.session.query(ModelLog)
                .order_by(ModelLog.trained_at.desc())
                .all()
            )
        except sqlalchemy.exc.OperationalError as exc:
            logger.error("OperationalError fetching all model versions: %s", exc)
            raise RepositoryError(
                "Database connection error while fetching model versions"
            ) from exc
        except sqlalchemy.exc.SQLAlchemyError as exc:
            logger.error("SQLAlchemyError fetching all model versions: %s", exc)
            raise RepositoryError("Database error while fetching model versions") from exc
