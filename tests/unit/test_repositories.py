"""Unit tests for the repository layer (app/services/repositories.py).

Tests use an in-memory SQLite database via Flask's test application context
so that no external MySQL instance is required.

Covers:
- PatientRepository.save / find_by_id
- PredictionRepository.save / find_by_patient / get_stats
- UserRepository.find_by_username / increment_failed_logins / lock_account
- ReportRepository.save / find_by_id / find_by_prediction
- ModelLogRepository.save / get_latest_deployed / get_all_versions
- RepositoryError is raised on SQLAlchemy failures
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
import sqlalchemy.exc

from app import create_app
from app.extensions import db as _db
from app.models.model_log import ModelLog
from app.models.patient import Patient
from app.models.prediction_result import PredictionResult
from app.models.report import Report
from app.models.user import User
from app.services.repositories import (
    ModelLogRepository,
    PatientRepository,
    PredictionRepository,
    RepositoryError,
    ReportRepository,
    UserRepository,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app():
    """Create a Flask app configured for testing with an in-memory SQLite DB."""
    test_app = create_app("testing")
    with test_app.app_context():
        _db.create_all()
        yield test_app
        _db.drop_all()


@pytest.fixture(autouse=True)
def clean_db(app):
    """Roll back any changes after each test to keep tests isolated."""
    with app.app_context():
        yield
        _db.session.rollback()
        # Truncate all tables between tests
        for table in reversed(_db.metadata.sorted_tables):
            _db.session.execute(table.delete())
        _db.session.commit()


@pytest.fixture()
def sample_user(app):
    """Insert and return a minimal User record."""
    with app.app_context():
        user = User(
            username="testuser",
            password="hashed_pw",
            role="user",
            status="active",
            failed_logins=0,
        )
        _db.session.add(user)
        _db.session.commit()
        # Re-query to get a fresh instance bound to the current session
        return _db.session.get(User, user.id)


@pytest.fixture()
def sample_patient(app, sample_user):
    """Insert and return a minimal Patient record."""
    with app.app_context():
        patient = Patient(
            age=45,
            gender="Male",
            total_bilirubin=1.2,
            direct_bilirubin=0.4,
            alkaline_phosphotase=200,
            alamine_aminotransferase=35,
            aspartate_aminotransferase=40,
            total_proteins=7.0,
            albumin=3.5,
            albumin_globulin_ratio=1.2,
            created_by=sample_user.id,
        )
        _db.session.add(patient)
        _db.session.commit()
        return _db.session.get(Patient, patient.id)


@pytest.fixture()
def sample_prediction(app, sample_patient):
    """Insert and return a minimal PredictionResult record."""
    with app.app_context():
        result = PredictionResult(
            patient_id=sample_patient.id,
            algorithm="random_forest",
            label="Liver Disease Detected",
            probability=0.82,
        )
        _db.session.add(result)
        _db.session.commit()
        return _db.session.get(PredictionResult, result.id)


# ---------------------------------------------------------------------------
# PatientRepository
# ---------------------------------------------------------------------------


class TestPatientRepository:
    def test_save_returns_patient_with_id(self, app, sample_user):
        with app.app_context():
            repo = PatientRepository()
            patient = Patient(
                age=30,
                gender="Female",
                total_bilirubin=0.9,
                direct_bilirubin=0.3,
                alkaline_phosphotase=150,
                alamine_aminotransferase=20,
                aspartate_aminotransferase=25,
                total_proteins=6.5,
                albumin=3.8,
                albumin_globulin_ratio=1.4,
                created_by=sample_user.id,
            )
            saved = repo.save(patient)
            assert saved.id is not None

    def test_find_by_id_returns_patient(self, app, sample_patient):
        with app.app_context():
            repo = PatientRepository()
            found = repo.find_by_id(sample_patient.id)
            assert found is not None
            assert found.id == sample_patient.id
            assert found.age == sample_patient.age

    def test_find_by_id_returns_none_for_missing(self, app):
        with app.app_context():
            repo = PatientRepository()
            assert repo.find_by_id(99999) is None

    def test_save_raises_repository_error_on_operational_error(self, app, sample_user):
        with app.app_context():
            repo = PatientRepository()
            patient = Patient(
                age=30,
                gender="Female",
                total_bilirubin=0.9,
                direct_bilirubin=0.3,
                alkaline_phosphotase=150,
                alamine_aminotransferase=20,
                aspartate_aminotransferase=25,
                total_proteins=6.5,
                albumin=3.8,
                albumin_globulin_ratio=1.4,
                created_by=sample_user.id,
            )
            with patch.object(
                _db.session,
                "commit",
                side_effect=sqlalchemy.exc.OperationalError("", {}, None),
            ):
                with pytest.raises(RepositoryError):
                    repo.save(patient)

    def test_find_by_id_raises_repository_error_on_sqlalchemy_error(self, app):
        with app.app_context():
            repo = PatientRepository()
            with patch.object(
                _db.session,
                "get",
                side_effect=sqlalchemy.exc.SQLAlchemyError("db error"),
            ):
                with pytest.raises(RepositoryError):
                    repo.find_by_id(1)


# ---------------------------------------------------------------------------
# PredictionRepository
# ---------------------------------------------------------------------------


class TestPredictionRepository:
    def test_save_returns_prediction_with_id(self, app, sample_patient):
        with app.app_context():
            repo = PredictionRepository()
            result = PredictionResult(
                patient_id=sample_patient.id,
                algorithm="svm",
                label="No Liver Disease Detected",
                probability=0.15,
            )
            saved = repo.save(result)
            assert saved.id is not None

    def test_find_by_patient_returns_results(self, app, sample_patient, sample_prediction):
        with app.app_context():
            repo = PredictionRepository()
            results = repo.find_by_patient(sample_patient.id)
            assert len(results) >= 1
            assert all(r.patient_id == sample_patient.id for r in results)

    def test_find_by_patient_returns_empty_for_unknown(self, app):
        with app.app_context():
            repo = PredictionRepository()
            assert repo.find_by_patient(99999) == []

    def test_get_stats_counts_correctly(self, app, sample_patient):
        with app.app_context():
            # Insert known predictions
            pos = PredictionResult(
                patient_id=sample_patient.id,
                algorithm="random_forest",
                label="Liver Disease Detected",
                probability=0.9,
            )
            neg = PredictionResult(
                patient_id=sample_patient.id,
                algorithm="logistic_regression",
                label="No Liver Disease Detected",
                probability=0.1,
            )
            _db.session.add_all([pos, neg])
            _db.session.commit()

            repo = PredictionRepository()
            stats = repo.get_stats()

            assert stats["total_predictions"] == 2
            assert stats["positive_count"] == 1
            assert stats["negative_count"] == 1
            assert stats["by_algorithm"]["random_forest"] == 1
            assert stats["by_algorithm"]["logistic_regression"] == 1

    def test_get_stats_empty_db(self, app):
        with app.app_context():
            repo = PredictionRepository()
            stats = repo.get_stats()
            assert stats["total_predictions"] == 0
            assert stats["positive_count"] == 0
            assert stats["negative_count"] == 0
            assert stats["by_algorithm"] == {}

    def test_get_stats_by_algorithm_aggregates(self, app, sample_patient):
        with app.app_context():
            for _ in range(3):
                _db.session.add(
                    PredictionResult(
                        patient_id=sample_patient.id,
                        algorithm="decision_tree",
                        label="Liver Disease Detected",
                        probability=0.7,
                    )
                )
            _db.session.commit()

            repo = PredictionRepository()
            stats = repo.get_stats()
            assert stats["by_algorithm"]["decision_tree"] == 3


# ---------------------------------------------------------------------------
# UserRepository
# ---------------------------------------------------------------------------


class TestUserRepository:
    def test_find_by_username_returns_user(self, app, sample_user):
        with app.app_context():
            repo = UserRepository()
            found = repo.find_by_username(sample_user.username)
            assert found is not None
            assert found.username == sample_user.username

    def test_find_by_username_returns_none_for_missing(self, app):
        with app.app_context():
            repo = UserRepository()
            assert repo.find_by_username("nonexistent_user") is None

    def test_increment_failed_logins(self, app, sample_user):
        with app.app_context():
            repo = UserRepository()
            initial = sample_user.failed_logins
            repo.increment_failed_logins(sample_user.id)
            updated = _db.session.get(User, sample_user.id)
            assert updated.failed_logins == initial + 1

    def test_increment_failed_logins_twice(self, app, sample_user):
        with app.app_context():
            repo = UserRepository()
            repo.increment_failed_logins(sample_user.id)
            repo.increment_failed_logins(sample_user.id)
            updated = _db.session.get(User, sample_user.id)
            assert updated.failed_logins == sample_user.failed_logins + 2

    def test_lock_account_sets_status_locked(self, app, sample_user):
        with app.app_context():
            repo = UserRepository()
            repo.lock_account(sample_user.id)
            updated = _db.session.get(User, sample_user.id)
            assert updated.status == "locked"

    def test_find_by_username_raises_on_operational_error(self, app):
        with app.app_context():
            repo = UserRepository()
            with patch(
                "app.services.repositories.db.session.query",
                side_effect=sqlalchemy.exc.OperationalError("", {}, None),
            ):
                with pytest.raises(RepositoryError):
                    repo.find_by_username("anyone")


# ---------------------------------------------------------------------------
# ReportRepository
# ---------------------------------------------------------------------------


class TestReportRepository:
    def test_save_and_find_by_id(self, app, sample_prediction):
        with app.app_context():
            repo = ReportRepository()
            report_id = str(uuid.uuid4())
            report = Report(
                id=report_id,
                prediction_id=sample_prediction.id,
                file_path="/reports/test.pdf",
            )
            saved = repo.save(report)
            assert saved.id == report_id

            found = repo.find_by_id(report_id)
            assert found is not None
            assert found.id == report_id

    def test_find_by_id_returns_none_for_missing(self, app):
        with app.app_context():
            repo = ReportRepository()
            assert repo.find_by_id(str(uuid.uuid4())) is None

    def test_find_by_prediction(self, app, sample_prediction):
        with app.app_context():
            repo = ReportRepository()
            report_id = str(uuid.uuid4())
            report = Report(
                id=report_id,
                prediction_id=sample_prediction.id,
            )
            _db.session.add(report)
            _db.session.commit()

            found = repo.find_by_prediction(sample_prediction.id)
            assert found is not None
            assert found.prediction_id == sample_prediction.id

    def test_find_by_prediction_returns_none_when_no_report(self, app):
        with app.app_context():
            repo = ReportRepository()
            assert repo.find_by_prediction(99999) is None

    def test_save_raises_repository_error_on_sqlalchemy_error(self, app, sample_prediction):
        with app.app_context():
            repo = ReportRepository()
            report = Report(
                id=str(uuid.uuid4()),
                prediction_id=sample_prediction.id,
            )
            with patch.object(
                _db.session,
                "commit",
                side_effect=sqlalchemy.exc.SQLAlchemyError("db error"),
            ):
                with pytest.raises(RepositoryError):
                    repo.save(report)


# ---------------------------------------------------------------------------
# ModelLogRepository
# ---------------------------------------------------------------------------


class TestModelLogRepository:
    def _make_log(self, algorithm: str, deployed: bool, trained_at: datetime) -> ModelLog:
        return ModelLog(
            algorithm=algorithm,
            accuracy=0.89,
            precision_score=0.88,
            recall=0.87,
            f1_score=0.875,
            tp=50,
            tn=40,
            fp=5,
            fn=5,
            feature_set='["age", "albumin"]',
            trained_at=trained_at,
            deployed=deployed,
        )

    def test_save_returns_log_with_id(self, app):
        with app.app_context():
            repo = ModelLogRepository()
            log = self._make_log("random_forest", False, datetime.utcnow())
            saved = repo.save(log)
            assert saved.id is not None

    def test_get_latest_deployed_returns_most_recent(self, app):
        with app.app_context():
            now = datetime.utcnow()
            older = self._make_log("random_forest", True, now - timedelta(days=2))
            newer = self._make_log("random_forest", True, now - timedelta(days=1))
            _db.session.add_all([older, newer])
            _db.session.commit()

            repo = ModelLogRepository()
            latest = repo.get_latest_deployed()
            assert latest is not None
            assert latest.id == newer.id

    def test_get_latest_deployed_returns_none_when_none_deployed(self, app):
        with app.app_context():
            log = self._make_log("svm", False, datetime.utcnow())
            _db.session.add(log)
            _db.session.commit()

            repo = ModelLogRepository()
            assert repo.get_latest_deployed() is None

    def test_get_all_versions_ordered_newest_first(self, app):
        with app.app_context():
            now = datetime.utcnow()
            logs = [
                self._make_log("random_forest", False, now - timedelta(days=3)),
                self._make_log("decision_tree", False, now - timedelta(days=1)),
                self._make_log("svm", True, now - timedelta(days=2)),
            ]
            _db.session.add_all(logs)
            _db.session.commit()

            repo = ModelLogRepository()
            versions = repo.get_all_versions()
            assert len(versions) == 3
            # Verify descending order
            for i in range(len(versions) - 1):
                assert versions[i].trained_at >= versions[i + 1].trained_at

    def test_get_all_versions_empty(self, app):
        with app.app_context():
            repo = ModelLogRepository()
            assert repo.get_all_versions() == []

    def test_save_raises_repository_error_on_operational_error(self, app):
        with app.app_context():
            repo = ModelLogRepository()
            log = self._make_log("logistic_regression", False, datetime.utcnow())
            with patch.object(
                _db.session,
                "commit",
                side_effect=sqlalchemy.exc.OperationalError("", {}, None),
            ):
                with pytest.raises(RepositoryError):
                    repo.save(log)
