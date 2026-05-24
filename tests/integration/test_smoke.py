"""Smoke tests for the Liver Disease Prediction System.

Verifies the end-to-end request flow:
  1. App creation and blueprint registration
  2. Auth flow (login → dashboard → logout)
  3. Unauthenticated redirect to login
  4. Prediction form submission (PredictionEngine mocked)
  5. PDF report download (ReportGenerator mocked)

Requirements: 1.4, 4.5, 6.2
"""

from __future__ import annotations

import uuid
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from app.extensions import bcrypt
from app.extensions import db as _db
from app.models.patient import Patient
from app.models.prediction_result import PredictionResult as PredictionResultORM
from app.models.user import User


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


@pytest.fixture()
def client(app):
    """Return a Flask test client with a fresh session for each test."""
    return app.test_client()


@pytest.fixture(scope="module")
def test_user(app):
    """Create and persist a test user with a bcrypt-hashed password."""
    with app.app_context():
        hashed_pw = bcrypt.generate_password_hash("TestPass123!").decode("utf-8")
        user = User(
            username="smoketest_user",
            password=hashed_pw,
            role="user",
            status="active",
            failed_logins=0,
        )
        _db.session.add(user)
        _db.session.commit()
        # Return a plain dict so the fixture is usable outside the app context
        return {"id": user.id, "username": user.username, "password": "TestPass123!"}


@pytest.fixture(autouse=True)
def clean_db_between_tests(app):
    """Roll back any uncommitted changes and clear auth state after each test."""
    yield
    # Clear Flask-Login's cached user from the app context's g object.
    # In Flask 3.x, g is tied to the app context, so _login_user persists
    # across test client requests within the same module-scoped app context.
    # We must clear it in the OUTER app context (not a nested one).
    from flask import g as flask_g
    try:
        flask_g.pop("_login_user", None)
    except RuntimeError:
        pass  # No app context active — nothing to clear
    with app.app_context():
        _db.session.rollback()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _login(client, username: str, password: str):
    """POST to /auth/login and return the response."""
    return client.post(
        "/auth/login",
        data={"username": username, "password": password},
        follow_redirects=False,
    )


# ---------------------------------------------------------------------------
# 1. App creation test
# ---------------------------------------------------------------------------


class TestAppCreation:
    def test_create_app_testing_config(self, app):
        """create_app('testing') should succeed and have TESTING=True."""
        assert app is not None
        assert app.config["TESTING"] is True

    def test_all_five_blueprints_registered(self, app):
        """All five blueprints must be registered on the app."""
        blueprint_names = set(app.blueprints.keys())
        expected = {"auth", "prediction", "reports", "dashboard", "admin"}
        assert expected.issubset(blueprint_names), (
            f"Missing blueprints: {expected - blueprint_names}"
        )


# ---------------------------------------------------------------------------
# 2. Auth flow test
# ---------------------------------------------------------------------------


class TestAuthFlow:
    def test_login_with_valid_credentials_redirects_to_dashboard(
        self, client, test_user
    ):
        """POST /auth/login with valid credentials → 302 redirect."""
        resp = _login(client, test_user["username"], test_user["password"])
        assert resp.status_code == 302
        assert "/dashboard" in resp.headers["Location"]

    def test_dashboard_accessible_when_authenticated(self, client, test_user):
        """GET /dashboard while authenticated → 200."""
        with client.session_transaction() as sess:
            # Ensure we are logged in from the previous step; re-login to be safe
            pass

        # Log in first
        _login(client, test_user["username"], test_user["password"])

        resp = client.get("/dashboard", follow_redirects=False)
        assert resp.status_code == 200

    def test_logout_redirects_to_login(self, client, test_user):
        """GET /auth/logout → 302 redirect to login page."""
        # Ensure logged in
        _login(client, test_user["username"], test_user["password"])

        resp = client.get("/auth/logout", follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers["Location"]


# ---------------------------------------------------------------------------
# 3. Unauthenticated redirect test
# ---------------------------------------------------------------------------


class TestUnauthenticatedRedirect:
    def test_predict_without_login_redirects_to_login(self, client):
        """GET /predict without authentication → redirect to login."""
        # client fixture is function-scoped with no session — unauthenticated
        resp = client.get("/predict", follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers["Location"]

    def test_dashboard_without_login_redirects_to_login(self, client):
        """GET /dashboard without authentication → redirect to login."""
        resp = client.get("/dashboard", follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers["Location"]


# ---------------------------------------------------------------------------
# 4. Prediction form test (PredictionEngine mocked)
# ---------------------------------------------------------------------------

# Valid patient form data matching InputValidator ranges
VALID_PATIENT_FORM = {
    "age": "45",
    "gender": "Male",
    "total_bilirubin": "1.2",
    "direct_bilirubin": "0.4",
    "alkaline_phosphotase": "200",
    "alamine_aminotransferase": "35",
    "aspartate_aminotransferase": "40",
    "total_proteins": "7.0",
    "albumin": "3.5",
    "albumin_globulin_ratio": "1.2",
    "algorithm": "random_forest",
}


def _make_fake_prediction_result():
    """Return a fake PredictionResult dataclass instance."""
    from app.services.prediction_engine import PredictionResult as PredictionResultDC

    return PredictionResultDC(
        label="Liver Disease Detected",
        probability=0.82,
        algorithm="random_forest",
        timestamp=datetime.utcnow(),
    )


class TestPredictionFormFlow:
    def test_predict_form_accessible_when_authenticated(self, client, test_user):
        """GET /predict while authenticated → 200."""
        _login(client, test_user["username"], test_user["password"])
        resp = client.get("/predict")
        assert resp.status_code == 200

    def test_predict_post_with_mocked_engine_redirects_to_results(
        self, app, client, test_user
    ):
        """POST /predict with valid data and mocked engine → redirect to results."""
        _login(client, test_user["username"], test_user["password"])

        fake_result = _make_fake_prediction_result()

        with patch(
            "app.services.prediction_engine.PredictionEngine"
        ) as MockEngine:
            mock_instance = MagicMock()
            mock_instance.predict.return_value = fake_result
            MockEngine.return_value = mock_instance

            resp = client.post(
                "/predict",
                data=VALID_PATIENT_FORM,
                follow_redirects=False,
            )

        # Should redirect to results page
        assert resp.status_code == 302
        assert "/predict/results/" in resp.headers["Location"]

    def test_results_page_shows_prediction_label(self, app, client, test_user):
        """GET /predict/results/<id> → 200 with prediction label in response."""
        _login(client, test_user["username"], test_user["password"])

        fake_result = _make_fake_prediction_result()

        with patch(
            "app.services.prediction_engine.PredictionEngine"
        ) as MockEngine:
            mock_instance = MagicMock()
            mock_instance.predict.return_value = fake_result
            MockEngine.return_value = mock_instance

            # Submit the form to create a real DB record
            post_resp = client.post(
                "/predict",
                data=VALID_PATIENT_FORM,
                follow_redirects=False,
            )

        assert post_resp.status_code == 302
        results_url = post_resp.headers["Location"]

        # Follow the redirect to the results page
        results_resp = client.get(results_url, follow_redirects=False)
        assert results_resp.status_code == 200

        # The prediction label should appear in the rendered HTML
        body = results_resp.data.decode("utf-8")
        assert "Liver Disease Detected" in body


# ---------------------------------------------------------------------------
# 5. Report download test (ReportGenerator mocked)
# ---------------------------------------------------------------------------

FAKE_PDF_BYTES = b"%PDF-1.4 fake pdf content for smoke test"


class TestReportDownloadFlow:
    def _create_prediction_in_db(self, app, user_id: int) -> int:
        """Insert a patient + prediction into the DB and return the prediction ID."""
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
                created_by=user_id,
            )
            _db.session.add(patient)
            _db.session.flush()

            prediction = PredictionResultORM(
                patient_id=patient.id,
                algorithm="random_forest",
                label="Liver Disease Detected",
                probability=0.82,
            )
            _db.session.add(prediction)
            _db.session.commit()
            return prediction.id

    def test_report_download_returns_pdf_content_type(
        self, app, client, test_user
    ):
        """GET /reports/<prediction_id>/download → 200 with application/pdf."""
        _login(client, test_user["username"], test_user["password"])

        prediction_id = self._create_prediction_in_db(app, test_user["id"])

        with patch(
            "app.blueprints.reports.routes.ReportGenerator"
        ) as MockGenerator:
            mock_instance = MagicMock()
            mock_instance.generate.return_value = FAKE_PDF_BYTES
            mock_instance.get_unique_report_id.return_value = str(uuid.uuid4())
            MockGenerator.return_value = mock_instance

            resp = client.get(
                f"/reports/{prediction_id}/download",
                follow_redirects=False,
            )

        assert resp.status_code == 200
        assert resp.content_type == "application/pdf"
        assert resp.data == FAKE_PDF_BYTES

    def test_report_download_has_attachment_disposition(
        self, app, client, test_user
    ):
        """Report download response must include Content-Disposition: attachment."""
        _login(client, test_user["username"], test_user["password"])

        prediction_id = self._create_prediction_in_db(app, test_user["id"])

        with patch(
            "app.blueprints.reports.routes.ReportGenerator"
        ) as MockGenerator:
            mock_instance = MagicMock()
            mock_instance.generate.return_value = FAKE_PDF_BYTES
            mock_instance.get_unique_report_id.return_value = str(uuid.uuid4())
            MockGenerator.return_value = mock_instance

            resp = client.get(
                f"/reports/{prediction_id}/download",
                follow_redirects=False,
            )

        assert resp.status_code == 200
        content_disposition = resp.headers.get("Content-Disposition", "")
        assert "attachment" in content_disposition

    def test_report_download_without_login_redirects(self, app, client):
        """GET /reports/<id>/download without auth → redirect to login."""
        # client fixture is function-scoped and creates a fresh client with no session
        resp = client.get("/reports/999999/download", follow_redirects=False)
        assert resp.status_code == 302
        assert "/auth/login" in resp.headers["Location"]
