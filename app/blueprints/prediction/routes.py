"""Prediction blueprint — patient form, prediction processing, and results.

Implements Requirements: 1.1, 1.2, 1.3, 1.4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 8.2
"""

from __future__ import annotations

import logging

from flask import abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from app.blueprints.prediction import prediction_bp
from app.models.patient import Patient
from app.models.prediction_result import PredictionResult as PredictionResultORM
from app.services.input_validator import InputValidator
from app.services.repositories import (
    PatientRepository,
    PredictionRepository,
    RepositoryError,
)

logger = logging.getLogger(__name__)


@prediction_bp.route("", methods=["GET"])
@login_required
def predict_form():
    """Render the patient data entry form (GET /predict).

    Implements Requirement 1.1: provide a web form accepting all ten patient
    attributes.
    """
    return render_template("prediction/form.html", errors={}, form_data={})


@prediction_bp.route("", methods=["POST"])
@login_required
def predict():
    """Process a prediction request (POST /predict).

    Steps:
    1. Validate form data via InputValidator.
    2. On failure: re-render form with field-level errors, preserving valid values.
    3. On success: save patient, run prediction, save result, redirect to results.

    Implements Requirements: 1.2, 1.3, 1.4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6
    """
    form_data = request.form.to_dict()

    # Step 1: Validate all fields (Requirement 1.2)
    validator = InputValidator()
    validation = validator.validate(form_data)

    if not validation.ok:
        # Step 2: Re-render form with field-level errors, preserving valid values
        # (Requirement 1.3)
        logger.info(
            "Prediction form validation failed for user=%s: %s",
            current_user.id,
            validation.errors,
        )
        return (
            render_template(
                "prediction/form.html",
                errors=validation.errors,
                form_data=form_data,
            ),
            400,
        )

    # Step 3a: Build Patient ORM instance from validated form data
    # (Requirement 1.4 — persist patient before invoking PredictionEngine)
    try:
        patient = Patient(
            age=int(form_data["age"]),
            gender=form_data["gender"],
            total_bilirubin=float(form_data["total_bilirubin"]),
            direct_bilirubin=float(form_data["direct_bilirubin"]),
            alkaline_phosphotase=int(float(form_data["alkaline_phosphotase"])),
            alamine_aminotransferase=int(float(form_data["alamine_aminotransferase"])),
            aspartate_aminotransferase=int(float(form_data["aspartate_aminotransferase"])),
            total_proteins=float(form_data["total_proteins"]),
            albumin=float(form_data["albumin"]),
            albumin_globulin_ratio=float(form_data["albumin_globulin_ratio"]),
            created_by=current_user.id,
        )
    except (ValueError, KeyError) as exc:
        logger.error("Error building Patient from form data: %s", exc)
        flash("An error occurred processing the form data. Please try again.", "danger")
        return render_template("prediction/form.html", errors={}, form_data=form_data), 400

    # Step 3b: Persist patient record (Requirement 1.4)
    try:
        patient_repo = PatientRepository()
        patient = patient_repo.save(patient)
    except RepositoryError as exc:
        logger.error("Failed to save patient record: %s", exc)
        flash("A database error occurred. Please try again.", "danger")
        return render_template("prediction/form.html", errors={}, form_data=form_data), 503

    # Step 3c: Run prediction (Requirements 4.1–4.6)
    algorithm = form_data.get("algorithm", "random_forest")
    if algorithm not in ["random_forest", "logistic_regression", "decision_tree", "svm"]:
        algorithm = "random_forest"

    patient_data_dict = {
        "age": patient.age,
        "gender": patient.gender,
        "total_bilirubin": patient.total_bilirubin,
        "direct_bilirubin": patient.direct_bilirubin,
        "alkaline_phosphotase": patient.alkaline_phosphotase,
        "alamine_aminotransferase": patient.alamine_aminotransferase,
        "aspartate_aminotransferase": patient.aspartate_aminotransferase,
        "total_proteins": patient.total_proteins,
        "albumin": patient.albumin,
        "albumin_globulin_ratio": patient.albumin_globulin_ratio,
    }

    try:
        from app.services.prediction_engine import PredictionEngine

        engine = PredictionEngine()
        prediction_result = engine.predict(patient_data_dict, algorithm)
    except RuntimeError as exc:
        # Model artifacts missing or unloadable (Requirement 10.4)
        logger.critical("PredictionEngine failed to load artifacts: %s", exc)
        flash(
            "The prediction model is not available. Please contact the administrator.",
            "danger",
        )
        return redirect(url_for("prediction.predict_form"))
    except ValueError as exc:
        logger.error("Invalid algorithm requested: %s", exc)
        flash("Invalid algorithm selected. Please try again.", "danger")
        return redirect(url_for("prediction.predict_form"))
    except Exception as exc:
        logger.error("Unexpected error during prediction: %s", exc, exc_info=True)
        flash("An unexpected error occurred during prediction. Please try again.", "danger")
        return redirect(url_for("prediction.predict_form"))

    # Step 3d: Map PredictionResult dataclass → ORM model and persist
    # (Requirement 4.5)
    orm_result = PredictionResultORM(
        patient_id=patient.id,
        algorithm=prediction_result.algorithm,
        label=prediction_result.label,
        probability=prediction_result.probability,
    )

    try:
        prediction_repo = PredictionRepository()
        orm_result = prediction_repo.save(orm_result)
    except RepositoryError as exc:
        logger.error("Failed to save prediction result: %s", exc)
        flash("A database error occurred saving the prediction. Please try again.", "danger")
        return redirect(url_for("prediction.predict_form"))

    # Log the prediction request (Requirement 10.5)
    logger.info(
        "Prediction completed: user=%s patient_id=%s algorithm=%s label=%r probability=%.4f",
        current_user.id,
        patient.id,
        prediction_result.algorithm,
        prediction_result.label,
        prediction_result.probability,
    )

    # Step 3e: Redirect to results page (Requirement 8.2)
    return redirect(url_for("prediction.results", prediction_id=orm_result.id))


@prediction_bp.route("/results/<int:prediction_id>")
@login_required
def results(prediction_id: int):
    """Render the prediction results page (GET /predict/results/<prediction_id>).

    Displays the prediction label, probability score, algorithm used, and
    patient information. Offers a link to download the PDF report.

    Implements Requirement 8.2.
    """
    from app.extensions import db

    # Look up the prediction result
    orm_result = db.session.get(PredictionResultORM, prediction_id)
    if orm_result is None:
        abort(404)

    # Look up the associated patient
    patient_repo = PatientRepository()
    try:
        patient = patient_repo.find_by_id(orm_result.patient_id)
    except RepositoryError as exc:
        logger.error("Failed to fetch patient for prediction_id=%s: %s", prediction_id, exc)
        abort(503)

    if patient is None:
        abort(404)

    # Look up any existing report for this prediction
    from app.services.repositories import ReportRepository

    report_repo = ReportRepository()
    try:
        report = report_repo.find_by_prediction(prediction_id)
    except RepositoryError:
        report = None

    return render_template(
        "prediction/results.html",
        prediction=orm_result,
        patient=patient,
        report=report,
    )
