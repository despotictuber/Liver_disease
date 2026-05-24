"""Reports blueprint — PDF report download.

Implements Requirements: 6.2, 6.3, 6.4, 6.5
"""

from __future__ import annotations

import logging
import uuid

from flask import Response, flash, redirect, render_template, url_for
from flask_login import login_required

from app.blueprints.reports import reports_bp
from app.models.report import Report
from app.services.repositories import (
    PatientRepository,
    PredictionRepository,
    ReportRepository,
    RepositoryError,
)
from app.services.report_generator import ReportGenerator

logger = logging.getLogger(__name__)


@reports_bp.route("/<report_id>/download")
@login_required
def download(report_id: str):
    """Download a PDF report for a prediction result (GET /reports/<report_id>/download).

    This route handles two cases:
    1. If report_id is a UUID string, look up an existing Report record
    2. If report_id is numeric (prediction ID), generate a new report on-the-fly

    Steps:
    - Try to find an existing Report by UUID
    - If not found, try to parse as int and find a prediction
    - Generate PDF bytes via ReportGenerator
    - Return as a Flask Response with PDF content-type and attachment disposition
    - On error: log with reference code, flash user-facing message, redirect

    Implements Requirements: 6.2, 6.3, 6.4, 6.5
    """
    report_repo = ReportRepository()
    prediction_repo = PredictionRepository()
    patient_repo = PatientRepository()

    # Step 1: Try to find an existing Report by UUID
    try:
        report = report_repo.find_by_id(report_id)
    except RepositoryError as exc:
        logger.error("Database error looking up report_id=%r: %s", report_id, exc)
        return render_template("errors/503.html"), 503

    prediction = None
    patient = None

    if report is not None:
        # Existing report found — look up the associated prediction and patient
        try:
            prediction = prediction_repo.find_by_id(report.prediction_id)
            if prediction is None:
                logger.error(
                    "Report %r references non-existent prediction_id=%s",
                    report_id,
                    report.prediction_id,
                )
                return render_template("errors/404.html"), 404

            patient = patient_repo.find_by_id(prediction.patient_id)
            if patient is None:
                logger.error(
                    "Prediction %s references non-existent patient_id=%s",
                    prediction.id,
                    prediction.patient_id,
                )
                return render_template("errors/404.html"), 404
        except RepositoryError as exc:
            logger.error(
                "Database error fetching prediction/patient for report_id=%r: %s",
                report_id,
                exc,
            )
            return render_template("errors/503.html"), 503

    else:
        # Step 2: No existing report — try to parse report_id as a prediction ID
        try:
            prediction_id = int(report_id)
        except ValueError:
            # Not a valid UUID and not a valid integer — 404
            logger.warning("Invalid report_id format: %r", report_id)
            return render_template("errors/404.html"), 404

        # Look up the prediction
        try:
            prediction = prediction_repo.find_by_id(prediction_id)
            if prediction is None:
                logger.warning("Prediction not found for prediction_id=%s", prediction_id)
                return render_template("errors/404.html"), 404

            patient = patient_repo.find_by_id(prediction.patient_id)
            if patient is None:
                logger.error(
                    "Prediction %s references non-existent patient_id=%s",
                    prediction.id,
                    prediction.patient_id,
                )
                return render_template("errors/404.html"), 404
        except RepositoryError as exc:
            logger.error(
                "Database error fetching prediction/patient for prediction_id=%s: %s",
                prediction_id,
                exc,
            )
            return render_template("errors/503.html"), 503

        # Generate a new report record
        generator = ReportGenerator()
        new_report_id = generator.get_unique_report_id()

        report = Report(
            id=new_report_id,
            prediction_id=prediction.id,
            file_path=None,  # In-memory, not stored on disk
        )

        try:
            report = report_repo.save(report)
        except RepositoryError as exc:
            logger.error(
                "Database error saving new report for prediction_id=%s: %s",
                prediction.id,
                exc,
            )
            return render_template("errors/503.html"), 503

    # Step 3: Generate the PDF bytes
    try:
        generator = ReportGenerator()
        pdf_bytes = generator.generate(patient, prediction)
    except Exception as exc:
        # Report generation failed — log with reference code and display user-facing error
        reference_code = str(uuid.uuid4())[:8].upper()
        logger.error(
            "Report generation failed [ref=%s] for report_id=%r: %s",
            reference_code,
            report_id,
            exc,
            exc_info=True,
        )

        # Flash user-facing error message (Requirement 6.5)
        flash(
            f"Report generation failed. Please try again later. Reference code: {reference_code}",
            "danger",
        )

        # Redirect to the prediction results page if we have a prediction ID
        if prediction:
            return redirect(url_for("prediction.results", prediction_id=prediction.id))
        else:
            # Fallback: render error page
            return render_template(
                "reports/error.html",
                reference_code=reference_code,
            ), 500

    # Step 4: Return the PDF as a Flask Response (Requirement 6.2)
    filename = f"liver_disease_report_{report.id}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename={filename}",
        },
    )
