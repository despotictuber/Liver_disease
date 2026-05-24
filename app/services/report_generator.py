"""Report generator for the Liver Disease Prediction System.

Generates PDF reports in memory using ReportLab and returns raw bytes that
Flask can serve directly as a file download without writing to disk.

Implements Requirements: 6.1, 6.2, 6.4
"""

from __future__ import annotations

import uuid
import logging
from datetime import datetime
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Algorithm name mapping
# ---------------------------------------------------------------------------

_ALGORITHM_DISPLAY_NAMES: dict[str, str] = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "svm": "Support Vector Machine (SVM)",
}

# ---------------------------------------------------------------------------
# Medical parameter display labels (in report order)
# ---------------------------------------------------------------------------

_PARAMETER_LABELS: list[tuple[str, str]] = [
    ("total_bilirubin", "Total Bilirubin"),
    ("direct_bilirubin", "Direct Bilirubin"),
    ("alkaline_phosphotase", "Alkaline Phosphotase"),
    ("alamine_aminotransferase", "Alamine Aminotransferase"),
    ("aspartate_aminotransferase", "Aspartate Aminotransferase"),
    ("total_proteins", "Total Proteins"),
    ("albumin", "Albumin"),
    ("albumin_globulin_ratio", "Albumin-Globulin Ratio"),
]


def _get_attr(obj: Any, key: str) -> Any:
    """Retrieve a value from either an ORM model instance or a dict."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


class ReportGenerator:
    """Generates PDF prediction reports in memory using ReportLab.

    The :meth:`generate` method builds a complete PDF document in a
    ``BytesIO`` buffer and returns the raw bytes.  No files are written to
    disk.  The :meth:`get_unique_report_id` method returns a UUID4 string
    suitable for use as the report's primary key in the database.

    Implements Requirements 6.1, 6.2, 6.4.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_unique_report_id(self) -> str:
        """Return a UUID4 string to be used as the report identifier.

        Returns:
            A freshly generated UUID4 string, e.g.
            ``"3fa85f64-5717-4562-b3fc-2c963f66afa6"``.
        """
        return str(uuid.uuid4())

    def generate(self, patient: Any, result: Any) -> bytes:
        """Build a PDF report and return the raw bytes.

        The report contains the following sections (Requirement 6.1):

        1. Header — system name and report title
        2. Patient Demographics — age and gender
        3. Medical Parameters — all ten liver function test values
        4. Prediction Result — binary label
        5. Probability Score — formatted as a percentage
        6. Algorithm Used — human-readable algorithm name
        7. Generation Timestamp — ISO 8601 format

        Args:
            patient: A :class:`~app.models.patient.Patient` ORM instance **or**
                a ``dict`` with the same attribute names.
            result: A :class:`~app.services.prediction_engine.PredictionResult`
                dataclass instance **or** a ``dict`` with the same keys.

        Returns:
            Raw PDF bytes ready to be served as a file download.
        """
        buffer = BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=2 * cm,
            leftMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
            title="Liver Disease Prediction Report",
            author="Liver Disease Prediction System",
            pageCompression=0,  # Disable compression so text is extractable as plain bytes
        )

        styles = getSampleStyleSheet()
        story = self._build_story(patient, result, styles)

        doc.build(story)

        pdf_bytes = buffer.getvalue()
        buffer.close()

        logger.info(
            "PDF report generated successfully (%d bytes).", len(pdf_bytes)
        )
        return pdf_bytes

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_story(self, patient: Any, result: Any, styles: Any) -> list:
        """Assemble the list of ReportLab flowables that make up the report."""

        # ---- Custom styles ------------------------------------------------
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=18,
            spaceAfter=6,
            textColor=colors.HexColor("#1a3c5e"),
        )
        subtitle_style = ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontSize=11,
            spaceAfter=4,
            textColor=colors.HexColor("#4a6fa5"),
        )
        section_heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=12,
            spaceBefore=14,
            spaceAfter=6,
            textColor=colors.HexColor("#1a3c5e"),
            borderPad=2,
        )
        body_style = styles["Normal"]

        story: list = []

        # ---- 1. Header ----------------------------------------------------
        story.append(Paragraph("Liver Disease Prediction Report", title_style))
        story.append(
            Paragraph("Liver Disease Prediction System", subtitle_style)
        )
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1a3c5e")))
        story.append(Spacer(1, 0.4 * cm))

        # ---- 2. Patient Demographics --------------------------------------
        story.append(Paragraph("Patient Demographics", section_heading_style))

        age = _get_attr(patient, "age")
        gender = _get_attr(patient, "gender")

        demographics_data = [
            ["Field", "Value"],
            ["Age", str(age) if age is not None else "N/A"],
            ["Gender", str(gender) if gender is not None else "N/A"],
        ]
        story.append(self._make_table(demographics_data))
        story.append(Spacer(1, 0.3 * cm))

        # ---- 3. Medical Parameters ----------------------------------------
        story.append(Paragraph("Medical Parameters", section_heading_style))

        param_data = [["Parameter", "Value"]]
        for attr_name, display_name in _PARAMETER_LABELS:
            value = _get_attr(patient, attr_name)
            param_data.append(
                [display_name, str(value) if value is not None else "N/A"]
            )
        story.append(self._make_table(param_data))
        story.append(Spacer(1, 0.3 * cm))

        # ---- 4–7. Prediction Result, Probability, Algorithm, Timestamp ----
        story.append(Paragraph("Prediction Result", section_heading_style))

        label = _get_attr(result, "label")
        probability = _get_attr(result, "probability")
        algorithm = _get_attr(result, "algorithm")
        timestamp = _get_attr(result, "timestamp")

        # Format probability as percentage
        if probability is not None:
            probability_str = f"{float(probability) * 100:.1f}%"
        else:
            probability_str = "N/A"

        # Map algorithm to human-readable name
        algorithm_display = _ALGORITHM_DISPLAY_NAMES.get(
            str(algorithm) if algorithm is not None else "",
            str(algorithm) if algorithm is not None else "N/A",
        )

        # Format timestamp as ISO 8601
        if isinstance(timestamp, datetime):
            timestamp_str = timestamp.isoformat()
        elif timestamp is not None:
            timestamp_str = str(timestamp)
        else:
            timestamp_str = datetime.utcnow().isoformat()

        result_data = [
            ["Field", "Value"],
            ["Prediction Label", str(label) if label is not None else "N/A"],
            ["Probability Score", probability_str],
            ["Algorithm Used", algorithm_display],
            ["Generation Timestamp", timestamp_str],
        ]
        story.append(self._make_table(result_data))
        story.append(Spacer(1, 0.5 * cm))

        # ---- Footer -------------------------------------------------------
        story.append(
            HRFlowable(width="100%", thickness=0.5, color=colors.grey)
        )
        story.append(Spacer(1, 0.2 * cm))
        story.append(
            Paragraph(
                "This report is generated automatically by the Liver Disease "
                "Prediction System and is intended for use by qualified "
                "healthcare professionals only.",
                ParagraphStyle(
                    "Footer",
                    parent=body_style,
                    fontSize=8,
                    textColor=colors.grey,
                ),
            )
        )

        return story

    @staticmethod
    def _make_table(data: list[list[str]]) -> Table:
        """Create a styled two-column table from a list of [label, value] rows.

        The first row is treated as a header row.
        """
        col_widths = [9 * cm, 8 * cm]
        table = Table(data, colWidths=col_widths, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    # Header row
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3c5e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                    ("TOPPADDING", (0, 0), (-1, 0), 6),
                    # Data rows — alternating background
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f5f8fc")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 1), (-1, -1), 9),
                    ("TOPPADDING", (0, 1), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
                    # Borders
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0cfe0")),
                    ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#1a3c5e")),
                    # Left column bold
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ]
            )
        )
        return table
