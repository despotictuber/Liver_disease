"""Input validation for patient data submitted via the prediction form."""

from dataclasses import dataclass, field


@dataclass
class ValidationResult:
    """Result of validating patient form data.

    Attributes:
        ok: True if all fields are valid, False otherwise.
        errors: Mapping of field name to a descriptive error message.
    """

    ok: bool
    errors: dict[str, str] = field(default_factory=dict)


class InputValidator:
    """Validates raw patient form data before any processing occurs.

    All required fields are checked for presence, type correctness, and
    clinical plausibility.  Every invalid field is collected before
    returning so the caller receives a complete picture of what needs to
    be corrected (no fail-fast behaviour).
    """

    # Clinical ranges (inclusive) for each numeric field.
    FIELD_RANGES: dict[str, tuple] = {
        "age": (1, 120),
        "total_bilirubin": (0.1, 75.0),
        "direct_bilirubin": (0.0, 20.0),
        "alkaline_phosphotase": (20, 2000),
        "alamine_aminotransferase": (1, 2000),
        "aspartate_aminotransferase": (1, 5000),
        "total_proteins": (2.0, 10.0),
        "albumin": (0.5, 6.0),
        "albumin_globulin_ratio": (0.1, 3.0),
    }

    # Accepted gender values.
    GENDER_VALUES: set[str] = {"Male", "Female"}

    # All fields that must be present in the submitted form data.
    _REQUIRED_FIELDS: tuple[str, ...] = (
        "age",
        "gender",
        "total_bilirubin",
        "direct_bilirubin",
        "alkaline_phosphotase",
        "alamine_aminotransferase",
        "aspartate_aminotransferase",
        "total_proteins",
        "albumin",
        "albumin_globulin_ratio",
    )

    def validate(self, form_data: dict) -> ValidationResult:
        """Validate raw form data and return a :class:`ValidationResult`.

        The method collects *all* errors before returning — it does not
        stop at the first invalid field.  Valid fields are never cleared
        or modified.

        Args:
            form_data: A dict of field names to string values, typically
                obtained from ``flask.request.form``.

        Returns:
            :class:`ValidationResult` with ``ok=True`` and an empty
            ``errors`` dict when every field is valid, or ``ok=False``
            and a non-empty ``errors`` dict describing each problem.
        """
        errors: dict[str, str] = {}

        # ------------------------------------------------------------------ #
        # 1. Presence check — every required field must exist and be non-empty
        # ------------------------------------------------------------------ #
        for field_name in self._REQUIRED_FIELDS:
            value = form_data.get(field_name)
            if value is None or str(value).strip() == "":
                errors[field_name] = f"'{field_name}' is required."

        # ------------------------------------------------------------------ #
        # 2. Age — must be a whole-number integer in [1, 120]
        # ------------------------------------------------------------------ #
        if "age" not in errors:
            raw_age = str(form_data["age"]).strip()
            try:
                # Reject floats like "25.5" — age must be an integer.
                if "." in raw_age:
                    raise ValueError("Age must be a whole number.")
                age_value = int(raw_age)
                lo, hi = self.FIELD_RANGES["age"]
                if not (lo <= age_value <= hi):
                    errors["age"] = (
                        f"Age must be between {lo} and {hi}."
                    )
            except ValueError:
                errors["age"] = "Age must be a whole number between 1 and 120."

        # ------------------------------------------------------------------ #
        # 3. Gender — must be exactly "Male" or "Female"
        # ------------------------------------------------------------------ #
        if "gender" not in errors:
            gender_value = str(form_data["gender"]).strip()
            if gender_value not in self.GENDER_VALUES:
                errors["gender"] = (
                    "Gender must be 'Male' or 'Female'."
                )

        # ------------------------------------------------------------------ #
        # 4. Numeric fields — type conversion and clinical range check
        # ------------------------------------------------------------------ #
        numeric_fields = [f for f in self._REQUIRED_FIELDS if f not in ("age", "gender")]

        for field_name in numeric_fields:
            if field_name in errors:
                # Already flagged as missing — skip range check.
                continue

            raw_value = str(form_data[field_name]).strip()
            lo, hi = self.FIELD_RANGES[field_name]

            try:
                numeric_value = float(raw_value)
            except ValueError:
                errors[field_name] = (
                    f"'{field_name}' must be a numeric value between {lo} and {hi}."
                )
                continue

            if not (lo <= numeric_value <= hi):
                errors[field_name] = (
                    f"'{field_name}' must be between {lo} and {hi}."
                )

        return ValidationResult(ok=len(errors) == 0, errors=errors)
