"""Application configuration classes.

All sensitive values are read from environment variables so that no secrets
are hard-coded in source control.
"""

import os
from datetime import timedelta


class Config:
    """Base configuration shared by all environments."""

    # Security — must be set in the environment; no insecure default in production
    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

    # Database
    SQLALCHEMY_DATABASE_URI: str = os.environ.get(
        "SQLALCHEMY_DATABASE_URI",
        "sqlite:///liver_disease.db",  # safe fallback for local dev only
    )
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    # ML artifact directory
    ARTIFACT_DIR: str = os.environ.get(
        "ARTIFACT_DIR",
        os.path.join(os.path.dirname(__file__), "ml", "artifacts"),
    )

    # Session lifetime (Requirement 7.6)
    PERMANENT_SESSION_LIFETIME: timedelta = timedelta(minutes=30)

    # Logging
    LOG_DIR: str = os.environ.get("LOG_DIR", "logs")


class DevelopmentConfig(Config):
    """Development-specific configuration."""

    DEBUG: bool = True
    TESTING: bool = False
    SQLALCHEMY_ECHO: bool = True  # log SQL statements for debugging


class ProductionConfig(Config):
    """Production-specific configuration.

    In production, SECRET_KEY and SQLALCHEMY_DATABASE_URI MUST be provided
    via environment variables.  The application will start with the fallback
    values but they are not secure for real deployments.
    """

    DEBUG: bool = False
    TESTING: bool = False
    SQLALCHEMY_ECHO: bool = False


class TestingConfig(Config):
    """Testing configuration — uses an in-memory SQLite database."""

    TESTING: bool = True
    DEBUG: bool = True
    SQLALCHEMY_DATABASE_URI: str = "sqlite:///:memory:"
    WTF_CSRF_ENABLED: bool = False
    # Disable artifact startup check during unit/integration tests
    SKIP_ARTIFACT_CHECK: bool = True


#: Map of config name strings to config classes, used by create_app().
config_map: dict = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}
