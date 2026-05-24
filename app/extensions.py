"""Flask extension instances.

These objects are created here at module level (not bound to any app yet).
They are initialised against a concrete Flask app inside ``create_app()``
via the ``init_app()`` pattern, which supports the Application Factory
pattern and makes testing straightforward.
"""

from flask_bcrypt import Bcrypt
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy

#: SQLAlchemy ORM instance — call ``db.init_app(app)`` in the factory.
db: SQLAlchemy = SQLAlchemy()

#: Flask-Login manager — call ``login_manager.init_app(app)`` in the factory.
login_manager: LoginManager = LoginManager()

# Redirect unauthenticated users to the login view (Requirement 7.1)
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "warning"

#: Flask-Bcrypt instance — call ``bcrypt.init_app(app)`` in the factory.
bcrypt: Bcrypt = Bcrypt()
