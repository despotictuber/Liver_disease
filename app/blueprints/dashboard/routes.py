"""Dashboard blueprint — summary statistics view.

Implements Requirements 8.1 and 8.5.
"""

import logging

from flask import abort, render_template
from flask_login import login_required

from app.blueprints.dashboard import dashboard_bp
from app.services.repositories import PredictionRepository, RepositoryError

logger = logging.getLogger(__name__)


@dashboard_bp.route("")
@login_required
def dashboard():
    """Render the dashboard with aggregate prediction statistics.

    Calls :meth:`PredictionRepository.get_stats` to retrieve:
    - total_predictions
    - positive_count
    - negative_count
    - by_algorithm (dict)

    Returns HTTP 503 if the database is unreachable.

    Implements Requirements 8.1, 8.5.
    """
    try:
        stats = PredictionRepository().get_stats()
    except RepositoryError as exc:
        logger.error("Dashboard: failed to load stats: %s", exc)
        abort(503)

    return render_template("dashboard/index.html", stats=stats)
