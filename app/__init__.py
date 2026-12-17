import os
import logging
from logging.handlers import RotatingFileHandler
from datetime import date, timedelta, timezone
from zoneinfo import ZoneInfo

from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_compress import Compress
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

db = SQLAlchemy()
limiter = Limiter(key_func=get_remote_address, default_limits=[])

LOGS_DIR = os.environ.get(
    "LOGS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs"),
)


def setup_logging(app: Flask):
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    file_handler = RotatingFileHandler(
        f"{LOGS_DIR}/app.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]"
    ))
    
    root_logger = logging.getLogger()
    # Only add once — root logger covers all app.* child loggers via propagation
    if not any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers):
        root_logger.addHandler(file_handler)
    if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)

    # Werkzeug logs every HTTP request at INFO — too noisy for app.log
    logging.getLogger('werkzeug').setLevel(logging.WARNING)

    # Do NOT add a second handler to app.logger — it propagates to root and would duplicate every line
    app.logger.setLevel(logging.INFO)
    app.logger.info("Paper Agent startup")
    
    return file_handler


# Backfill of ProjectPaper.origin, only where it is certain: a paper in exactly one project was added there by
# URL if its source says so (only the URL add sets "manual"/"web"; a copied paper would be in two projects), and
# otherwise found by a crawl there. Papers in several projects stay unknown. Runs on every start like the other
# migrations, but only touches rows without an origin, and every link created since sets one.
# One-time: crawls from before llm_usage existed count with their crawl_logs.total_tokens. Runs only
# while the table is still empty, so it never adds a crawl twice.
USAGE_BACKFILL_SQL = (
    "INSERT INTO llm_usage (project_id, kind, tokens, calls, created_at) "
    "SELECT project_id, 'crawl', total_tokens, NULL, started_at FROM crawl_logs "
    "WHERE total_tokens > 0 AND NOT EXISTS (SELECT 1 FROM llm_usage)"
)

# The chat used to keep arXiv's abstract page as a paper's full text (ar5iv redirects there for papers it
# hasn't converted yet); dropping those makes the next question fetch the real text
STALE_PAPER_TEXT_SQL = (
    "DELETE FROM paper_texts WHERE text LIKE '%Skip to main content%' AND text LIKE '%Submission history%'"
)

ORIGIN_BACKFILL_SQL = (
    "UPDATE project_papers SET origin = CASE WHEN (SELECT source FROM papers WHERE id = paper_id) IN ('manual', 'web') "
    "THEN 'manual' ELSE 'crawl' END WHERE origin IS NULL "
    "AND (SELECT COUNT(*) FROM project_papers x WHERE x.paper_id = project_papers.paper_id) = 1"
)


# Summaries from before summary_version was recorded: made from the latest version when they are not older than
# it (or there is only v1); otherwise left unknown, which the card shows as "from an earlier version"
SUMMARY_VERSION_BACKFILL_SQL = (
    "UPDATE paper_summaries SET summary_version = (SELECT arxiv_version FROM papers p WHERE p.id = paper_id) "
    "WHERE summary_version IS NULL AND EXISTS (SELECT 1 FROM papers p WHERE p.id = paper_id "
    "AND p.arxiv_version IS NOT NULL AND (p.arxiv_version = 1 OR date(generated_at) >= p.arxiv_updated))"
)


def create_app():
    app = Flask(__name__)

    SECRET_KEY = os.environ.get("SECRET_KEY")
    SITE_PASSWORD = os.environ.get("SITE_PASSWORD")
    if not SECRET_KEY:
        raise EnvironmentError("SECRET_KEY environment variable is required")
    if not SITE_PASSWORD:
        raise EnvironmentError("SITE_PASSWORD environment variable is required")
    app.config["SECRET_KEY"] = SECRET_KEY
    app.config["SITE_PASSWORD"] = SITE_PASSWORD
    app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get(
        "DATABASE_URL", "sqlite:////tmp/test.db"
    )
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    app.config["SESSION_TYPE"] = "filesystem"
    app.config["SESSION_PERMANENT"] = True
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)

    db.init_app(app)
    limiter.init_app(app)
    # gzip/brotli for HTML and htmx partials: a project page with a few hundred cards is ~5 MB raw, ~0.5 MB
    # compressed, and phones were downloading the raw size on every load and every list re-render
    Compress(app)

    from app.models import Project, Paper, PaperSummary, ProjectPaper, CrawlLog
    from sqlalchemy import event as _sa_event
    from app.paper_lists import fold

    with app.app_context():
        # Set SQLite PRAGMAs on every new connection — busy_timeout is per-connection,
        # so setting it once at startup only covered the first connection in the pool.
        @_sa_event.listens_for(db.engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()
            # the list search: "stefani" finds "Štefánik" (app/paper_lists.py)
            dbapi_conn.create_function("fold", 1, fold, deterministic=True)

        db.create_all()

        # Schema migrations — safe to run repeatedly; errors on existing columns are swallowed
        _migrations = [
            "ALTER TABLE projects ADD COLUMN saved_keywords TEXT",
            "ALTER TABLE projects ADD COLUMN crawl_hour INTEGER",
            "ALTER TABLE paper_summaries ADD COLUMN tokens_used INTEGER DEFAULT 0",
            "ALTER TABLE crawl_logs ADD COLUMN paper_limit INTEGER DEFAULT 0",
            "ALTER TABLE crawl_logs ADD COLUMN sources_used TEXT",
            "ALTER TABLE crawl_logs ADD COLUMN keyword_counts TEXT",
            "ALTER TABLE papers ADD COLUMN page_count INTEGER",
            "ALTER TABLE projects ADD COLUMN trashed_at DATETIME",
            "ALTER TABLE papers ADD COLUMN figure_caption TEXT",
            "ALTER TABLE papers ADD COLUMN figure_pdf_tried_at DATETIME",
            "CREATE TABLE IF NOT EXISTS screened_papers (id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL REFERENCES projects(id), arxiv_id TEXT NOT NULL, screening_hash TEXT NOT NULL, is_relevant INTEGER NOT NULL DEFAULT 0, screened_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
            "CREATE INDEX IF NOT EXISTS idx_screened_lookup ON screened_papers(project_id, arxiv_id, screening_hash)",
            "ALTER TABLE papers ADD COLUMN citation_fetched_at DATETIME",
            "ALTER TABLE project_papers ADD COLUMN paper_tags TEXT DEFAULT '[]'",
            "ALTER TABLE papers ADD COLUMN enrich_complete INTEGER DEFAULT 0",
            "ALTER TABLE papers ADD COLUMN citation_manual BOOLEAN DEFAULT 0",
            "ALTER TABLE project_papers ADD COLUMN notes_height INTEGER",
            "ALTER TABLE project_papers ADD COLUMN collected_at DATETIME",
            # One-time backfill: added_at used to be overwritten on every move into Collection,
            # so for already-curated papers it currently holds the collection date, not the crawl date.
            "UPDATE project_papers SET collected_at = added_at WHERE manual_tag IS NOT NULL AND collected_at IS NULL",
            "ALTER TABLE papers ADD COLUMN web_enrich_attempts INTEGER DEFAULT 0",
            "ALTER TABLE papers ADD COLUMN web_enrich_last_attempt_at DATETIME",
            "ALTER TABLE papers ADD COLUMN citation_attempted_at DATETIME",
            "ALTER TABLE project_papers ADD COLUMN relevance_reason TEXT",
            "ALTER TABLE paper_summaries ADD COLUMN content_source TEXT",
            "ALTER TABLE project_papers ADD COLUMN origin TEXT",
            "ALTER TABLE project_papers ADD COLUMN origin_project_id INTEGER",
            ORIGIN_BACKFILL_SQL,
            "ALTER TABLE papers ADD COLUMN full_text_attempts INTEGER DEFAULT 0",
            "ALTER TABLE project_papers ADD COLUMN screen_source TEXT",
            "ALTER TABLE project_papers ADD COLUMN trashed_reason TEXT",
            "ALTER TABLE project_papers ADD COLUMN found_via TEXT",
            "ALTER TABLE project_papers ADD COLUMN citations_checked_at DATETIME",
            STALE_PAPER_TEXT_SQL,
            "CREATE INDEX IF NOT EXISTS idx_llm_usage_project ON llm_usage(project_id, kind)",
            USAGE_BACKFILL_SQL,
            "ALTER TABLE projects ADD COLUMN use_biorxiv BOOLEAN DEFAULT 0",
            "ALTER TABLE papers ADD COLUMN doi TEXT",
            "ALTER TABLE papers ADD COLUMN page_url TEXT",
            "ALTER TABLE papers ADD COLUMN scholar_lookup_at DATETIME",
            "ALTER TABLE projects ADD COLUMN per_person BOOLEAN DEFAULT 0",
            "ALTER TABLE project_papers ADD COLUMN moved_by_id INTEGER",
            "ALTER TABLE project_papers ADD COLUMN moved_at DATETIME",
            "ALTER TABLE project_papers ADD COLUMN notes_runs TEXT",
            "ALTER TABLE project_papers ADD COLUMN tags_at_off TEXT",
            "ALTER TABLE chat_messages ADD COLUMN member_id INTEGER",
            # Card redesign (2026-11-12): links, corresponding authors and venue from the paper (app/resources.py),
            # arXiv version/comment (app/arxiv_meta.py), references for "also cites" (app/connections.py)
            "ALTER TABLE papers ADD COLUMN code_url TEXT",
            "ALTER TABLE papers ADD COLUMN project_url TEXT",
            "ALTER TABLE papers ADD COLUMN corresponding_authors TEXT",
            "ALTER TABLE papers ADD COLUMN venue TEXT",
            "ALTER TABLE papers ADD COLUMN resources_checked_at DATETIME",
            "ALTER TABLE papers ADD COLUMN github_stars INTEGER",
            "ALTER TABLE papers ADD COLUMN github_checked_at DATETIME",
            "ALTER TABLE papers ADD COLUMN arxiv_version INTEGER",
            "ALTER TABLE papers ADD COLUMN arxiv_updated DATE",
            "ALTER TABLE papers ADD COLUMN arxiv_comment TEXT",
            "ALTER TABLE papers ADD COLUMN journal_ref TEXT",
            "ALTER TABLE papers ADD COLUMN arxiv_meta_at DATETIME",
            "ALTER TABLE papers ADD COLUMN references_fetched_at DATETIME",
            "ALTER TABLE papers ADD COLUMN references_attempted_at DATETIME",
            "CREATE INDEX IF NOT EXISTS idx_paper_references_paper ON paper_references(paper_id)",
            # Who saved a per-person note last, and when (the legend under the note, 2026-11-16)
            "ALTER TABLE project_papers ADD COLUMN notes_edited_at DATETIME",
            "ALTER TABLE project_papers ADD COLUMN notes_edited_by INTEGER",
            # Nightly crawl reminders when nobody uses a project (app/activity.py); counting starts at this deploy
            "ALTER TABLE projects ADD COLUMN last_activity_at DATETIME",
            "ALTER TABLE projects ADD COLUMN inactivity_reminders INTEGER DEFAULT 0",
            "UPDATE projects SET last_activity_at = CURRENT_TIMESTAMP WHERE last_activity_at IS NULL",
            # New arXiv versions (app/versions.py, 2026-11-27)
            "ALTER TABLE paper_summaries ADD COLUMN summary_version INTEGER",
            "ALTER TABLE paper_summaries ADD COLUMN version_changes TEXT",
            "ALTER TABLE paper_summaries ADD COLUMN previous_summary TEXT",
            "ALTER TABLE paper_member_states ADD COLUMN version_seen INTEGER",
            "ALTER TABLE project_papers ADD COLUMN version_seen INTEGER",
            "ALTER TABLE project_papers ADD COLUMN put_back_at DATETIME",
            "ALTER TABLE project_papers ADD COLUMN reject_reason TEXT",
            "ALTER TABLE screened_papers ADD COLUMN reason TEXT",
            SUMMARY_VERSION_BACKFILL_SQL,
            # How often each address gets crawl emails (app/weekly.py, 2026-12-03)
            "ALTER TABLE projects ADD COLUMN email_prefs TEXT",
            "ALTER TABLE projects ADD COLUMN weekly_sent_at DATETIME",
            "ALTER TABLE papers ADD COLUMN scholar_venue TEXT",
            "ALTER TABLE papers ADD COLUMN scholar_venue_short TEXT",
            "ALTER TABLE papers ADD COLUMN scholar_venue_at DATETIME",
        ]
        for _sql in _migrations:
            try:
                db.session.execute(db.text(_sql))
                db.session.commit()
            except Exception:
                db.session.rollback()

        # Every notification address is a person in its project (app/members.py); only matters once a
        # project switches per-person mode on. Idempotent: adds only addresses without a person yet.
        from app import members as _members_sync
        from app.models import Project as _Project
        for _p in _Project.query.filter(_Project.notification_emails.isnot(None)).all():
            _members_sync.sync_from_emails(_p)
        db.session.commit()

        # Addresses from before the email setting existed keep their nightly email; new ones get weekly
        # (app/weekly.py). Only projects never given settings (NULL); new projects start with "{}".
        import json as _json
        for _p in _Project.query.filter(_Project.email_prefs.is_(None)).all():
            _p.email_prefs = _json.dumps({e.strip().lower(): "nightly"
                                          for e in (_p.notification_emails or "").split(",") if e.strip()})
        db.session.commit()

        # Re-enrich papers with missing authors — can happen if the arXiv enrichment thread
        # hit a 429 at startup. Scholar (institutions/citations) runs separately so those
        # papers end up partially enriched. Only kick off threads for visibly broken papers
        # (missing authors); the nightly backfill handles the full enrich_complete sweep.
        _needs_author_enrichment: list[tuple[int, str, int]] = []
        try:
            from app.models import Paper, ProjectPaper
            _author_gaps = db.session.execute(db.text(
                "SELECT DISTINCT p.id, p.arxiv_id, pp.project_id "
                "FROM papers p JOIN project_papers pp ON pp.paper_id = p.id "
                "WHERE p.enrich_complete = 0 "
                "AND (p.authors IS NULL OR p.authors = '[]' OR p.authors = '') "
                "AND p.arxiv_id NOT LIKE 'web:%'"
            )).fetchall()
            for row in _author_gaps:
                _needs_author_enrichment.append((row[2], row[1], row[0]))
        except Exception:
            pass

    from app.auth import auth_bp
    from app.routes import projects_bp, papers_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(projects_bp)
    app.register_blueprint(papers_bp)

    from app import activity
    app.after_request(activity.record)

    app.jinja_env.globals["date"] = date
    app.jinja_env.globals["timedelta"] = timedelta
    from app.crawl import MAX_WEB_ENRICH_ATTEMPTS, web_enrich_can_help
    app.jinja_env.globals["max_web_enrich_attempts"] = MAX_WEB_ENRICH_ATTEMPTS
    app.jinja_env.globals["web_enrich_can_help"] = web_enrich_can_help
    from app.crawl import enrich_step
    app.jinja_env.globals["enrich_step"] = enrich_step
    from app.connections import card_connections
    app.jinja_env.globals["card_connections"] = card_connections
    from app import venues
    app.jinja_env.globals["venue_info"] = venues.info  # badge in the title list, Venue on the card
    app.jinja_env.globals["preprint_tip"] = venues.PREPRINT_TIP
    from app import chat
    chat.init_app(app)
    from app import members as _members, versions as _versions
    app.jinja_env.globals.update(
        person=_members.current,
        card_section=lambda pp: _members.section_for(pp, _members.current(pp.project)),
        unseen_move=lambda pp: _members.unseen_move(pp, _members.current(pp.project)),
        version_unseen=lambda pp: _versions.unseen(pp, _members.current(pp.project)),
        summary_outdated=lambda paper: _versions.summary_outdated(paper),
        my_tags=lambda pp: _members.tags_for(pp, _members.current(pp.project)),
        my_state=lambda pp: _members.state(pp, _members.current(pp.project)),
        others_marks=lambda pp: _members.others(pp, _members.current(pp.project)),
        paper_votes=_members.votes,
        average_vote=_members.average_vote,
        project_members=_members.members,
        note_runs=_members.runs,
        note_last_edit=_members.last_edit,
    )

    _berlin = ZoneInfo("Europe/Berlin")

    @app.template_filter("berlin_time")
    def berlin_time_filter(dt, fmt="%b %d, %H:%M"):
        if dt is None:
            return ""
        return dt.replace(tzinfo=timezone.utc).astimezone(_berlin).strftime(fmt)

    @app.template_filter("tokens_short")
    def tokens_short_filter(n):
        n = n or 0
        if n >= 1_000_000_000:
            return f"{n / 1_000_000_000:.2f}B"
        if n >= 1_000_000:
            return f"{n / 1_000_000:.2f}M"
        return f"{n / 1000:.1f}k"

    @app.template_filter("est_cost")
    def est_cost_filter(n):
        from app.models import estimated_cost_eur
        return f"{estimated_cost_eur(n):.2f}"

    @app.route("/")
    def index():
        from flask import redirect
        return redirect("/projects")

    setup_logging(app)

    if _needs_author_enrichment:
        import threading as _threading
        import time as _time
        import logging as _log_e

        def _enrich_author_gaps(items, _app):
            _time.sleep(30)  # wait well past nightly crawl window before hitting arXiv
            _log_e.getLogger(__name__).info(
                "[startup] Re-enriching %d papers missing authors", len(items)
            )
            for project_id, arxiv_id, paper_id in items:
                try:
                    from app.crawl import start_collection_add_async
                    start_collection_add_async(project_id, arxiv_id, paper_id, _app)
                    _time.sleep(5)  # stagger arXiv requests
                except Exception:
                    pass

        _threading.Thread(
            target=_enrich_author_gaps,
            args=(_needs_author_enrichment, app),
            daemon=True,
        ).start()

    return app