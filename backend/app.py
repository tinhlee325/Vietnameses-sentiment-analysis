import sys
from pathlib import Path

from flask import Flask


# Add the project root so package imports work when this file is run directly.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from backend.controllers.sentiment_controller import sentiment_controller


# Frontend files stay separate from backend code.
app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "frontend" / "templates"),
    static_folder=str(ROOT_DIR / "frontend" / "static"),
    static_url_path="/static",
)
app.register_blueprint(sentiment_controller)


if __name__ == "__main__":
    from wsgi import run_server

    run_server()
