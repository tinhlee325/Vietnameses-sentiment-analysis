from flask import Blueprint, jsonify, render_template, request

from backend.services.sentiment_service import SentimentService


sentiment_controller = Blueprint("sentiment", __name__)
sentiment_service = SentimentService()


def get_text_from_json(field_name: str) -> str:
    """Read a text field from the JSON request body."""
    data = request.get_json(silent=True) or {}
    return str(data.get(field_name, "")).strip()


@sentiment_controller.route("/")
def index():
    """Render the main sentiment analysis view."""
    return render_template("index.html")


@sentiment_controller.route("/health")
def health():
    """Return the health status used by the WSGI deployment."""
    return jsonify({"status": "ok"})


@sentiment_controller.route("/api/models", methods=["GET"])
def list_models():
    """Return the three supported machine-learning models."""
    return jsonify({"models": sentiment_service.list_models()})


@sentiment_controller.route("/api/predict/<model_key>", methods=["POST"])
def predict_by_model(model_key):
    """Predict sentiment using the model selected by the user."""
    if not sentiment_service.has_model(model_key):
        return jsonify({"error": "Model không hợp lệ."}), 404

    comment = get_text_from_json("comment")
    if not comment:
        return jsonify({"error": "Vui lòng nhập comment."}), 400

    return jsonify(sentiment_service.predict(model_key, comment))


@sentiment_controller.route("/api/preprocess-teencode", methods=["POST"])
def preprocess_teencode():
    """Preview teencode replacement and shared text preprocessing."""
    text = get_text_from_json("text")
    if not text:
        return jsonify({"error": "Vui lòng nhập text cần xử lý."}), 400

    return jsonify(sentiment_service.preprocess(text))
