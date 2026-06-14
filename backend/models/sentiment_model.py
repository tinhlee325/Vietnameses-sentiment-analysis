import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import joblib

from backend.utils.text_preprocessing import clean_text


MODEL_DIR = PROJECT_ROOT / "backend" / "models"
MODEL_CONFIGS = {
    "naive_bayes": {
        "name": "Naive Bayes",
        "path": MODEL_DIR / "naive_bayes.pkl",
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "path": MODEL_DIR / "logistic_regression.pkl",
    },
    "svm": {
        "name": "SVM",
        "path": MODEL_DIR / "svm.pkl",
    },
}


def load_model_by_key(model_key: str):
    """Load một mô hình cụ thể theo key."""
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Model không hợp lệ: {model_key}")

    model_path = MODEL_CONFIGS[model_key]["path"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {model_path}. Hãy train model trước."
        )

    return joblib.load(model_path)


def predict_sentiment(comment: str, model_key: str) -> str:
    """Dự đoán cảm xúc bằng một mô hình cụ thể."""
    model = load_model_by_key(model_key)
    clean_comment = clean_text(comment)
    prediction = model.predict([clean_comment])[0]
    return prediction


def run_interactive_prediction(model_key: str) -> None:
    """Cho phép nhập comment trong terminal để dự đoán bằng một model cụ thể."""
    model = load_model_by_key(model_key)
    model_name = MODEL_CONFIGS[model_key]["name"]

    print(f"Đang dự đoán bằng mô hình: {model_name}")
    print("Gõ 'exit' để thoát.\n")

    while True:
        comment = input("Comment: ").strip()
        if comment.lower() in {"exit", "quit"}:
            break
        if not comment:
            print("Vui lòng nhập comment.")
            continue

        clean_comment = clean_text(comment)
        prediction = model.predict([clean_comment])[0]
        print(f"Comment sau tiền xử lý: {clean_comment}")
        print(f"Cảm xúc dự đoán: {prediction}\n")


if __name__ == "__main__":
    run_interactive_prediction("svm")
