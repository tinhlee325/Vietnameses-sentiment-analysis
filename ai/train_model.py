import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ai.data_utils import VALID_LABELS, inspect_dataset, load_dataset, plot_confusion_matrix
from backend.utils.text_preprocessing import preprocess_series


DEFAULT_DATA_PATH = ROOT_DIR / "ai" / "data" / "comments.csv"
MODEL_DIR = ROOT_DIR / "backend" / "models"

MODEL_CONFIGS = {
    "naive_bayes": {
        "name": "Naive Bayes",
        "file_name": "naive_bayes.pkl",
        "estimator": MultinomialNB(),
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "file_name": "logistic_regression.pkl",
        "estimator": LogisticRegression(max_iter=1000, random_state=42),
    },
    "svm": {
        "name": "SVM",
        "file_name": "svm.pkl",
        "estimator": LinearSVC(random_state=42),
    },
}


def resolve_project_path(path_value) -> str:
    """Chuyển path tương đối thành path tuyệt đối theo thư mục project."""
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str(ROOT_DIR / path)


def train_models(
    data_path: str = str(DEFAULT_DATA_PATH),
    model_dir: str = str(MODEL_DIR),
    show_confusion_matrix: bool = True,
):
    """Train và lưu riêng 3 mô hình: Naive Bayes, Logistic Regression, SVM."""
    data_path = resolve_project_path(data_path)
    model_dir = Path(resolve_project_path(model_dir))

    df = load_dataset(data_path)
    inspect_dataset(df)

    df = df.dropna(subset=["comment", "label"]).copy()
    df["clean_comment"] = preprocess_series(df["comment"])
    df = df[df["clean_comment"].str.len() > 0]

    X = df["clean_comment"]
    y = df["label"]

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    trained_pipelines = {}

    for model_key, config in MODEL_CONFIGS.items():
        model_name = config["name"]
        print(f"=== HUẤN LUYỆN MÔ HÌNH: {model_name} ===")

        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
                ("model", config["estimator"]),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        results[model_key] = {
            "name": model_name,
            "accuracy": accuracy,
            "file_path": str(model_dir / config["file_name"]),
        }
        trained_pipelines[model_key] = pipeline

        print(f"Accuracy: {accuracy:.4f}")
        print("Classification report:")
        print(classification_report(y_test, y_pred, labels=VALID_LABELS, zero_division=0))

        if show_confusion_matrix:
            plot_confusion_matrix(
                y_test,
                y_pred,
                labels=VALID_LABELS,
                title=f"Confusion Matrix - {model_name}",
            )

        model_file = model_dir / config["file_name"]
        joblib.dump(pipeline, model_file)
        print(f"Đã lưu {model_name} tại: {model_file}")

    print("=== KẾT QUẢ SO SÁNH ===")
    for result in results.values():
        print(f"{result['name']}: {result['accuracy']:.4f}")

    print("\nĐã lưu riêng 3 mô hình.")
    return trained_pipelines, results


if __name__ == "__main__":
    train_models()
