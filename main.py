import socket
import sys
import threading
import webbrowser
from pathlib import Path

from ai.train_model import train_models
from backend.models.sentiment_model import MODEL_CONFIGS, run_interactive_prediction


ROOT_DIR = Path(__file__).resolve().parent
WEB_URL = "http://127.0.0.1:5000"

try:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def print_menu():
    print("\n=== SENTIMENT AI PROJECT ===")
    print("1. Train cả 3 model")
    print("2. Predict bằng Naive Bayes")
    print("3. Predict bằng Logistic Regression")
    print("4. Predict bằng SVM")
    print("5. Mở web demo")
    print("6. Train cả 3 model rồi mở web demo")
    print("0. Thoát")


def all_model_files_exist():
    return all(config["path"].exists() for config in MODEL_CONFIGS.values())


def print_missing_models():
    missing = [
        str(config["path"])
        for config in MODEL_CONFIGS.values()
        if not config["path"].exists()
    ]
    if missing:
        print("\nThiếu các file model sau:")
        for path in missing:
            print(f"- {path}")
        print("Hãy chọn 1 để train cả 3 model trước.")


def run_web_app():
    if not all_model_files_exist():
        print_missing_models()
        return

    print(f"\nWeb demo đang chạy tại: {WEB_URL}")
    print("Nếu trình duyệt không tự mở, hãy copy URL này dán vào Chrome/Edge.")
    print("Server sẽ lắng nghe trên 0.0.0.0 để máy khác có thể truy cập.")
    print(f"Trong cùng mạng LAN, có thể thử: http://{get_lan_ip()}:5000")
    print("Nhấn Ctrl+C trong terminal để dừng server.\n")

    threading.Timer(1.0, lambda: webbrowser.open(WEB_URL)).start()

    from wsgi import run_server

    run_server(host="0.0.0.0", port=5000)


def get_lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "YOUR-LAN-IP"

def main():
    while True:
        print_menu()
        choice = input("Chọn chức năng: ").strip()

        if choice == "1":
            train_models()
        elif choice == "2":
            run_interactive_prediction("naive_bayes")
        elif choice == "3":
            run_interactive_prediction("logistic_regression")
        elif choice == "4":
            run_interactive_prediction("svm")
        elif choice == "5":
            run_web_app()
        elif choice == "6":
            train_models()
            run_web_app()
        elif choice == "0":
            print("Đã thoát chương trình.")
            break
        else:
            print("Lựa chọn không hợp lệ.")


if __name__ == "__main__":
    main()
