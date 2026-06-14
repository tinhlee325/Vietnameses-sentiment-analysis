import sys
import os
from pathlib import Path

from waitress import serve

# ROOT_DIR là thư mục gốc của project.
ROOT_DIR = Path(__file__).resolve().parent

# Thêm ROOT_DIR vào sys.path để import app.py ổn định khi chạy trực tiếp.
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Cấu hình UTF-8 để terminal Windows hiển thị tiếng Việt ổn định hơn.
try:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from app import app


# HOST=0.0.0.0 nghĩa là server nhận request từ các máy khác,
# không chỉ nhận request từ chính máy đang chạy như 127.0.0.1.
DEFAULT_HOST = os.getenv("HOST", "0.0.0.0")

# PORT lấy từ biến môi trường để dễ deploy lên cloud.
# Nếu không có biến PORT, server dùng cổng 5000.
DEFAULT_PORT = int(os.getenv("PORT", "5000"))

# Số luồng xử lý request đồng thời của Waitress.
# Có thể tăng lên khi nhiều người dùng truy cập cùng lúc.
DEFAULT_THREADS = int(os.getenv("WAITRESS_THREADS", "8"))


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    threads: int = DEFAULT_THREADS,
):
    """Chạy Flask app bằng Waitress WSGI server."""
    # Waitress là WSGI server chạy tốt trên Windows.
    # Dùng Waitress sẽ không còn cảnh báo Flask development server.
    print(f"WSGI server đang chạy tại: http://{host}:{port}")
    print(f"Số luồng xử lý request: {threads}")
    print("Nhấn Ctrl+C trong terminal để dừng server.\n")

    # serve() nhận Flask app và bắt đầu lắng nghe request HTTP.
    serve(app, host=host, port=port, threads=threads)


# Khi chạy python wsgi.py, khởi động WSGI server.
if __name__ == "__main__":
    run_server()
