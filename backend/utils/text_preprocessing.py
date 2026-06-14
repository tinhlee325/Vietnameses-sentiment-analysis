import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd


# Đường dẫn đến file từ điển teencode dùng trong tiền xử lý chung.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEENCODE_PATH = PROJECT_ROOT / "ai" / "data" / "teencode_merged.csv"


def normalize_whitespace(text: str) -> str:
    """Gộp nhiều khoảng trắng liên tiếp thành một khoảng trắng."""
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def load_teencode_dictionary():
    """Đọc từ điển teencode từ CSV và cache lại để dùng nhiều lần."""
    # Nếu chưa có file teencode, trả về rỗng để pipeline vẫn chạy bình thường.
    if not TEENCODE_PATH.exists():
        return tuple()

    # File CSV cần có 2 cột: teencode và normal.
    df = pd.read_csv(TEENCODE_PATH)
    required_columns = {"teencode", "normal"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"File teencode thiếu cột: {missing_columns}")

    # Chuẩn hóa chữ thường, bỏ khoảng trắng thừa và bỏ dòng rỗng.
    df = df[["teencode", "normal"]].dropna().copy()
    df["teencode"] = df["teencode"].astype(str).str.lower().str.strip()
    df["normal"] = df["normal"].astype(str).str.lower().str.strip()
    df = df[(df["teencode"].str.len() > 0) & (df["normal"].str.len() > 0)]

    # Nếu một teencode có nhiều nghĩa, tự động dùng nghĩa xuất hiện đầu tiên.
    # Muốn ưu tiên nghĩa khác thì đổi thứ tự dòng trong file CSV.
    df = df.drop_duplicates(subset=["teencode"], keep="first")

    # Thay cụm dài trước để tránh trường hợp "z nè" bị thay bởi "z" trước.
    pairs = list(df[["teencode", "normal"]].itertuples(index=False, name=None))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(pairs)


@lru_cache(maxsize=1)
def build_teencode_regex():
    """Tạo regex gộp để thay teencode nhanh hơn khi xử lý dataset lớn."""
    pairs = load_teencode_dictionary()
    if not pairs:
        return None, {}

    replacement_map = {teencode: normal for teencode, normal in pairs}
    pattern = "|".join(re.escape(teencode) for teencode, _ in pairs)
    regex = re.compile(rf"(?<!\w)({pattern})(?!\w)")
    return regex, replacement_map


def replace_teencode(text: str) -> str:
    """Thay teencode trong comment bằng dạng viết bình thường."""
    if not isinstance(text, str):
        return ""

    regex, replacement_map = build_teencode_regex()
    if regex is None:
        return normalize_whitespace(text)

    # Thêm khoảng trắng hai đầu để regex bắt được từ ở đầu/cuối câu.
    text = f" {text} "
    text = regex.sub(lambda match: f" {replacement_map[match.group(1)]} ", text)

    return normalize_whitespace(text)


def clean_text(text: str) -> str:
    """Làm sạch comment tiếng Việt, bao gồm cả chuẩn hóa teencode."""
    # Nếu dữ liệu đầu vào không phải chuỗi, trả về chuỗi rỗng để tránh lỗi.
    if not isinstance(text, str):
        return ""

    # Chuẩn hóa Unicode để các dấu tiếng Việt được biểu diễn thống nhất.
    text = unicodedata.normalize("NFC", text)

    # Chuyển toàn bộ chữ về dạng thường để "Tốt" và "tốt" được xem như nhau.
    text = text.lower()

    # Loại bỏ đường link nếu comment có chứa URL.
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Loại bỏ số điện thoại Việt Nam phổ biến như 0912345678 hoặc +84912345678.
    text = re.sub(r"(\+84|0)\d{8,10}", " ", text)

    # Chuẩn hóa teencode trước khi bỏ ký tự đặc biệt.
    text = replace_teencode(text)

    # Giữ lại chữ cái tiếng Việt và khoảng trắng, bỏ số/ký tự đặc biệt/dấu câu.
    text = re.sub(r"[^a-zA-ZÀ-ỹ\s]", " ", text)

    # Gộp nhiều khoảng trắng liên tiếp thành một khoảng trắng duy nhất.
    text = normalize_whitespace(text)

    # Trả về comment đã được làm sạch.
    return text


def preprocess_series(series):
    """Tiền xử lý toàn bộ cột comment trong pandas DataFrame."""
    # fillna("") giúp các comment bị thiếu không làm chương trình bị lỗi.
    return series.fillna("").apply(clean_text)
