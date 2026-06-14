from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

# seaborn chỉ dùng để vẽ confusion matrix đẹp hơn.
# Nếu máy chưa cài seaborn, chương trình vẫn chạy bằng matplotlib.
try:
    import seaborn as sns
except ImportError:
    sns = None


# Danh sách nhãn hợp lệ của bài toán phân tích cảm xúc.
VALID_LABELS = ["negative", "neutral", "positive"]


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Đọc file CSV và kiểm tra các cột/giá trị cần thiết."""
    # Chuyển đường dẫn dạng chuỗi thành Path để kiểm tra file dễ hơn.
    path = Path(csv_path)

    # Nếu không tìm thấy dataset, dừng chương trình và báo lỗi rõ ràng.
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dataset: {csv_path}")

    # Đọc CSV bằng UTF-8 có BOM. Cách này phù hợp với file tiếng Việt
    # được lưu từ Excel/Windows dưới định dạng UTF-8-SIG.
    df = pd.read_csv(path, encoding="utf-8-sig")

    # Project bắt buộc phải có comment và label.
    # Cột rating có thể có, nhưng không bắt buộc cho mô hình hiện tại.
    required_columns = {"comment", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset thiếu cột: {missing_columns}")

    # Chỉ giữ những cột cần dùng để tránh các cột thừa làm rối quá trình xử lý.
    # mat_hang được giữ lại để thống kê/lọc theo ngành hàng nếu project mở rộng.
    selected_columns = ["comment", "label"]
    if "rating" in df.columns:
        selected_columns.append("rating")
    if "mat_hang" in df.columns:
        selected_columns.append("mat_hang")

    df = df[selected_columns].copy()

    # Chuẩn hóa label về chữ thường và bỏ khoảng trắng thừa.
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    # Kiểm tra label có nằm trong 3 nhãn hợp lệ hay không.
    invalid_labels = sorted(set(df["label"].dropna()) - set(VALID_LABELS))
    if invalid_labels:
        raise ValueError(
            "Label không hợp lệ. Chỉ dùng positive, neutral, negative. "
            f"Label sai: {invalid_labels}"
        )

    # Nếu dataset có rating, chuyển rating về dạng số và kiểm tra khoảng 1-5.
    # Lưu ý: rating chỉ được thống kê, không dùng để train trong phiên bản này.
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        valid_rating_mask = df["rating"].dropna().between(1, 5)
        invalid_rating_rows = df["rating"].dropna().loc[~valid_rating_mask]
        if not invalid_rating_rows.empty:
            raise ValueError("Rating không hợp lệ. Rating chỉ được nằm trong khoảng 1-5.")

    # Trả về DataFrame đã được kiểm tra.
    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """In thông tin cơ bản của dataset ra terminal."""
    # Tổng số dòng giúp biết kích thước dataset.
    print("=== THÔNG TIN DATASET ===")
    print(f"Số dòng dữ liệu: {len(df)}")

    # Kiểm tra dữ liệu thiếu theo từng cột.
    print("\nSố giá trị bị thiếu theo từng cột:")
    print(df.isnull().sum())

    # Đếm số mẫu của từng nhãn để xem dataset có bị lệch lớp không.
    print("\nSố lượng mẫu theo từng nhãn:")
    print(df["label"].value_counts())

    # Nếu có rating, thống kê thêm phân bố rating để tham khảo.
    if "rating" in df.columns:
        print("\nSố lượng mẫu theo từng rating:")
        print(df["rating"].value_counts().sort_index())
        print("\nLưu ý: rating chỉ được kiểm tra/thống kê, không dùng để train.")

    # Nếu có cột mặt hàng, thống kê để biết dataset đang thuộc nhóm sản phẩm nào.
    if "mat_hang" in df.columns:
        print("\nSố lượng mẫu theo từng mặt hàng:")
        print(df["mat_hang"].value_counts())
        print("\nLưu ý: mat_hang được giữ lại để định hướng phạm vi project.")

    print()


def plot_confusion_matrix(y_true, y_pred, labels, title: str) -> None:
    """Vẽ confusion matrix để quan sát mô hình nhầm giữa các nhãn nào."""
    # Tạo ma trận nhầm lẫn theo thứ tự nhãn cố định.
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Tạo vùng vẽ kích thước vừa đủ.
    plt.figure(figsize=(6, 5))

    # Nếu có seaborn, dùng heatmap để nhìn trực quan hơn.
    if sns is not None:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
        )
    else:
        # Nếu không có seaborn, dùng matplotlib thuần để vẫn hiển thị được.
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar()
        plt.xticks(range(len(labels)), labels, rotation=45)
        plt.yticks(range(len(labels)), labels)

        # Ghi số lượng mẫu lên từng ô của ma trận.
        for row_index, row in enumerate(cm):
            for col_index, value in enumerate(row):
                plt.text(col_index, row_index, value, ha="center", va="center")

    # Đặt tên trục và tiêu đề biểu đồ.
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    plt.show()
