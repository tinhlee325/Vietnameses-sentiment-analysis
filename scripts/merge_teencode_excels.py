from pathlib import Path

import pandas as pd

"""Phần code này sử dụng để kết hợp toàn bộ dữ liệu teencode mà cả nhóm tự thiết lập"""

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT_DIR / "data" / "teencode_merged.csv"

INPUT_FILES = [
    Path(r"C:\Users\Admin\Downloads\teencode1.xlsx"),
    Path(r"C:\Users\Admin\Downloads\teencode_qmt (1).xlsx"),
    Path(r"C:\Users\Admin\Downloads\teencode_thịnh.xlsx"),
    Path(r"C:\Users\Admin\Downloads\Book1.xlsx"),
]


def normalize_pair(teencode, normal):
    """Làm sạch một cặp teencode-normal."""
    teencode = "" if pd.isna(teencode) else str(teencode).strip()
    normal = "" if pd.isna(normal) else str(normal).strip()
    return teencode, normal


def read_sheet_pairs(file_path: Path, sheet_name: str) -> list[tuple[str, str]]:
    """Đọc một sheet Excel và trả về danh sách cặp teencode-normal."""
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    if df.shape[1] < 2:
        return []

    first_col, second_col = df.columns[:2]
    pairs = []

    # Nếu sheet đã có header chuẩn teencode-normal thì không xem header là dữ liệu.
    has_standard_header = (
        str(first_col).strip().lower() == "teencode"
        and str(second_col).strip().lower() == "normal"
    )

    # Nhiều file đang dùng cặp đầu tiên làm header, nên cần giữ header như một dòng dữ liệu.
    if not has_standard_header:
        pairs.append(normalize_pair(first_col, second_col))

    # Lấy 2 cột đầu làm dữ liệu teencode-normal.
    for _, row in df.iloc[:, :2].iterrows():
        pairs.append(normalize_pair(row.iloc[0], row.iloc[1]))

    # Bỏ dòng rỗng.
    return [(teencode, normal) for teencode, normal in pairs if teencode and normal]


def main():
    all_pairs = []

    for file_path in INPUT_FILES:
        excel_file = pd.ExcelFile(file_path)
        for sheet_name in excel_file.sheet_names:
            sheet_pairs = read_sheet_pairs(file_path, sheet_name)
            for teencode, normal in sheet_pairs:
                all_pairs.append(
                    {
                        "teencode": teencode,
                        "normal": normal,
                        "source_file": file_path.name,
                        "source_sheet": sheet_name,
                    }
                )

    merged = pd.DataFrame(all_pairs)

    # Bỏ trùng chính xác cùng teencode và normal.
    before_exact_dedup = len(merged)
    merged = merged.drop_duplicates(subset=["teencode", "normal"], keep="first")
    after_exact_dedup = len(merged)

    # Nếu cùng một teencode có nhiều normal khác nhau thì giữ tất cả.
    # Vì trong thực tế một từ teencode có thể có nhiều nghĩa tùy ngữ cảnh.
    conflict_rows = merged[merged.duplicated(subset=["teencode"], keep=False)].copy()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged[["teencode", "normal"]].to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Output: {OUTPUT_PATH}")
    print(f"Raw pairs: {len(all_pairs)}")
    print(f"After exact duplicate removal: {after_exact_dedup}")
    print(f"Final rows: {len(merged)}")
    print(f"Exact duplicate rows removed: {before_exact_dedup - after_exact_dedup}")
    print(f"Teencode with multiple meanings: {conflict_rows['teencode'].nunique()}")

    if not conflict_rows.empty:
        print("\nMultiple meanings preview, all meanings kept:")
        preview = conflict_rows.sort_values("teencode").head(20)
        print(preview[["teencode", "normal", "source_file", "source_sheet"]].to_string(index=False))


if __name__ == "__main__":
    main()
