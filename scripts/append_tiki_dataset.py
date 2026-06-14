from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
OLD_DATASET_PATH = ROOT_DIR / "ai" / "data" / "comments.csv"
NEW_DATASET_PATH = Path(r"C:\Users\Admin\Downloads\tiki_reviews_clean (2).csv")
BACKUP_PATH = ROOT_DIR / "ai" / "data" / "comments_backup_before_append.csv"

LABEL_MAP = {
    "very_positive": "positive",
    "very_negative": "negative",
}

VALID_LABELS = {"positive", "neutral", "negative"}
DEFAULT_MAT_HANG = "thiết bị điện tử"


def normalize_new_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Chọn đúng cột từ file Tiki mới và chuẩn hóa về schema của project."""
    required_columns = {"content", "rating", "sentiment"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"File mới thiếu cột: {missing_columns}")

    normalized = pd.DataFrame(
        {
            "comment": df["content"].astype(str).str.strip(),
            "rating": pd.to_numeric(df["rating"], errors="coerce"),
            "label": df["sentiment"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace(LABEL_MAP),
            "mat_hang": DEFAULT_MAT_HANG,
        }
    )

    normalized = normalized.dropna(subset=["comment", "rating", "label"])
    normalized = normalized[normalized["comment"].str.len() > 0]
    normalized = normalized[normalized["rating"].between(1, 5)]
    normalized = normalized[normalized["label"].isin(VALID_LABELS)]

    # Bỏ comment trùng trong file mới để không làm dataset bị lặp quá nhiều.
    normalized = normalized.drop_duplicates(subset=["comment"], keep="first")
    return normalized


def normalize_old_dataset(df: pd.DataFrame, rating_lookup: pd.Series) -> pd.DataFrame:
    """Chuẩn hóa dataset cũ và bổ sung rating nếu comment trùng file mới."""
    required_columns = {"comment", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset cũ thiếu cột: {missing_columns}")

    normalized = df.copy()
    normalized["comment"] = normalized["comment"].astype(str).str.strip()
    normalized["label"] = (
        normalized["label"].astype(str).str.strip().str.lower().replace(LABEL_MAP)
    )

    if "rating" not in normalized.columns:
        normalized["rating"] = pd.NA
    if "mat_hang" not in normalized.columns:
        normalized["mat_hang"] = DEFAULT_MAT_HANG

    missing_rating = normalized["rating"].isna()
    normalized.loc[missing_rating, "rating"] = normalized.loc[
        missing_rating, "comment"
    ].map(rating_lookup)

    normalized = normalized[["comment", "rating", "label", "mat_hang"]]
    normalized = normalized[normalized["comment"].str.len() > 0]
    normalized = normalized[normalized["label"].isin(VALID_LABELS)]
    return normalized


def main():
    old_df = pd.read_csv(OLD_DATASET_PATH)
    new_df = pd.read_csv(NEW_DATASET_PATH)

    OLD_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    old_df.to_csv(BACKUP_PATH, index=False, encoding="utf-8-sig")

    new_clean = normalize_new_dataset(new_df)
    rating_lookup = new_clean.drop_duplicates("comment").set_index("comment")["rating"]
    old_clean = normalize_old_dataset(old_df, rating_lookup)

    old_comments = set(old_clean["comment"])
    rows_to_add = new_clean[~new_clean["comment"].isin(old_comments)]
    rows_to_add = rows_to_add[["comment", "rating", "label", "mat_hang"]]

    combined = pd.concat([old_clean, rows_to_add], ignore_index=True)
    combined = combined.drop_duplicates(subset=["comment"], keep="first")
    combined.to_csv(OLD_DATASET_PATH, index=False, encoding="utf-8-sig")

    print(f"Backup: {BACKUP_PATH}")
    print(f"Old rows: {len(old_clean)}")
    print(f"New valid unique rows: {len(new_clean)}")
    print(f"Added rows: {len(rows_to_add)}")
    print(f"Final rows: {len(combined)}")
    print(f"Columns: {list(combined.columns)}")
    print("\nLabel counts:")
    print(combined["label"].value_counts().to_string())
    print(f"\nRating missing: {combined['rating'].isna().sum()}")
    print("\nRating counts:")
    print(combined["rating"].value_counts(dropna=False).sort_index().to_string())


if __name__ == "__main__":
    main()
