from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


# ============================================================
# 大众点评用户画像项目
# 第二阶段：数据清洗与标准化
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "dianping_reviews.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def read_csv_with_fallback(file_path: Path) -> tuple[pd.DataFrame, str]:
    """
    自动尝试常见的中文 CSV 编码。
    """
    encoding_candidates = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "gbk",
        "gb2312",
    ]

    last_error = None

    for encoding in encoding_candidates:
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False
            )
            print(f"✓ 成功读取原始数据，编码：{encoding}")
            return df, encoding

        except UnicodeDecodeError as error:
            last_error = error
            print(f"× {encoding} 读取失败，尝试下一种编码……")

        except Exception as error:
            last_error = error
            print(f"× 使用 {encoding} 时出错：{error}")

    raise RuntimeError(
        f"无法读取文件：{file_path}\n"
        f"最后一次报错：{last_error}"
    )


def clean_text(value) -> str:
    """
    清洗评论文本：
    1. 统一全角/半角字符；
    2. 删除网址；
    3. 删除换行和多余空格；
    4. 保留中文、标点、感叹号、问号、表情等表达信息。

    注意：
    此阶段不删除 emoji 和标点，因为后续要提取
    “语气词、表情符号、情绪表达强度”等用户画像特征。
    """
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_short_text(value) -> str:
    """
    用于商户名称、用户名、喜欢的菜等短文本字段。
    """
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def to_numeric_safe(series: pd.Series) -> pd.Series:
    """
    将“空”“暂无”“人均155元”等混合字段安全转换为数值。

    示例：
    空        → NaN
    155元     → 155
    人均：88  → 88
    3.5      → 3.5
    """
    text_series = series.astype("string").str.strip()

    missing_tokens = {
        "",
        "空",
        "暂无",
        "无",
        "nan",
        "None",
        "NULL",
        "null",
        "-",
        "--",
    }

    text_series = text_series.replace(list(missing_tokens), pd.NA)
    text_series = text_series.str.replace(",", "", regex=False)

    extracted_number = text_series.str.extract(
        r"(-?\d+(?:\.\d+)?)",
        expand=False
    )

    return pd.to_numeric(extracted_number, errors="coerce")


def extract_date_features(time_series: pd.Series) -> pd.DataFrame:
    """
    从 Time 字段中提取时间特征。

    规则：
    - 若时间文本本身包含年份，例如 2017年10月23日，
      则生成完整日期、年份、月份、日期。
    - 若仅为“10月23日”，不虚构年份，
      只提取月份和日期。
    """
    raw_time = time_series.astype("string").fillna("").str.strip()

    normalized_time = (
        raw_time
        .str.replace("年", "-", regex=False)
        .str.replace("月", "-", regex=False)
        .str.replace("日", "", regex=False)
        .str.replace("/", "-", regex=False)
        .str.replace(".", "-", regex=False)
    )

    has_year = raw_time.str.contains(
        r"(?:19|20)\d{2}",
        regex=True,
        na=False
    )

    date_candidate = normalized_time.where(has_year, pd.NA)
    full_date = pd.to_datetime(date_candidate, errors="coerce")

    month_from_chinese = pd.to_numeric(
        raw_time.str.extract(r"(\d{1,2})月", expand=False),
        errors="coerce"
    )

    day_from_chinese = pd.to_numeric(
        raw_time.str.extract(r"月(\d{1,2})日", expand=False),
        errors="coerce"
    )

    review_year = full_date.dt.year.astype("Int64")

    review_month = (
        full_date.dt.month
        .fillna(month_from_chinese)
        .astype("Int64")
    )

    review_day = (
        full_date.dt.day
        .fillna(day_from_chinese)
        .astype("Int64")
    )

    review_date = full_date.dt.strftime("%Y-%m-%d")

    return pd.DataFrame({
        "review_time_raw": raw_time,
        "review_date": review_date,
        "review_year": review_year,
        "review_month": review_month,
        "review_day": review_day,
        "has_complete_date": full_date.notna().astype(int),
    })


def build_field_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    输出清洗后数据字段质量报告。
    """
    report_rows = []

    for column in df.columns:
        non_null_count = int(df[column].notna().sum())
        missing_count = int(df[column].isna().sum())
        missing_rate = round(df[column].isna().mean() * 100, 2)
        unique_count = int(df[column].nunique(dropna=True))

        non_null_values = df[column].dropna()

        if len(non_null_values) > 0:
            example_value = str(non_null_values.iloc[0])[:100]
        else:
            example_value = ""

        report_rows.append({
            "字段名": column,
            "数据类型": str(df[column].dtype),
            "非空数量": non_null_count,
            "缺失数量": missing_count,
            "缺失率(%)": missing_rate,
            "唯一值数量": unique_count,
            "示例值": example_value,
        })

    return pd.DataFrame(report_rows)


def main():
    print("=" * 76)
    print("大众点评用户画像项目：第二阶段 数据清洗与标准化")
    print("=" * 76)

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"未找到原始数据文件：\n{RAW_FILE}\n\n"
            "请确认文件名称为 dianping_reviews.csv，"
            "并已放入 data/raw 文件夹。"
        )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------
    df, encoding = read_csv_with_fallback(RAW_FILE)

    raw_row_count = len(df)

    # 统一列名中的多余空格
    df.columns = [
        re.sub(r"\s+", " ", str(column).strip())
        for column in df.columns
    ]

    # --------------------------------------------------------
    # 2. 标准化字段名称
    # --------------------------------------------------------
    rename_map = {
        "Review_ID": "review_id",
        "Merchant": "merchant",
        "Rating": "rating",
        "Score_taste": "score_taste",
        "Score_environment": "score_environment",
        "Score_service": "score_service",
        "Price_per_person": "price_per_person",
        "Time": "time",
        "Num_thumbs_up": "num_thumbs_up",
        "Num_ response": "num_response",
        "Content_review": "content_review",
        "Reviewer": "reviewer",
        "Reviewer_value": "reviewer_value",
        "Reviewer_rank": "reviewer_rank",
        "Favorite_foods": "favorite_foods",
    }

    missing_columns = [
        source_column
        for source_column in rename_map
        if source_column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            "以下字段未在原始数据中找到：\n"
            f"{missing_columns}\n\n"
            f"当前字段为：\n{df.columns.tolist()}"
        )

    df = df.rename(columns=rename_map)

    # --------------------------------------------------------
    # 3. 删除重复数据
    # --------------------------------------------------------
    exact_duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # 同一个 Review_ID 只保留首次出现的记录
    duplicate_review_id_mask = (
        df["review_id"].notna()
        & df["review_id"].duplicated(keep="first")
    )

    duplicate_review_id_count = int(duplicate_review_id_mask.sum())
    df = df.loc[~duplicate_review_id_mask].copy()

    # --------------------------------------------------------
    # 4. 清洗短文本字段
    # --------------------------------------------------------
    df["merchant"] = df["merchant"].map(clean_short_text)
    df["reviewer"] = df["reviewer"].map(clean_short_text)
    df["favorite_foods_clean"] = df["favorite_foods"].map(clean_short_text)

    # --------------------------------------------------------
    # 5. 清洗评论文本
    # --------------------------------------------------------
    df["content_clean"] = df["content_review"].map(clean_text)

    # 原始评论不覆盖，保留 content_review 方便回溯
    df["text_char_count"] = df["content_clean"].str.len()

    # --------------------------------------------------------
    # 6. 数值字段转换
    # --------------------------------------------------------
    numeric_columns = [
        "rating",
        "score_taste",
        "score_environment",
        "score_service",
        "price_per_person",
        "num_thumbs_up",
        "num_response",
        "reviewer_value",
        "reviewer_rank",
    ]

    for column in numeric_columns:
        df[column] = to_numeric_safe(df[column])

    # --------------------------------------------------------
    # 7. 处理异常数值
    # --------------------------------------------------------
    invalid_value_counts = {}

    score_ranges = {
        "rating": (1, 5),
        "score_taste": (0, 5),
        "score_environment": (0, 5),
        "score_service": (0, 5),
    }

    for column, (minimum, maximum) in score_ranges.items():
        invalid_mask = (
            df[column].notna()
            & ~df[column].between(minimum, maximum)
        )

        invalid_value_counts[column] = int(invalid_mask.sum())
        df.loc[invalid_mask, column] = np.nan

    # 点赞数、回复数、价格不应为负数
    for column in [
        "price_per_person",
        "num_thumbs_up",
        "num_response",
    ]:
        negative_mask = df[column].notna() & (df[column] < 0)

        invalid_value_counts[f"{column}_negative"] = int(
            negative_mask.sum()
        )

        df.loc[negative_mask, column] = np.nan

    # --------------------------------------------------------
    # 8. 时间字段处理
    # --------------------------------------------------------
    date_features = extract_date_features(df["time"])

    for column in date_features.columns:
        df[column] = date_features[column]

    # 原始 Time 字段移除，统一保留 review_time_raw
    df = df.drop(columns=["time"])

    # --------------------------------------------------------
    # 9. 删除无法用于用户画像的无效记录
    # --------------------------------------------------------
    placeholder_reviewers = {
        "",
        "匿名",
        "匿名用户",
        "未知",
        "none",
        "null",
        "nan",
    }

    invalid_reviewer_mask = (
        df["reviewer"].str.strip().str.lower()
        .isin(placeholder_reviewers)
    )

    invalid_merchant_mask = df["merchant"].str.strip().eq("")
    invalid_content_mask = df["content_clean"].str.strip().eq("")

    invalid_reviewer_count = int(invalid_reviewer_mask.sum())
    invalid_merchant_count = int(invalid_merchant_mask.sum())
    invalid_content_count = int(invalid_content_mask.sum())

    valid_record_mask = ~(
        invalid_reviewer_mask
        | invalid_merchant_mask
        | invalid_content_mask
    )

    dropped_invalid_record_count = int((~valid_record_mask).sum())
    df = df.loc[valid_record_mask].copy()

    # --------------------------------------------------------
    # 10. 衍生基础字段
    # --------------------------------------------------------
    df["has_favorite_foods"] = (
        df["favorite_foods_clean"].str.strip().ne("")
    ).astype(int)

    df["has_rating"] = df["rating"].notna().astype(int)
    df["has_price"] = df["price_per_person"].notna().astype(int)

    # 调整字段顺序，方便之后看数据
    ordered_columns = [
        "review_id",
        "reviewer",
        "merchant",
        "rating",
        "score_taste",
        "score_environment",
        "score_service",
        "price_per_person",
        "num_thumbs_up",
        "num_response",
        "reviewer_value",
        "reviewer_rank",
        "review_time_raw",
        "review_date",
        "review_year",
        "review_month",
        "review_day",
        "has_complete_date",
        "content_review",
        "content_clean",
        "text_char_count",
        "favorite_foods",
        "favorite_foods_clean",
        "has_favorite_foods",
        "has_rating",
        "has_price",
    ]

    df = df[ordered_columns]

    # --------------------------------------------------------
    # 11. 保存清洗后的评论级数据
    # --------------------------------------------------------
    cleaned_file = PROCESSED_DIR / "cleaned_reviews.csv"

    df.to_csv(
        cleaned_file,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 12. 输出清洗统计信息
    # --------------------------------------------------------
    stats = pd.DataFrame([
        {"指标": "原始记录数", "数值": raw_row_count},
        {"指标": "删除完全重复记录数", "数值": exact_duplicate_count},
        {"指标": "删除重复Review_ID记录数", "数值": duplicate_review_id_count},
        {"指标": "用户名为空或匿名的记录数", "数值": invalid_reviewer_count},
        {"指标": "商户名称为空的记录数", "数值": invalid_merchant_count},
        {"指标": "评论文本为空的记录数", "数值": invalid_content_count},
        {"指标": "删除无效记录总数", "数值": dropped_invalid_record_count},
        {"指标": "清洗后记录数", "数值": len(df)},
        {"指标": "清洗后用户数", "数值": df["reviewer"].nunique()},
        {"指标": "清洗后商户数", "数值": df["merchant"].nunique()},
        {"指标": "存在完整日期的记录数", "数值": int(df["has_complete_date"].sum())},
        {"指标": "含喜欢菜品字段的记录数", "数值": int(df["has_favorite_foods"].sum())},
        {"指标": "存在整体评分的记录数", "数值": int(df["has_rating"].sum())},
        {"指标": "存在人均消费的记录数", "数值": int(df["has_price"].sum())},
    ])

    for key, value in invalid_value_counts.items():
        stats.loc[len(stats)] = {
            "指标": f"异常值置空数量：{key}",
            "数值": value,
        }

    stats_file = TABLE_DIR / "data_cleaning_statistics.csv"
    stats.to_csv(
        stats_file,
        index=False,
        encoding="utf-8-sig"
    )

    quality_report = build_field_quality_report(df)

    quality_file = TABLE_DIR / "cleaned_data_quality_report.csv"
    quality_report.to_csv(
        quality_file,
        index=False,
        encoding="utf-8-sig"
    )

    preview_file = TABLE_DIR / "cleaned_data_preview_50rows.csv"
    df.head(50).to_csv(
        preview_file,
        index=False,
        encoding="utf-8-sig"
    )

    text_report_file = TABLE_DIR / "data_cleaning_report.txt"

    with open(text_report_file, "w", encoding="utf-8") as file:
        file.write("大众点评餐厅评论数据：第二阶段清洗报告\n")
        file.write("=" * 76 + "\n")
        file.write(f"原始数据编码：{encoding}\n")
        file.write(f"原始记录数：{raw_row_count:,}\n")
        file.write(f"删除完全重复记录数：{exact_duplicate_count:,}\n")
        file.write(f"删除重复Review_ID记录数：{duplicate_review_id_count:,}\n")
        file.write(f"删除无效记录总数：{dropped_invalid_record_count:,}\n")
        file.write(f"清洗后记录数：{len(df):,}\n")
        file.write(f"清洗后用户数：{df['reviewer'].nunique():,}\n")
        file.write(f"清洗后商户数：{df['merchant'].nunique():,}\n")
        file.write("\n异常值处理：\n")

        for key, value in invalid_value_counts.items():
            file.write(f"- {key}: {value:,}\n")

        file.write("\n清洗后字段质量报告：\n")
        file.write(quality_report.to_string(index=False))

    # --------------------------------------------------------
    # 13. 终端摘要
    # --------------------------------------------------------
    print("\n" + "=" * 76)
    print("✓ 数据清洗完成")
    print("=" * 76)
    print(f"原始记录数：{raw_row_count:,}")
    print(f"删除完全重复记录：{exact_duplicate_count:,}")
    print(f"删除重复 Review_ID：{duplicate_review_id_count:,}")
    print(f"删除无效记录：{dropped_invalid_record_count:,}")
    print(f"清洗后记录数：{len(df):,}")
    print(f"清洗后用户数：{df['reviewer'].nunique():,}")
    print(f"清洗后商户数：{df['merchant'].nunique():,}")
    print(f"含完整年份日期的记录数：{int(df['has_complete_date'].sum()):,}")

    print("\n生成文件：")
    print(f"1. 清洗后评论数据：{cleaned_file}")
    print(f"2. 清洗统计表：{stats_file}")
    print(f"3. 清洗后字段报告：{quality_file}")
    print(f"4. 清洗后数据预览：{preview_file}")
    print(f"5. 清洗说明报告：{text_report_file}")


if __name__ == "__main__":
    main()