from pathlib import Path
import pandas as pd


# ============================================================
# 大众点评用户画像项目
# 第一阶段：原始数据读取与质量审计
# ============================================================

# 项目根目录：D:\Dianping_User_Profile
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_csv_with_fallback(file_path: Path) -> tuple[pd.DataFrame, str]:
    """
    自动尝试常见中文 CSV 编码。
    成功后返回：
    1. DataFrame
    2. 实际成功使用的编码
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
            print(f"\n✓ 成功读取文件")
            print(f"✓ 文件编码：{encoding}")
            return df, encoding

        except UnicodeDecodeError as error:
            last_error = error
            print(f"× {encoding} 编码读取失败，继续尝试下一种编码……")

        except Exception as error:
            last_error = error
            print(f"× 使用 {encoding} 时出现错误：{error}")

    raise RuntimeError(
        "无法读取 CSV 文件，请检查文件编码、分隔符或文件是否损坏。\n"
        f"最后一次错误：{last_error}"
    )


def build_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    为每一个字段生成质量统计表。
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

    report = pd.DataFrame(report_rows)

    return report.sort_values(
        by="缺失率(%)",
        ascending=False
    )


def main():
    print("=" * 72)
    print("大众点评餐厅评论数据：原始数据审计")
    print("=" * 72)

    csv_files = list(RAW_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"\n未在下面目录找到 CSV 文件：\n{RAW_DIR}\n\n"
            "请确认已经把 大众点评评论数据.csv 放入：\n"
            "D:\\Dianping_User_Profile\\data\\raw\\"
        )

    # 默认读取 raw 文件夹中的第一个 CSV
    raw_file = csv_files[0]

    print(f"\n当前读取文件：{raw_file.name}")
    print(f"完整路径：{raw_file}")

    df, used_encoding = read_csv_with_fallback(raw_file)

    # 清理字段名前后的空格，避免后续引用列名报错
    df.columns = [str(column).strip() for column in df.columns]

    print("\n" + "=" * 72)
    print("数据规模")
    print("=" * 72)
    print(f"总行数：{df.shape[0]:,}")
    print(f"总列数：{df.shape[1]}")

    print("\n" + "=" * 72)
    print("字段名称")
    print("=" * 72)
    for index, column in enumerate(df.columns, start=1):
        print(f"{index}. {column}")

    print("\n" + "=" * 72)
    print("前 5 行数据预览")
    print("=" * 72)
    print(df.head().to_string())

    print("\n" + "=" * 72)
    print("重复记录统计")
    print("=" * 72)
    print(f"完全重复的行数：{df.duplicated().sum():,}")

    quality_report = build_quality_report(df)

    quality_report_path = OUTPUT_DIR / "data_quality_report.csv"
    quality_report.to_csv(
        quality_report_path,
        index=False,
        encoding="utf-8-sig"
    )

    preview_path = OUTPUT_DIR / "raw_data_preview_50rows.csv"
    df.head(50).to_csv(
        preview_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary_path = OUTPUT_DIR / "data_audit_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("大众点评餐厅评论数据：原始数据审计报告\n")
        file.write("=" * 72 + "\n")
        file.write(f"原始文件名：{raw_file.name}\n")
        file.write(f"读取编码：{used_encoding}\n")
        file.write(f"总行数：{df.shape[0]:,}\n")
        file.write(f"总列数：{df.shape[1]}\n")
        file.write(f"完全重复行数：{df.duplicated().sum():,}\n\n")

        file.write("字段名称：\n")
        for index, column in enumerate(df.columns, start=1):
            file.write(f"{index}. {column}\n")

        file.write("\n字段质量报告：\n")
        file.write(quality_report.to_string(index=False))

    print("\n" + "=" * 72)
    print("✓ 数据审计完成")
    print("=" * 72)
    print(f"字段质量报告：{quality_report_path}")
    print(f"前 50 行预览：{preview_path}")
    print(f"文本摘要报告：{summary_path}")


if __name__ == "__main__":
    main()