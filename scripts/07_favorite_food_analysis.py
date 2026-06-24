from pathlib import Path
from collections import Counter
import re
import unicodedata

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from tqdm import tqdm
from wordcloud import WordCloud


# ============================================================
# 大众点评用户画像项目
# 第七阶段：Favorite_foods 菜品偏好分析
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_REVIEWS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_reviews.csv"
)

LABELED_USERS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustered_users_k4_labeled.csv"
)

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
WORDCLOUD_DIR = PROJECT_ROOT / "outputs" / "wordclouds"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

for directory in [
    TABLE_DIR,
    FIGURE_DIR,
    WORDCLOUD_DIR,
    PROCESSED_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 用于过滤明显无意义的 Favorite_foods 内容
# ------------------------------------------------------------

INVALID_FOOD_TOKENS = {
    "",
    "空",
    "无",
    "暂无",
    "没有",
    "nan",
    "none",
    "null",
    "菜品",
    "推荐",
    "喜欢",
    "好吃",
    "一般",
    "全部",
    "其他",
}


def configure_chinese_font() -> str | None:
    """
    自动设置 Windows 常见中文字体。
    返回可用于 WordCloud 的字体路径。
    """
    font_candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyh.ttf"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    ]

    for font_path in font_candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))

            font_name = font_manager.FontProperties(
                fname=str(font_path)
            ).get_name()

            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False

            print(f"✓ 图表中文字体：{font_name}")
            return str(font_path)

    print("！未检测到中文字体，图表和词云可能出现中文乱码。")
    return None


def normalize_text(value) -> str:
    """
    标准化 Favorite_foods 中的文本。
    """
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def split_favorite_foods(value) -> list[str]:
    """
    将 Favorite_foods 字段拆分为菜品列表。

    兼容常见分隔格式：
    - 顿号：烧鹅、虾饺、叉烧
    - 逗号：烧鹅，虾饺，叉烧
    - 空格：烧鹅 虾饺 叉烧
    - 分号、斜杠、竖线等
    """
    text = normalize_text(value)

    if not text:
        return []

    # 统一常见分隔符
    text = re.sub(
        r"[、,，;；/／|｜·•]+",
        "|",
        text,
    )

    # 连续空格也视作可能的菜品分隔符
    text = re.sub(r"\s+", "|", text)

    raw_tokens = text.split("|")

    dish_list = []

    for token in raw_tokens:
        dish = token.strip()

        # 去除前后无意义符号
        dish = re.sub(r"^[^\u4e00-\u9fffA-Za-z0-9]+", "", dish)
        dish = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+$", "", dish)

        # 去除多余空格
        dish = re.sub(r"\s+", "", dish)

        if not dish:
            continue

        if dish.lower() in INVALID_FOOD_TOKENS:
            continue

        # 菜名过短通常没有分析价值，例如“菜”“鱼”
        if len(dish) < 2:
            continue

        # 过滤明显异常长文本，避免把整段评论误解析为菜品
        if len(dish) > 30:
            continue

        # 至少包含中文、英文或数字之一
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", dish):
            continue

        dish_list.append(dish)

    return dish_list


def counter_to_dataframe(
    counter: Counter,
    top_n: int | None = None,
) -> pd.DataFrame:
    """
    将 Counter 转换为 DataFrame。
    """
    items = counter.most_common(top_n)

    return pd.DataFrame(
        items,
        columns=["菜品名称", "提及次数"],
    )


def save_top_food_bar_chart(
    food_df: pd.DataFrame,
    title: str,
    output_file: Path,
    top_n: int = 15,
):
    """
    保存 Top 菜品横向柱状图。
    """
    plot_df = food_df.head(top_n).sort_values(
        by="提及次数",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_df["菜品名称"],
        plot_df["提及次数"],
    )

    plt.xlabel("提及次数")
    plt.ylabel("菜品名称")
    plt.title(title)

    for index, row in enumerate(plot_df.itertuples()):
        plt.text(
            row.提及次数,
            index,
            f" {int(row.提及次数)}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_wordcloud(
    counter: Counter,
    title: str,
    output_file: Path,
    font_path: str | None,
):
    """
    根据菜品频次生成中文词云。
    """
    if not counter:
        print(f"！{title} 没有可生成词云的数据。")
        return

    wordcloud_kwargs = {
        "width": 1600,
        "height": 900,
        "background_color": "white",
        "max_words": 120,
        "collocations": False,
    }

    if font_path:
        wordcloud_kwargs["font_path"] = font_path

    wordcloud = WordCloud(
        **wordcloud_kwargs
    ).generate_from_frequencies(counter)

    plt.figure(figsize=(12, 7))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(title, fontsize=18)
    plt.tight_layout(pad=0)

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def main():
    chinese_font_path = configure_chinese_font()

    print("=" * 82)
    print("大众点评用户画像项目：第七阶段 Favorite_foods 菜品偏好分析")
    print("=" * 82)

    required_files = [
        CLEANED_REVIEWS_FILE,
        LABELED_USERS_FILE,
    ]

    missing_files = [
        str(file_path)
        for file_path in required_files
        if not file_path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "以下必要文件不存在：\n"
            + "\n".join(missing_files)
            + "\n\n请确认已完成第二、六阶段。"
        )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------
    print("\n正在读取清洗后评论数据……")

    reviews_df = pd.read_csv(
        CLEANED_REVIEWS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    labeled_users_df = pd.read_csv(
        LABELED_USERS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    print(f"清洗后评论数量：{len(reviews_df):,}")
    print(f"已聚类稳定用户数量：{len(labeled_users_df):,}")

    # --------------------------------------------------------
    # 2. 将用户聚类标签合并回评论级数据
    # --------------------------------------------------------
    cluster_columns = [
        "reviewer",
        "cluster",
        "cluster_profile_name",
        "cluster_display_name",
    ]

    user_cluster_map = labeled_users_df[
        cluster_columns
    ].drop_duplicates(subset=["reviewer"])

    reviews_with_cluster = reviews_df.merge(
        user_cluster_map,
        on="reviewer",
        how="left",
    )

    reviews_with_cluster["is_cluster_user"] = (
        reviews_with_cluster["cluster"].notna()
    ).astype(int)

    # --------------------------------------------------------
    # 3. 提取每条评论中的喜欢菜品
    # --------------------------------------------------------
    print("\n开始解析 Favorite_foods 菜品字段……")

    favorite_food_series = (
        reviews_with_cluster["favorite_foods_clean"]
        .fillna("")
        .astype(str)
    )

    parsed_food_lists = []

    for value in tqdm(
        favorite_food_series,
        total=len(favorite_food_series),
        desc="菜品字段解析",
    ):
        parsed_food_lists.append(
            split_favorite_foods(value)
        )

    reviews_with_cluster["favorite_food_list"] = parsed_food_lists
    reviews_with_cluster["favorite_food_count"] = (
        reviews_with_cluster["favorite_food_list"]
        .map(len)
    )

    # --------------------------------------------------------
    # 4. 展开为“每个菜品一行”的明细表
    # --------------------------------------------------------
    food_records = []

    for row in reviews_with_cluster[
        [
            "review_id",
            "reviewer",
            "merchant",
            "cluster",
            "cluster_profile_name",
            "cluster_display_name",
            "favorite_food_list",
        ]
    ].itertuples(index=False):

        for food in row.favorite_food_list:
            food_records.append({
                "review_id": row.review_id,
                "reviewer": row.reviewer,
                "merchant": row.merchant,
                "cluster": row.cluster,
                "cluster_profile_name": row.cluster_profile_name,
                "cluster_display_name": row.cluster_display_name,
                "favorite_food": food,
            })

    food_detail_df = pd.DataFrame(food_records)

    if food_detail_df.empty:
        raise RuntimeError(
            "没有成功解析出任何菜品数据。"
            "请检查 Favorite_foods_clean 字段格式。"
        )

    food_detail_file = (
        PROCESSED_DIR
        / "favorite_food_detail_records.csv"
    )

    food_detail_df.to_csv(
        food_detail_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 5. 总体菜品偏好统计
    # --------------------------------------------------------
    overall_counter = Counter(
        food_detail_df["favorite_food"].tolist()
    )

    overall_food_df = counter_to_dataframe(
        overall_counter
    )

    overall_food_file = (
        TABLE_DIR
        / "favorite_food_overall_frequency.csv"
    )

    overall_food_df.to_csv(
        overall_food_file,
        index=False,
        encoding="utf-8-sig",
    )

    save_top_food_bar_chart(
        food_df=overall_food_df,
        title="总体用户最喜欢菜品 Top15",
        output_file=(
            FIGURE_DIR
            / "favorite_food_overall_top15.png"
        ),
        top_n=15,
    )

    save_wordcloud(
        counter=overall_counter,
        title="总体用户喜欢菜品词云",
        output_file=(
            WORDCLOUD_DIR
            / "favorite_food_overall_wordcloud.png"
        ),
        font_path=chinese_font_path,
    )

    # --------------------------------------------------------
    # 6. 分群体菜品偏好统计
    # 只分析已进入 K-Means 的稳定用户
    # --------------------------------------------------------
    clustered_food_df = food_detail_df.loc[
        food_detail_df["cluster"].notna()
    ].copy()

    clustered_food_df["cluster"] = (
        clustered_food_df["cluster"].astype(int)
    )

    cluster_food_summary_list = []
    cluster_statistics_rows = []

    print("\n正在统计不同用户群体的菜品偏好……")

    for cluster_id in sorted(
        clustered_food_df["cluster"].unique()
    ):
        group_df = clustered_food_df.loc[
            clustered_food_df["cluster"] == cluster_id
        ].copy()

        profile_name = group_df[
            "cluster_profile_name"
        ].iloc[0]

        group_counter = Counter(
            group_df["favorite_food"].tolist()
        )

        group_food_df = counter_to_dataframe(
            group_counter
        )

        group_food_df.insert(
            0,
            "cluster",
            cluster_id,
        )

        group_food_df.insert(
            1,
            "群体名称",
            profile_name,
        )

        group_food_df["群体内提及占比(%)"] = (
            group_food_df["提及次数"]
            / group_food_df["提及次数"].sum()
            * 100
        ).round(4)

        cluster_food_summary_list.append(group_food_df)

        cluster_food_file = (
            TABLE_DIR
            / f"favorite_food_cluster_{cluster_id}_frequency.csv"
        )

        group_food_df.to_csv(
            cluster_food_file,
            index=False,
            encoding="utf-8-sig",
        )

        save_top_food_bar_chart(
            food_df=group_food_df,
            title=f"群体 {cluster_id}：{profile_name} 最喜欢菜品 Top15",
            output_file=(
                FIGURE_DIR
                / f"favorite_food_cluster_{cluster_id}_top15.png"
            ),
            top_n=15,
        )

        save_wordcloud(
            counter=group_counter,
            title=f"群体 {cluster_id}：{profile_name} 菜品词云",
            output_file=(
                WORDCLOUD_DIR
                / f"favorite_food_cluster_{cluster_id}_wordcloud.png"
            ),
            font_path=chinese_font_path,
        )

        cluster_statistics_rows.append({
            "cluster": cluster_id,
            "群体名称": profile_name,
            "菜品提及总次数": int(len(group_df)),
            "不同菜品数量": int(group_df["favorite_food"].nunique()),
            "Top1菜品": (
                group_food_df.iloc[0]["菜品名称"]
                if not group_food_df.empty else ""
            ),
            "Top1提及次数": (
                int(group_food_df.iloc[0]["提及次数"])
                if not group_food_df.empty else 0
            ),
        })

    cluster_food_summary_df = pd.concat(
        cluster_food_summary_list,
        ignore_index=True,
    )

    cluster_food_summary_file = (
        TABLE_DIR
        / "favorite_food_by_cluster_frequency.csv"
    )

    cluster_food_summary_df.to_csv(
        cluster_food_summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    cluster_statistics_df = pd.DataFrame(
        cluster_statistics_rows
    )

    cluster_statistics_file = (
        TABLE_DIR
        / "favorite_food_cluster_statistics.csv"
    )

    cluster_statistics_df.to_csv(
        cluster_statistics_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 7. 生成总体分析统计
    # --------------------------------------------------------
    review_with_food_count = int(
        (reviews_with_cluster["favorite_food_count"] > 0).sum()
    )

    food_statistics_df = pd.DataFrame([
        {
            "指标": "清洗后评论总数",
            "数值": len(reviews_with_cluster),
        },
        {
            "指标": "含喜欢菜品记录的评论数",
            "数值": review_with_food_count,
        },
        {
            "指标": "含喜欢菜品记录的评论占比(%)",
            "数值": round(
                review_with_food_count
                / len(reviews_with_cluster)
                * 100,
                2,
            ),
        },
        {
            "指标": "成功解析出的菜品总提及次数",
            "数值": len(food_detail_df),
        },
        {
            "指标": "不同菜品总数量",
            "数值": food_detail_df["favorite_food"].nunique(),
        },
        {
            "指标": "进入聚类用户产生的菜品提及次数",
            "数值": len(clustered_food_df),
        },
        {
            "指标": "总体 Top1 菜品",
            "数值": overall_food_df.iloc[0]["菜品名称"],
        },
        {
            "指标": "总体 Top1 菜品提及次数",
            "数值": int(overall_food_df.iloc[0]["提及次数"]),
        },
    ])

    statistics_file = (
        TABLE_DIR
        / "favorite_food_analysis_statistics.csv"
    )

    food_statistics_df.to_csv(
        statistics_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 8. 保存带菜品列表的评论数据
    # --------------------------------------------------------
    enriched_review_file = (
        PROCESSED_DIR
        / "reviews_with_cluster_and_favorite_foods.csv"
    )

    reviews_with_cluster.to_csv(
        enriched_review_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 9. 输出文字说明报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "favorite_food_analysis_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(
            "大众点评用户画像项目：Favorite_foods 菜品偏好分析报告\n"
        )
        file.write("=" * 82 + "\n")
        file.write(
            f"清洗后评论总数：{len(reviews_with_cluster):,}\n"
        )
        file.write(
            f"含喜欢菜品记录的评论数：{review_with_food_count:,}\n"
        )
        file.write(
            "含喜欢菜品记录的评论占比："
            f"{review_with_food_count / len(reviews_with_cluster) * 100:.2f}%\n"
        )
        file.write(
            f"成功解析菜品提及总次数：{len(food_detail_df):,}\n"
        )
        file.write(
            f"不同菜品数量："
            f"{food_detail_df['favorite_food'].nunique():,}\n\n"
        )

        file.write("总体 Top20 喜欢菜品：\n")
        file.write(
            overall_food_df.head(20).to_string(index=False)
        )

        file.write("\n\n各群体菜品偏好摘要：\n")
        file.write(
            cluster_statistics_df.to_string(index=False)
        )

        file.write("\n\n说明：\n")
        file.write(
            "菜品偏好依据用户在 Favorite_foods 字段中主动填写的菜品名称统计。"
            "由于该字段存在缺失，结果反映的是有菜品偏好记录用户的显性偏好，"
            "不代表所有用户完整的真实偏好。\n"
        )

    # --------------------------------------------------------
    # 10. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 82)
    print("✓ Favorite_foods 菜品偏好分析完成")
    print("=" * 82)

    print(f"含喜欢菜品记录的评论数：{review_with_food_count:,}")
    print(f"成功解析菜品总提及次数：{len(food_detail_df):,}")
    print(
        f"不同菜品数量："
        f"{food_detail_df['favorite_food'].nunique():,}"
    )

    print("\n总体 Top15 喜欢菜品：")
    print(
        overall_food_df.head(15).to_string(index=False)
    )

    print("\n各群体菜品偏好概要：")
    print(
        cluster_statistics_df.to_string(index=False)
    )

    print("\n最重要的生成文件：")
    print(f"1. 菜品明细记录：{food_detail_file}")
    print(f"2. 总体菜品频率表：{overall_food_file}")
    print(f"3. 各群体菜品频率表：{cluster_food_summary_file}")
    print(f"4. 群体菜品统计表：{cluster_statistics_file}")
    print(f"5. 菜品分析统计表：{statistics_file}")
    print(
        "6. 总体菜品词云："
        f"{WORDCLOUD_DIR / 'favorite_food_overall_wordcloud.png'}"
    )
    print(
        "7. 总体菜品 Top15 图："
        f"{FIGURE_DIR / 'favorite_food_overall_top15.png'}"
    )


if __name__ == "__main__":
    main()