from pathlib import Path
import re
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# 大众点评用户画像项目
# 第十阶段：商户属性偏好向量构建
#
# 对应任务要求：
# 从用户评价中提取用户对商户属性的偏好特征向量
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_REVIEWS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_reviews.csv"
)

ALL_USERS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "user_profile_features_all.csv"
)

LABELED_CLUSTER_USERS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustered_users_k4_labeled.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

for directory in [PROCESSED_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. 属性词典
#
# 四类商户属性：
# - 味道与菜品质量
# - 环境与氛围
# - 服务与到店流程
# - 价格与性价比
#
# 注意：
# 这些词典用于统计用户“表达中关注了什么”，
# 不用于判定用户真实身份属性。
# ============================================================

ATTRIBUTE_KEYWORDS = {
    "taste": [
        "味道", "口味", "好吃", "难吃", "入味", "鲜",
        "新鲜", "咸", "淡", "辣", "甜", "苦", "酸",
        "油腻", "口感", "食材", "出品", "菜品", "火候",
        "香", "嫩", "脆", "软", "腥", "分量", "摆盘",
        "招牌", "特色菜", "主菜", "点心", "烧鹅", "叉烧",
        "虾饺", "乳鸽", "猪手", "肠粉", "煲仔饭",
    ],
    "environment": [
        "环境", "装修", "氛围", "卫生", "干净", "脏",
        "嘈杂", "安静", "宽敞", "拥挤", "座位", "位置",
        "包间", "大厅", "灯光", "音乐", "拍照", "景观",
        "停车", "洗手间", "空调", "温度", "舒适", "舒服",
        "高档", "气派", "格调", "装修风格",
    ],
    "service": [
        "服务", "服务员", "态度", "热情", "冷淡", "礼貌",
        "上菜", "等位", "排队", "叫号", "等餐", "等了",
        "响应", "效率", "推荐菜", "收银", "买单", "结账",
        "团购", "预约", "预订", "接待", "经理", "催菜",
        "上菜慢", "服务差", "态度差", "态度好",
    ],
    "price_value": [
        "价格", "人均", "消费", "贵", "便宜", "实惠",
        "划算", "性价比", "值", "不值", "优惠", "折扣",
        "套餐", "团购", "代金券", "买单", "收费",
        "服务费", "低消", "分量", "价格高", "价格低",
        "花钱", "消费水平",
    ],
}

ATTRIBUTE_NAMES_CN = {
    "taste": "味道与菜品质量",
    "environment": "环境与氛围",
    "service": "服务与到店流程",
    "price_value": "价格与性价比",
}

ATTRIBUTE_SCORE_COLUMNS = {
    "taste": "score_taste",
    "environment": "score_environment",
    "service": "score_service",
}

ATTRIBUTE_SCORE_NAMES_CN = {
    "score_taste": "平均味道满意度",
    "score_environment": "平均环境满意度",
    "score_service": "平均服务满意度",
}

# 用户累计提及属性词不少于该数量时，
# 才为其分配明确的主导属性标签。
MIN_ATTRIBUTE_MENTION_COUNT = 3


def configure_chinese_font():
    """
    设置 Windows 中文字体，防止 matplotlib 中文乱码。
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
            return

    print("！未找到中文字体，图表可能显示乱码。")


def count_keyword_occurrences(
    text: str,
    keywords: list[str],
) -> int:
    """
    统计一条评论中某类属性词的出现次数。

    使用字符串出现次数而非 jieba 分词，
    是为了更稳定匹配“性价比”“服务态度”“上菜慢”等复合词。
    """
    if not isinstance(text, str):
        return 0

    return sum(text.count(keyword) for keyword in keywords)


def extract_attribute_mentions(text: str) -> dict:
    """
    提取单条评论的四类属性提及次数。
    """
    if not isinstance(text, str):
        text = ""

    text = text.strip()
    char_count = max(len(re.sub(r"\s+", "", text)), 1)

    result = {
        "review_char_count": char_count,
    }

    for attribute, keywords in ATTRIBUTE_KEYWORDS.items():
        mention_count = count_keyword_occurrences(
            text=text,
            keywords=keywords,
        )

        result[f"{attribute}_mention_count"] = mention_count

        # 每100字提及次数，减少长评论天然提词更多的影响
        result[f"{attribute}_mentions_per_100_chars"] = (
            mention_count / char_count * 100
        )

    total_mentions = sum(
        result[f"{attribute}_mention_count"]
        for attribute in ATTRIBUTE_KEYWORDS
    )

    result["total_attribute_mention_count"] = total_mentions

    for attribute in ATTRIBUTE_KEYWORDS:
        if total_mentions > 0:
            result[f"{attribute}_attention_share"] = (
                result[f"{attribute}_mention_count"]
                / total_mentions
            )
        else:
            result[f"{attribute}_attention_share"] = 0.0

    return result


def build_review_attribute_feature_df(
    text_series: pd.Series,
) -> pd.DataFrame:
    """
    对全部评论提取商户属性词关注特征。
    """
    records = []

    print("\n开始提取评论中的商户属性关注特征……")

    for text in tqdm(
        text_series.fillna("").astype(str),
        total=len(text_series),
        desc="商户属性词提取",
    ):
        records.append(
            extract_attribute_mentions(text)
        )

    return pd.DataFrame(
        records,
        index=text_series.index,
    )


def determine_dominant_attribute(row: pd.Series) -> str:
    """
    为用户生成主导商户属性关注标签。

    若累计属性词提及次数太少，则标记为“属性表达不明显”，
    避免把极少量文本偶然词语过度解释为稳定偏好。
    """
    total_mentions = row["total_attribute_mention_count"]

    if total_mentions < MIN_ATTRIBUTE_MENTION_COUNT:
        return "属性表达不明显"

    attribute_shares = {
        attribute: row[f"{attribute}_attention_share"]
        for attribute in ATTRIBUTE_KEYWORDS
    }

    dominant_attribute = max(
        attribute_shares,
        key=attribute_shares.get,
    )

    return ATTRIBUTE_NAMES_CN[dominant_attribute]


def determine_attribute_focus_pattern(row: pd.Series) -> str:
    """
    根据用户的属性关注向量生成兴趣模式标签。

    例如：
    - 味道与菜品质量关注
    - 环境与氛围关注
    - 服务与到店流程关注
    - 价格与性价比关注
    - 综合多属性关注
    """
    total_mentions = row["total_attribute_mention_count"]

    if total_mentions < MIN_ATTRIBUTE_MENTION_COUNT:
        return "属性表达不明显"

    shares = np.array([
        row[f"{attribute}_attention_share"]
        for attribute in ATTRIBUTE_KEYWORDS
    ])

    max_share = shares.max()
    second_share = np.sort(shares)[-2]

    dominant_attribute = list(ATTRIBUTE_KEYWORDS.keys())[
        int(np.argmax(shares))
    ]

    # 当最高关注度与第二高关注度接近时，
    # 说明用户更偏向综合评价，不强行归为单一属性。
    if max_share - second_share < 0.10:
        return "综合多属性关注"

    return f"{ATTRIBUTE_NAMES_CN[dominant_attribute]}关注"


def normalize_group_attribute_vector(
    group_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    构建群体级商户属性偏好向量。

    先求群体内各属性的平均每百字提及率，
    再归一化为四维关注比例。
    """
    rows = []

    for cluster_id, subset in group_df.groupby("cluster"):
        row = {
            "cluster": int(cluster_id),
            "cluster_profile_name": subset[
                "cluster_profile_name"
            ].iloc[0],
        }

        raw_attention_values = []

        for attribute in ATTRIBUTE_KEYWORDS:
            value = subset[
                f"avg_{attribute}_mentions_per_100_chars"
            ].mean()

            row[
                f"{attribute}_attention_per_100_chars"
            ] = value

            raw_attention_values.append(value)

        total_attention = sum(raw_attention_values)

        for attribute in ATTRIBUTE_KEYWORDS:
            raw_value = row[
                f"{attribute}_attention_per_100_chars"
            ]

            row[
                f"{attribute}_group_attention_share"
            ] = (
                raw_value / total_attention
                if total_attention > 0 else 0.0
            )

        rows.append(row)

    return pd.DataFrame(rows)


def save_group_preference_radar(
    group_vector_df: pd.DataFrame,
    output_file: Path,
):
    """
    绘制四类用户群体的商户属性偏好雷达图。
    """
    attributes = list(ATTRIBUTE_KEYWORDS.keys())

    labels = [
        ATTRIBUTE_NAMES_CN[attribute]
        for attribute in attributes
    ]

    angles = np.linspace(
        0,
        2 * np.pi,
        len(attributes),
        endpoint=False,
    ).tolist()

    angles += angles[:1]

    figure, axis = plt.subplots(
        figsize=(9, 9),
        subplot_kw={"polar": True},
    )

    for _, row in group_vector_df.iterrows():
        values = [
            row[f"{attribute}_group_attention_share"]
            for attribute in attributes
        ]

        values += values[:1]

        axis.plot(
            angles,
            values,
            linewidth=2,
            label=(
                f"群体 {int(row['cluster'])}："
                f"{row['cluster_profile_name']}"
            ),
        )

        axis.fill(
            angles,
            values,
            alpha=0.08,
        )

    axis.set_xticks(angles[:-1])
    axis.set_xticklabels(labels, fontsize=11)

    axis.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    axis.set_yticklabels(["0.1", "0.2", "0.3", "0.4", "0.5"])

    axis.set_title(
        "不同用户群体的商户属性关注偏好雷达图",
        pad=28,
    )

    axis.legend(
        loc="upper right",
        bbox_to_anchor=(1.45, 1.12),
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_group_preference_heatmap(
    group_vector_df: pd.DataFrame,
    output_file: Path,
):
    """
    绘制群体商户属性偏好热力图。
    """
    attributes = list(ATTRIBUTE_KEYWORDS.keys())

    matrix = group_vector_df[
        [
            f"{attribute}_group_attention_share"
            for attribute in attributes
        ]
    ].to_numpy()

    x_labels = [
        ATTRIBUTE_NAMES_CN[attribute]
        for attribute in attributes
    ]

    y_labels = [
        f"群体 {int(row['cluster'])}\n{row['cluster_profile_name']}"
        for _, row in group_vector_df.iterrows()
    ]

    plt.figure(figsize=(10, 5.5))

    image = plt.imshow(
        matrix,
        aspect="auto",
    )

    plt.colorbar(
        image,
        label="群体属性关注占比",
    )

    plt.xticks(
        ticks=np.arange(len(x_labels)),
        labels=x_labels,
        rotation=20,
        ha="right",
    )

    plt.yticks(
        ticks=np.arange(len(y_labels)),
        labels=y_labels,
    )

    plt.title("用户群体商户属性偏好差异热力图")

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            plt.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.3f}",
                ha="center",
                va="center",
                fontsize=10,
            )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_dominant_attribute_bar_chart(
    cluster_dominant_df: pd.DataFrame,
    output_file: Path,
):
    """
    绘制各群体内用户主导属性标签分布柱状图。
    """
    plot_df = cluster_dominant_df.copy()

    group_labels = [
        f"群体 {int(row['cluster'])}\n{row['cluster_profile_name']}"
        for _, row in plot_df.iterrows()
    ]

    attribute_columns = [
        "味道与菜品质量",
        "环境与氛围",
        "服务与到店流程",
        "价格与性价比",
        "综合多属性关注",
        "属性表达不明显",
    ]

    available_columns = [
        column
        for column in attribute_columns
        if column in plot_df.columns
    ]

    bottom = np.zeros(len(plot_df))

    plt.figure(figsize=(12, 6.5))

    for attribute_name in available_columns:
        values = plot_df[attribute_name].to_numpy()

        plt.bar(
            group_labels,
            values,
            bottom=bottom,
            label=attribute_name,
        )

        bottom += values

    plt.xlabel("用户群体")
    plt.ylabel("用户占比")
    plt.title("不同用户群体的主导商户属性关注分布")
    plt.legend(
        title="主导关注属性",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def main():
    configure_chinese_font()

    print("=" * 84)
    print("大众点评用户画像项目：第十阶段 商户属性偏好向量构建")
    print("=" * 84)

    required_files = [
        CLEANED_REVIEWS_FILE,
        ALL_USERS_FILE,
        LABELED_CLUSTER_USERS_FILE,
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
            + "\n\n请确认已完成第二、三、六阶段。"
        )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------
    print("\n正在读取清洗后评论与用户画像数据……")

    reviews_df = pd.read_csv(
        CLEANED_REVIEWS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    all_users_df = pd.read_csv(
        ALL_USERS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    labeled_cluster_users_df = pd.read_csv(
        LABELED_CLUSTER_USERS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    print(f"评论数量：{len(reviews_df):,}")
    print(f"全部用户数量：{len(all_users_df):,}")
    print(f"已聚类用户数量：{len(labeled_cluster_users_df):,}")

    # --------------------------------------------------------
    # 2. 提取评论级商户属性关注特征
    # --------------------------------------------------------
    review_attribute_features = build_review_attribute_feature_df(
        reviews_df["content_clean"]
    )

    reviews_with_attributes = pd.concat(
        [reviews_df, review_attribute_features],
        axis=1,
    )

    review_attribute_file = (
        PROCESSED_DIR
        / "reviews_with_merchant_attribute_features.csv"
    )

    reviews_with_attributes.to_csv(
        review_attribute_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 3. 聚合为用户级商户属性偏好向量
    # --------------------------------------------------------
    print("\n正在构建用户级商户属性偏好向量……")

    aggregation_dict = {
        "review_id": "count",
        "total_attribute_mention_count": "sum",
    }

    for attribute in ATTRIBUTE_KEYWORDS:
        aggregation_dict[
            f"{attribute}_mention_count"
        ] = "sum"

        aggregation_dict[
            f"{attribute}_mentions_per_100_chars"
        ] = "mean"

        aggregation_dict[
            f"{attribute}_attention_share"
        ] = "mean"

    for score_column in ATTRIBUTE_SCORE_COLUMNS.values():
        aggregation_dict[score_column] = "mean"

    user_attribute_df = (
        reviews_with_attributes
        .groupby("reviewer")
        .agg(aggregation_dict)
        .reset_index()
    )

    user_attribute_df = user_attribute_df.rename(
        columns={
            "review_id": "attribute_feature_review_count",
            "total_attribute_mention_count": (
                "total_attribute_mention_count"
            ),
        }
    )

    # 用户层级重新计算关注份额，
    # 不直接使用评论级平均份额，避免短评论权重过大。
    total_mentions = user_attribute_df[
        "total_attribute_mention_count"
    ].replace(0, np.nan)

    for attribute in ATTRIBUTE_KEYWORDS:
        user_attribute_df[
            f"{attribute}_attention_share"
        ] = (
            user_attribute_df[
                f"{attribute}_mention_count"
            ]
            / total_mentions
        ).fillna(0.0)

        user_attribute_df = user_attribute_df.rename(
            columns={
                f"{attribute}_mentions_per_100_chars": (
                    f"avg_{attribute}_mentions_per_100_chars"
                )
            }
        )

    # 商户属性满意度向量
    user_attribute_df = user_attribute_df.rename(
        columns={
            "score_taste": "avg_taste_satisfaction",
            "score_environment": "avg_environment_satisfaction",
            "score_service": "avg_service_satisfaction",
        }
    )

    # 用户主导属性和关注模式标签
    user_attribute_df["dominant_merchant_attribute"] = (
        user_attribute_df.apply(
            determine_dominant_attribute,
            axis=1,
        )
    )

    user_attribute_df["merchant_attribute_focus_pattern"] = (
        user_attribute_df.apply(
            determine_attribute_focus_pattern,
            axis=1,
        )
    )

    # 主导属性的最大关注份额
    attention_share_columns = [
        f"{attribute}_attention_share"
        for attribute in ATTRIBUTE_KEYWORDS
    ]

    user_attribute_df["dominant_attribute_attention_share"] = (
        user_attribute_df[attention_share_columns]
        .max(axis=1)
    )

    # 属性词覆盖率：有属性词的评论次数 / 总评论数
    reviews_with_any_attribute = (
        reviews_with_attributes[
            "total_attribute_mention_count"
        ] > 0
    ).astype(int)

    attribute_coverage_df = (
        pd.DataFrame({
            "reviewer": reviews_with_attributes["reviewer"],
            "has_any_attribute_mention": (
                reviews_with_any_attribute
            ),
        })
        .groupby("reviewer")
        .agg(
            attribute_mention_review_ratio=(
                "has_any_attribute_mention",
                "mean",
            )
        )
        .reset_index()
    )

    user_attribute_df = user_attribute_df.merge(
        attribute_coverage_df,
        on="reviewer",
        how="left",
    )

    # --------------------------------------------------------
    # 4. 与已有全部用户画像表合并
    # --------------------------------------------------------
    all_users_with_attribute_df = all_users_df.merge(
        user_attribute_df,
        on="reviewer",
        how="left",
    )

    all_users_output_file = (
        PROCESSED_DIR
        / "user_profile_with_merchant_attribute_vector.csv"
    )

    all_users_with_attribute_df.to_csv(
        all_users_output_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 5. 合并四类用户群体标签
    # --------------------------------------------------------
    cluster_columns = [
        "reviewer",
        "cluster",
        "cluster_profile_name",
        "cluster_display_name",
    ]

    cluster_map_df = (
        labeled_cluster_users_df[cluster_columns]
        .drop_duplicates(subset=["reviewer"])
    )

    clustered_attribute_df = user_attribute_df.merge(
        cluster_map_df,
        on="reviewer",
        how="inner",
    )

    clustered_attribute_file = (
        PROCESSED_DIR
        / "clustered_users_with_merchant_attribute_vector.csv"
    )

    clustered_attribute_df.to_csv(
        clustered_attribute_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 6. 构建四类用户群体的属性偏好向量
    # --------------------------------------------------------
    print("\n正在汇总四类用户群体的商户属性偏好……")

    group_vector_df = normalize_group_attribute_vector(
        clustered_attribute_df
    )

    group_vector_df["dominant_group_attribute"] = (
        group_vector_df.apply(
            lambda row: ATTRIBUTE_NAMES_CN[
                max(
                    ATTRIBUTE_KEYWORDS.keys(),
                    key=lambda attribute: row[
                        f"{attribute}_group_attention_share"
                    ]
                )
            ],
            axis=1,
        )
    )

    # 添加满意度统计
    satisfaction_summary = (
        clustered_attribute_df
        .groupby("cluster")
        .agg(
            avg_taste_satisfaction=(
                "avg_taste_satisfaction",
                "mean",
            ),
            avg_environment_satisfaction=(
                "avg_environment_satisfaction",
                "mean",
            ),
            avg_service_satisfaction=(
                "avg_service_satisfaction",
                "mean",
            ),
            avg_attribute_mention_review_ratio=(
                "attribute_mention_review_ratio",
                "mean",
            ),
        )
        .reset_index()
    )

    group_vector_df = group_vector_df.merge(
        satisfaction_summary,
        on="cluster",
        how="left",
    )

    group_vector_file = (
        TABLE_DIR
        / "cluster_merchant_attribute_preference_vector.csv"
    )

    group_vector_df.to_csv(
        group_vector_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 7. 统计四类群体中主导属性标签分布
    # --------------------------------------------------------
    dominant_distribution = (
        clustered_attribute_df
        .groupby(
            [
                "cluster",
                "cluster_profile_name",
                "dominant_merchant_attribute",
            ]
        )
        .size()
        .reset_index(name="用户数量")
    )

    dominant_distribution["群体总人数"] = (
        dominant_distribution
        .groupby("cluster")["用户数量"]
        .transform("sum")
    )

    dominant_distribution["用户占比"] = (
        dominant_distribution["用户数量"]
        / dominant_distribution["群体总人数"]
    )

    dominant_distribution_file = (
        TABLE_DIR
        / "cluster_dominant_merchant_attribute_distribution.csv"
    )

    dominant_distribution.to_csv(
        dominant_distribution_file,
        index=False,
        encoding="utf-8-sig",
    )

    # 透视表，用于绘图
    dominant_pivot_df = (
        dominant_distribution
        .pivot_table(
            index=[
                "cluster",
                "cluster_profile_name",
            ],
            columns="dominant_merchant_attribute",
            values="用户占比",
            fill_value=0.0,
        )
        .reset_index()
    )

    # 补全可能缺失的分类列
    expected_label_columns = [
        "味道与菜品质量",
        "环境与氛围",
        "服务与到店流程",
        "价格与性价比",
        "综合多属性关注",
        "属性表达不明显",
    ]

    for column in expected_label_columns:
        if column not in dominant_pivot_df.columns:
            dominant_pivot_df[column] = 0.0

    dominant_pivot_file = (
        TABLE_DIR
        / "cluster_dominant_merchant_attribute_pivot.csv"
    )

    dominant_pivot_df.to_csv(
        dominant_pivot_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 8. 统计各属性在所有用户中的总体关注情况
    # --------------------------------------------------------
    overall_rows = []

    for attribute in ATTRIBUTE_KEYWORDS:
        overall_rows.append({
            "属性名称": ATTRIBUTE_NAMES_CN[attribute],
            "属性编码": attribute,
            "总提及次数": int(
                user_attribute_df[
                    f"{attribute}_mention_count"
                ].sum()
            ),
            "平均每百字提及次数": round(
                user_attribute_df[
                    f"avg_{attribute}_mentions_per_100_chars"
                ].mean(),
                4,
            ),
            "平均用户关注份额": round(
                user_attribute_df[
                    f"{attribute}_attention_share"
                ].mean(),
                4,
            ),
        })

    overall_attribute_df = pd.DataFrame(
        overall_rows
    ).sort_values(
        by="总提及次数",
        ascending=False,
    )

    overall_attribute_file = (
        TABLE_DIR
        / "overall_merchant_attribute_attention_summary.csv"
    )

    overall_attribute_df.to_csv(
        overall_attribute_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 9. 图表输出
    # --------------------------------------------------------
    save_group_preference_radar(
        group_vector_df=group_vector_df,
        output_file=(
            FIGURE_DIR
            / "cluster_merchant_attribute_radar.png"
        ),
    )

    save_group_preference_heatmap(
        group_vector_df=group_vector_df,
        output_file=(
            FIGURE_DIR
            / "cluster_merchant_attribute_heatmap.png"
        ),
    )

    save_dominant_attribute_bar_chart(
        cluster_dominant_df=dominant_pivot_df,
        output_file=(
            FIGURE_DIR
            / "cluster_dominant_merchant_attribute_distribution.png"
        ),
    )

    # --------------------------------------------------------
    # 10. 生成统计摘要
    # --------------------------------------------------------
    cluster_attribute_summary = (
        clustered_attribute_df
        .groupby(
            [
                "cluster",
                "cluster_profile_name",
            ]
        )
        .agg(
            用户数量=("reviewer", "count"),
            平均属性词提及总数=(
                "total_attribute_mention_count",
                "mean",
            ),
            平均属性词覆盖评论比例=(
                "attribute_mention_review_ratio",
                "mean",
            ),
            平均味道满意度=(
                "avg_taste_satisfaction",
                "mean",
            ),
            平均环境满意度=(
                "avg_environment_satisfaction",
                "mean",
            ),
            平均服务满意度=(
                "avg_service_satisfaction",
                "mean",
            ),
        )
        .reset_index()
    )

    cluster_attribute_summary_file = (
        TABLE_DIR
        / "cluster_merchant_attribute_summary.csv"
    )

    cluster_attribute_summary.to_csv(
        cluster_attribute_summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 11. 输出文字报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "merchant_attribute_preference_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(
            "大众点评用户画像项目：商户属性偏好向量构建报告\n"
        )
        file.write("=" * 84 + "\n\n")

        file.write("一、方法说明\n")
        file.write(
            "针对评论文本中的属性关键词，构建味道与菜品质量、"
            "环境与氛围、服务与到店流程、价格与性价比四维商户属性关注向量。"
            "每位用户的属性关注份额由其各属性累计提及次数"
            "除以四类属性总提及次数得到。\n"
        )

        file.write(
            "同时，基于 Score_taste、Score_environment、"
            "Score_service 构建味道、环境、服务满意度向量。"
            "属性关注度与满意度含义不同：关注度表示评论中讨论某属性的程度，"
            "满意度表示用户给予该属性的平均评分。\n\n"
        )

        file.write("二、总体商户属性关注情况\n")
        file.write(
            overall_attribute_df.to_string(index=False)
        )

        file.write("\n\n三、四类用户群体的商户属性偏好向量\n")
        file.write(
            group_vector_df.to_string(index=False)
        )

        file.write("\n\n四、四类用户群体属性满意度摘要\n")
        file.write(
            cluster_attribute_summary.to_string(index=False)
        )

        file.write("\n\n五、使用限制说明\n")
        file.write(
            "文本关键词方法用于提取用户评论中的显性属性关注，"
            "并不等同于用户真实、完整且固定的消费偏好。"
            "若用户未提及某一属性，不代表其不重视该属性。"
            "因此，结果应作为群体层面的统计画像进行解读。\n"
        )

    # --------------------------------------------------------
    # 12. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 84)
    print("✓ 商户属性偏好向量构建完成")
    print("=" * 84)

    print("\n总体商户属性关注排序：")
    print(
        overall_attribute_df.to_string(index=False)
    )

    print("\n四类群体商户属性偏好向量：")
    print(
        group_vector_df[
            [
                "cluster",
                "cluster_profile_name",
                "dominant_group_attribute",
                "taste_group_attention_share",
                "environment_group_attention_share",
                "service_group_attention_share",
                "price_value_group_attention_share",
            ]
        ].to_string(index=False)
    )

    print("\n最重要的生成文件：")
    print(f"1. 评论级属性特征：{review_attribute_file}")
    print(f"2. 全部用户属性向量：{all_users_output_file}")
    print(f"3. 聚类用户属性向量：{clustered_attribute_file}")
    print(f"4. 群体属性偏好向量：{group_vector_file}")
    print(f"5. 总体属性关注汇总：{overall_attribute_file}")
    print(f"6. 群体主导属性分布：{dominant_distribution_file}")
    print(f"7. 商户属性偏好雷达图：{FIGURE_DIR / 'cluster_merchant_attribute_radar.png'}")
    print(f"8. 商户属性偏好热力图：{FIGURE_DIR / 'cluster_merchant_attribute_heatmap.png'}")
    print(
        "9. 主导属性分布图："
        f"{FIGURE_DIR / 'cluster_dominant_merchant_attribute_distribution.png'}"
    )


if __name__ == "__main__":
    main()