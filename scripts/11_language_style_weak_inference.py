from pathlib import Path
import re
import unicodedata

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# 大众点评用户画像项目
# 第十一阶段：语言风格弱推断与基础属性代理指标构建
#
# 对应任务要求：
# 1. 基于语言复杂度指标尝试推断教育水平；
# 2. 基于语气词、表情符号和特定词汇尝试推测年龄段、性别。
#
# 重要说明：
# 本脚本不会判定用户真实教育水平、真实年龄或真实性别。
# 所有输出均是评论语言风格的统计性代理指标，
# 仅适用于群体层面分析。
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
# 1. 语言风格词典
# ============================================================

# 逻辑连接词：用于衡量评论的论述与组织倾向
LOGICAL_CONNECTORS = [
    "因为", "所以", "但是", "不过", "然而", "虽然",
    "因此", "此外", "同时", "首先", "其次", "最后",
    "例如", "相比", "相较", "而且", "反而", "导致",
    "总体", "总体来说", "总体而言", "综合来看",
]

# 正式、分析性表达：作为成熟/正式表达风格的辅助指标
FORMAL_ANALYTIC_MARKERS = [
    "总体", "整体", "建议", "体验", "服务质量",
    "性价比", "消费", "环境", "交通", "停车",
    "位置", "菜品", "口感", "分量", "价格",
    "卫生", "流程", "改善", "提升", "出品",
    "品质", "管理", "效率", "设计", "氛围",
]

# 年轻化网络表达：不代表真实年龄，只是网络语言风格
YOUTHFUL_NETWORK_MARKERS = [
    "哈哈", "嘻嘻", "哇", "哎呀", "宝宝",
    "萌", "颜值", "打卡", "网红", "种草",
    "拔草", "小哥哥", "小姐姐", "yyds",
    "666", "绝绝子", "爱了", "冲", "安排",
    "棒棒哒", "么么哒", "hin", "超赞",
    "朋友圈", "拍照", "少女心",
]

# 女性关联词：仅统计词汇信号，不等于用户性别
FEMALE_ASSOCIATED_MARKERS = [
    "闺蜜", "姐妹", "老公", "男朋友",
    "小仙女", "小姐姐", "可爱", "漂亮",
    "精致", "少女", "仙气", "拍照",
    "颜值", "甜品", "下午茶", "么么哒",
]

# 男性关联词：仅统计词汇信号，不等于用户性别
MALE_ASSOCIATED_MARKERS = [
    "兄弟", "哥们", "老婆", "女朋友",
    "老铁", "哥几个", "爷们", "啤酒",
    "球赛", "撸串", "硬菜", "大老爷们",
]

# 性别关联语言风格标签的最低词汇证据数量
MIN_GENDER_MARKER_COUNT = 3


# ============================================================
# 2. 基础函数
# ============================================================

def configure_chinese_font():
    """
    设置 Windows 常见中文字体，避免图表中文乱码。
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

    print("！未检测到中文字体，图表可能出现中文乱码。")


def normalize_text(value) -> str:
    """
    统一文本字符与空白符。
    """
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def count_keyword_occurrences(
    text: str,
    keywords: list[str],
) -> int:
    """
    统计关键词在文本中的累计出现次数。
    """
    if not isinstance(text, str):
        return 0

    lower_text = text.lower()

    return sum(
        lower_text.count(keyword.lower())
        for keyword in keywords
    )


def count_emotional_punctuation(text: str) -> int:
    """
    统计感叹号、问号及省略号等情绪表达标点。
    """
    if not isinstance(text, str):
        return 0

    exclamation_count = len(re.findall(r"[!！]", text))
    question_count = len(re.findall(r"[?？]", text))
    ellipsis_count = len(re.findall(r"\.\.\.|…", text))

    return exclamation_count + question_count + ellipsis_count


def extract_review_style_features(text: str) -> dict:
    """
    从单条评论中提取语言风格特征。
    """
    text = normalize_text(text)

    char_count = max(
        len(re.sub(r"\s+", "", text)),
        1,
    )

    logical_count = count_keyword_occurrences(
        text,
        LOGICAL_CONNECTORS,
    )

    formal_count = count_keyword_occurrences(
        text,
        FORMAL_ANALYTIC_MARKERS,
    )

    youthful_count = count_keyword_occurrences(
        text,
        YOUTHFUL_NETWORK_MARKERS,
    )

    female_associated_count = count_keyword_occurrences(
        text,
        FEMALE_ASSOCIATED_MARKERS,
    )

    male_associated_count = count_keyword_occurrences(
        text,
        MALE_ASSOCIATED_MARKERS,
    )

    emotional_punctuation_count = count_emotional_punctuation(
        text
    )

    return {
        "review_char_count_style": char_count,

        "logical_connector_count": logical_count,
        "formal_analytic_marker_count": formal_count,
        "youthful_network_marker_count": youthful_count,

        "female_associated_marker_count": (
            female_associated_count
        ),
        "male_associated_marker_count": (
            male_associated_count
        ),

        "emotional_punctuation_count": (
            emotional_punctuation_count
        ),

        "logical_connector_per_100_chars": (
            logical_count / char_count * 100
        ),
        "formal_analytic_per_100_chars": (
            formal_count / char_count * 100
        ),
        "youthful_network_per_100_chars": (
            youthful_count / char_count * 100
        ),
        "female_associated_per_100_chars": (
            female_associated_count / char_count * 100
        ),
        "male_associated_per_100_chars": (
            male_associated_count / char_count * 100
        ),
        "emotional_punctuation_per_100_chars": (
            emotional_punctuation_count / char_count * 100
        ),
    }


def extract_review_style_feature_dataframe(
    text_series: pd.Series,
) -> pd.DataFrame:
    """
    对全部评论提取语言风格特征。
    """
    records = []

    print("\n开始提取评论语言风格特征……")

    for text in tqdm(
        text_series.fillna("").astype(str),
        total=len(text_series),
        desc="语言风格特征提取",
    ):
        records.append(
            extract_review_style_features(text)
        )

    return pd.DataFrame(
        records,
        index=text_series.index,
    )


def safe_winsorized_zscore(
    series: pd.Series,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.Series:
    """
    对特征进行缩尾与 Z-score 标准化。

    先处理极端值，再进行标准化，避免少数超长评论
    或高频表达用户过度影响综合指数。
    """
    numeric_series = pd.to_numeric(
        series,
        errors="coerce",
    )

    median_value = numeric_series.median()

    numeric_series = numeric_series.fillna(
        median_value
    )

    lower_bound = numeric_series.quantile(
        lower_quantile
    )

    upper_bound = numeric_series.quantile(
        upper_quantile
    )

    clipped_series = numeric_series.clip(
        lower=lower_bound,
        upper=upper_bound,
    )

    std_value = clipped_series.std()

    if pd.isna(std_value) or std_value == 0:
        return pd.Series(
            np.zeros(len(clipped_series)),
            index=clipped_series.index,
        )

    return (
        clipped_series - clipped_series.mean()
    ) / std_value


def classify_tertiles(
    series: pd.Series,
    labels: list[str],
) -> pd.Series:
    """
    将连续指标划分为低、中、高三档。

    使用 rank(method='first') 避免 qcut 在大量重复值时失败。
    """
    ranked_series = series.rank(
        method="first"
    )

    return pd.qcut(
        ranked_series,
        q=3,
        labels=labels,
    ).astype(str)


def determine_gendered_language_style(
    row: pd.Series,
) -> str:
    """
    基于性别关联词汇信号生成语言风格标签。

    注意：
    输出表示“文本中何类关联词更突出”，
    不表示用户真实性别。
    """
    female_count = row[
        "female_associated_marker_count"
    ]

    male_count = row[
        "male_associated_marker_count"
    ]

    total_count = female_count + male_count

    if total_count < MIN_GENDER_MARKER_COUNT:
        return "性别关联表达不明显"

    if female_count - male_count >= 2:
        return "女性关联词更突出"

    if male_count - female_count >= 2:
        return "男性关联词更突出"

    return "性别关联表达较均衡"


def build_distribution_table(
    df: pd.DataFrame,
    group_columns: list[str],
    category_column: str,
) -> pd.DataFrame:
    """
    统计各用户群体中不同风格标签的比例。
    """
    distribution_df = (
        df.groupby(group_columns + [category_column])
        .size()
        .reset_index(name="用户数量")
    )

    distribution_df["群体总人数"] = (
        distribution_df
        .groupby(group_columns)["用户数量"]
        .transform("sum")
    )

    distribution_df["用户占比(%)"] = (
        distribution_df["用户数量"]
        / distribution_df["群体总人数"]
        * 100
    ).round(2)

    return distribution_df


# ============================================================
# 3. 可视化函数
# ============================================================

def save_style_index_heatmap(
    cluster_summary_df: pd.DataFrame,
    output_file: Path,
):
    """
    绘制群体语言风格指数热力图。

    值为相对全部用户均值的 Z-score：
    正值表示该群体高于总体均值，
    负值表示低于总体均值。
    """
    feature_columns = [
        "language_complexity_index_z",
        "youthful_expression_index_z",
        "female_associated_marker_z",
        "male_associated_marker_z",
        "logical_expression_z",
        "formal_expression_z",
    ]

    feature_names = [
        "语言复杂度倾向",
        "年轻化网络表达倾向",
        "女性关联词信号",
        "男性关联词信号",
        "逻辑连接表达",
        "正式分析表达",
    ]

    matrix = cluster_summary_df[
        feature_columns
    ].to_numpy()

    y_labels = [
        f"群体 {int(row['cluster'])}\n"
        f"{row['cluster_profile_name']}"
        for _, row in cluster_summary_df.iterrows()
    ]

    plt.figure(figsize=(12, 5.5))

    image = plt.imshow(
        matrix,
        aspect="auto",
    )

    plt.colorbar(
        image,
        label="相对总体均值的标准化差异",
    )

    plt.xticks(
        ticks=np.arange(len(feature_names)),
        labels=feature_names,
        rotation=25,
        ha="right",
    )

    plt.yticks(
        ticks=np.arange(len(y_labels)),
        labels=y_labels,
    )

    plt.title("不同用户群体的语言风格代理指标差异")

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            plt.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                fontsize=10,
            )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_distribution_stacked_bar(
    pivot_df: pd.DataFrame,
    title: str,
    output_file: Path,
):
    """
    绘制用户群体风格标签的堆叠柱状图。
    """
    group_labels = [
        f"群体 {int(row['cluster'])}\n"
        f"{row['cluster_profile_name']}"
        for _, row in pivot_df.iterrows()
    ]

    category_columns = [
        column
        for column in pivot_df.columns
        if column not in [
            "cluster",
            "cluster_profile_name",
        ]
    ]

    bottom = np.zeros(len(pivot_df))

    plt.figure(figsize=(12, 6.5))

    for category in category_columns:
        values = pivot_df[category].to_numpy()

        plt.bar(
            group_labels,
            values,
            bottom=bottom,
            label=category,
        )

        bottom += values

    plt.xlabel("用户群体")
    plt.ylabel("用户占比（%）")
    plt.title(title)

    plt.legend(
        title="语言风格类别",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


# ============================================================
# 4. 主程序
# ============================================================

def main():
    configure_chinese_font()

    print("=" * 84)
    print("大众点评用户画像项目：第十一阶段 语言风格弱推断")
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
            + "\n\n请确认已经完成数据清洗、用户特征工程和群体标记。"
        )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------
    print("\n正在读取评论数据与用户画像数据……")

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

    labeled_users_df = pd.read_csv(
        LABELED_CLUSTER_USERS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    print(f"评论数量：{len(reviews_df):,}")
    print(f"全部用户数量：{len(all_users_df):,}")
    print(f"已聚类用户数量：{len(labeled_users_df):,}")

    # --------------------------------------------------------
    # 2. 评论级语言风格特征提取
    # --------------------------------------------------------
    review_style_features = (
        extract_review_style_feature_dataframe(
            reviews_df["content_clean"]
        )
    )

    reviews_with_style_df = pd.concat(
        [reviews_df, review_style_features],
        axis=1,
    )

    review_style_file = (
        PROCESSED_DIR
        / "reviews_with_language_style_features.csv"
    )

    reviews_with_style_df.to_csv(
        review_style_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 3. 评论级特征聚合为用户级特征
    # --------------------------------------------------------
    print("\n正在构建用户级语言风格特征……")

    aggregation_dict = {
        "review_id": "count",
        "review_char_count_style": "sum",

        "logical_connector_count": "sum",
        "formal_analytic_marker_count": "sum",
        "youthful_network_marker_count": "sum",

        "female_associated_marker_count": "sum",
        "male_associated_marker_count": "sum",

        "emotional_punctuation_count": "sum",
    }

    user_style_df = (
        reviews_with_style_df
        .groupby("reviewer")
        .agg(aggregation_dict)
        .reset_index()
    )

    user_style_df = user_style_df.rename(
        columns={
            "review_id": "style_feature_review_count",
            "review_char_count_style": "total_style_char_count",
        }
    )

    # 按用户全部评论文本长度，重新计算每百字指标
    total_chars = user_style_df[
        "total_style_char_count"
    ].clip(lower=1)

    count_columns = [
        "logical_connector_count",
        "formal_analytic_marker_count",
        "youthful_network_marker_count",
        "female_associated_marker_count",
        "male_associated_marker_count",
        "emotional_punctuation_count",
    ]

    for count_column in count_columns:
        ratio_column = (
            count_column.replace(
                "_count",
                "_per_100_chars",
            )
        )

        user_style_df[ratio_column] = (
            user_style_df[count_column]
            / total_chars
            * 100
        )

    # --------------------------------------------------------
    # 4. 与已有用户文本特征合并
    # --------------------------------------------------------
    required_existing_features = [
        "reviewer",
        "avg_sentence_length",
        "avg_vocabulary_diversity",
        "avg_network_expression_ratio",
        "avg_exclamation_count",
        "avg_question_count",
        "avg_emoji_symbol_count",
        "avg_text_char_count",
    ]

    missing_existing_features = [
        column
        for column in required_existing_features
        if column not in all_users_df.columns
    ]

    if missing_existing_features:
        raise KeyError(
            "用户特征表缺少以下字段：\n"
            f"{missing_existing_features}\n"
            "请确认第三阶段用户特征工程脚本已正确运行。"
        )

    user_style_df = user_style_df.merge(
        all_users_df[required_existing_features],
        on="reviewer",
        how="left",
    )

    # 统一数值类型
    numeric_columns = [
        column
        for column in user_style_df.columns
        if column != "reviewer"
    ]

    for column in numeric_columns:
        user_style_df[column] = pd.to_numeric(
            user_style_df[column],
            errors="coerce",
        )

    # --------------------------------------------------------
    # 5. 构建语言复杂度综合指标
    #
    # 指标由：
    # 1. 平均句长
    # 2. 词汇多样性
    # 3. 逻辑连接表达
    # 4. 正式分析表达
    #
    # 共同构成，不把评论字数直接等同于语言复杂度。
    # --------------------------------------------------------
    user_style_df["z_avg_sentence_length"] = (
        safe_winsorized_zscore(
            user_style_df["avg_sentence_length"]
        )
    )

    user_style_df["z_avg_vocabulary_diversity"] = (
        safe_winsorized_zscore(
            user_style_df["avg_vocabulary_diversity"]
        )
    )

    user_style_df["z_logical_connector"] = (
        safe_winsorized_zscore(
            user_style_df[
                "logical_connector_per_100_chars"
            ]
        )
    )

    user_style_df["z_formal_analytic"] = (
        safe_winsorized_zscore(
            user_style_df[
                "formal_analytic_marker_per_100_chars"
            ]
        )
    )

    user_style_df["language_complexity_index"] = (
        user_style_df[
            [
                "z_avg_sentence_length",
                "z_avg_vocabulary_diversity",
                "z_logical_connector",
                "z_formal_analytic",
            ]
        ]
        .mean(axis=1)
    )

    user_style_df[
        "education_related_language_tendency"
    ] = classify_tertiles(
        user_style_df["language_complexity_index"],
        labels=[
            "较低语言复杂度倾向",
            "中等语言复杂度倾向",
            "较高语言复杂度倾向",
        ],
    )

    # --------------------------------------------------------
    # 6. 构建年轻化网络表达指数
    #
    # 值越高，表示：
    # 网络词、语气词、情绪标点等使用更丰富；
    # 并不等于用户实际年龄更小。
    # --------------------------------------------------------
    user_style_df["z_youthful_network"] = (
        safe_winsorized_zscore(
            user_style_df[
                "youthful_network_marker_per_100_chars"
            ]
        )
    )

    user_style_df["z_network_expression"] = (
        safe_winsorized_zscore(
            user_style_df[
                "avg_network_expression_ratio"
            ]
        )
    )

    user_style_df["z_emotional_punctuation"] = (
        safe_winsorized_zscore(
            user_style_df[
                "emotional_punctuation_per_100_chars"
            ]
        )
    )

    user_style_df["z_formal_expression_for_age"] = (
        safe_winsorized_zscore(
            user_style_df[
                "formal_analytic_marker_per_100_chars"
            ]
        )
    )

    user_style_df["youthful_expression_index"] = (
        user_style_df["z_youthful_network"]
        + user_style_df["z_network_expression"]
        + user_style_df["z_emotional_punctuation"]
        - user_style_df["z_formal_expression_for_age"]
    ) / 4

    user_style_df[
        "age_related_expression_tendency"
    ] = classify_tertiles(
        user_style_df["youthful_expression_index"],
        labels=[
            "成熟正式表达倾向",
            "中性表达倾向",
            "年轻化网络表达倾向",
        ],
    )

    # --------------------------------------------------------
    # 7. 构建性别关联语言风格信号
    #
    # 输出不表示用户真实性别，
    # 只描述文本中哪类性别关联词汇更突出。
    # --------------------------------------------------------
    user_style_df[
        "gender_associated_language_style"
    ] = user_style_df.apply(
        determine_gendered_language_style,
        axis=1,
    )

    user_style_df["gender_marker_total_count"] = (
        user_style_df[
            "female_associated_marker_count"
        ]
        + user_style_df[
            "male_associated_marker_count"
        ]
    )

    # --------------------------------------------------------
    # 8. 保存全部用户的语言风格代理指标
    # --------------------------------------------------------
    all_users_style_file = (
        PROCESSED_DIR
        / "user_profile_with_language_style_proxies.csv"
    )

    all_users_with_style_df = all_users_df.merge(
        user_style_df,
        on="reviewer",
        how="left",
    )

    all_users_with_style_df.to_csv(
        all_users_style_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 9. 合并聚类用户标签
    # --------------------------------------------------------
    cluster_columns = [
        "reviewer",
        "cluster",
        "cluster_profile_name",
        "cluster_display_name",
    ]

    cluster_map_df = (
        labeled_users_df[cluster_columns]
        .drop_duplicates(subset=["reviewer"])
    )

    clustered_style_df = user_style_df.merge(
        cluster_map_df,
        on="reviewer",
        how="inner",
    )

    clustered_style_file = (
        PROCESSED_DIR
        / "clustered_users_with_language_style_proxies.csv"
    )

    clustered_style_df.to_csv(
        clustered_style_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 10. 生成群体语言风格汇总表
    # --------------------------------------------------------
    group_summary_df = (
        clustered_style_df
        .groupby(
            [
                "cluster",
                "cluster_profile_name",
            ]
        )
        .agg(
            用户数量=("reviewer", "count"),

            平均语言复杂度指数=(
                "language_complexity_index",
                "mean",
            ),

            平均年轻化表达指数=(
                "youthful_expression_index",
                "mean",
            ),

            平均逻辑连接词每百字次数=(
                "logical_connector_per_100_chars",
                "mean",
            ),

            平均正式分析词每百字次数=(
                "formal_analytic_marker_per_100_chars",
                "mean",
            ),

            平均年轻化网络词每百字次数=(
                "youthful_network_marker_per_100_chars",
                "mean",
            ),

            平均女性关联词每百字次数=(
                "female_associated_marker_per_100_chars",
                "mean",
            ),

            平均男性关联词每百字次数=(
                "male_associated_marker_per_100_chars",
                "mean",
            ),
        )
        .reset_index()
    )

    # 将群体均值映射到全体用户 Z-score，
    # 便于判断各群体相对整体的高低。
    global_feature_mapping = {
        "language_complexity_index_z": (
            "language_complexity_index",
            "平均语言复杂度指数",
        ),
        "youthful_expression_index_z": (
            "youthful_expression_index",
            "平均年轻化表达指数",
        ),
        "female_associated_marker_z": (
            "female_associated_marker_per_100_chars",
            "平均女性关联词每百字次数",
        ),
        "male_associated_marker_z": (
            "male_associated_marker_per_100_chars",
            "平均男性关联词每百字次数",
        ),
        "logical_expression_z": (
            "logical_connector_per_100_chars",
            "平均逻辑连接词每百字次数",
        ),
        "formal_expression_z": (
            "formal_analytic_marker_per_100_chars",
            "平均正式分析词每百字次数",
        ),
    }

    for z_column, (
        user_column,
        group_column,
    ) in global_feature_mapping.items():

        global_mean = clustered_style_df[
            user_column
        ].mean()

        global_std = clustered_style_df[
            user_column
        ].std()

        if pd.isna(global_std) or global_std == 0:
            group_summary_df[z_column] = 0.0
        else:
            group_summary_df[z_column] = (
                group_summary_df[group_column]
                - global_mean
            ) / global_std

    group_summary_file = (
        TABLE_DIR
        / "cluster_language_style_proxy_summary.csv"
    )

    group_summary_df.to_csv(
        group_summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 11. 三类语言风格标签分布
    # --------------------------------------------------------
    complexity_distribution = build_distribution_table(
        clustered_style_df,
        group_columns=[
            "cluster",
            "cluster_profile_name",
        ],
        category_column=(
            "education_related_language_tendency"
        ),
    )

    age_distribution = build_distribution_table(
        clustered_style_df,
        group_columns=[
            "cluster",
            "cluster_profile_name",
        ],
        category_column=(
            "age_related_expression_tendency"
        ),
    )

    gender_distribution = build_distribution_table(
        clustered_style_df,
        group_columns=[
            "cluster",
            "cluster_profile_name",
        ],
        category_column=(
            "gender_associated_language_style"
        ),
    )

    complexity_distribution_file = (
        TABLE_DIR
        / "cluster_language_complexity_distribution.csv"
    )

    age_distribution_file = (
        TABLE_DIR
        / "cluster_age_expression_distribution.csv"
    )

    gender_distribution_file = (
        TABLE_DIR
        / "cluster_gender_associated_language_distribution.csv"
    )

    complexity_distribution.to_csv(
        complexity_distribution_file,
        index=False,
        encoding="utf-8-sig",
    )

    age_distribution.to_csv(
        age_distribution_file,
        index=False,
        encoding="utf-8-sig",
    )

    gender_distribution.to_csv(
        gender_distribution_file,
        index=False,
        encoding="utf-8-sig",
    )

    # 生成绘图所需透视表
    def build_pivot_table(
        distribution_df: pd.DataFrame,
        category_column: str,
    ) -> pd.DataFrame:
        pivot_df = (
            distribution_df
            .pivot_table(
                index=[
                    "cluster",
                    "cluster_profile_name",
                ],
                columns=category_column,
                values="用户占比(%)",
                fill_value=0.0,
            )
            .reset_index()
        )

        return pivot_df

    complexity_pivot_df = build_pivot_table(
        complexity_distribution,
        "education_related_language_tendency",
    )

    age_pivot_df = build_pivot_table(
        age_distribution,
        "age_related_expression_tendency",
    )

    gender_pivot_df = build_pivot_table(
        gender_distribution,
        "gender_associated_language_style",
    )

    complexity_pivot_file = (
        TABLE_DIR
        / "cluster_language_complexity_distribution_pivot.csv"
    )

    age_pivot_file = (
        TABLE_DIR
        / "cluster_age_expression_distribution_pivot.csv"
    )

    gender_pivot_file = (
        TABLE_DIR
        / "cluster_gender_associated_language_distribution_pivot.csv"
    )

    complexity_pivot_df.to_csv(
        complexity_pivot_file,
        index=False,
        encoding="utf-8-sig",
    )

    age_pivot_df.to_csv(
        age_pivot_file,
        index=False,
        encoding="utf-8-sig",
    )

    gender_pivot_df.to_csv(
        gender_pivot_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 12. 输出图表
    # --------------------------------------------------------
    save_style_index_heatmap(
        cluster_summary_df=group_summary_df,
        output_file=(
            FIGURE_DIR
            / "cluster_language_style_proxy_heatmap.png"
        ),
    )

    save_distribution_stacked_bar(
        pivot_df=complexity_pivot_df,
        title="不同用户群体的语言复杂度倾向分布",
        output_file=(
            FIGURE_DIR
            / "cluster_language_complexity_distribution.png"
        ),
    )

    save_distribution_stacked_bar(
        pivot_df=age_pivot_df,
        title="不同用户群体的年龄关联表达倾向分布",
        output_file=(
            FIGURE_DIR
            / "cluster_age_expression_distribution.png"
        ),
    )

    save_distribution_stacked_bar(
        pivot_df=gender_pivot_df,
        title="不同用户群体的性别关联语言风格信号分布",
        output_file=(
            FIGURE_DIR
            / "cluster_gender_associated_language_distribution.png"
        ),
    )

    # --------------------------------------------------------
    # 13. 总体统计表
    # --------------------------------------------------------
    overall_statistics_df = pd.DataFrame([
        {
            "指标": "全部用户数",
            "数值": len(user_style_df),
        },
        {
            "指标": "聚类用户数",
            "数值": len(clustered_style_df),
        },
        {
            "指标": "语言复杂度较高倾向用户数",
            "数值": int(
                (
                    user_style_df[
                        "education_related_language_tendency"
                    ]
                    == "较高语言复杂度倾向"
                ).sum()
            ),
        },
        {
            "指标": "年轻化网络表达倾向用户数",
            "数值": int(
                (
                    user_style_df[
                        "age_related_expression_tendency"
                    ]
                    == "年轻化网络表达倾向"
                ).sum()
            ),
        },
        {
            "指标": "女性关联词更突出用户数",
            "数值": int(
                (
                    user_style_df[
                        "gender_associated_language_style"
                    ]
                    == "女性关联词更突出"
                ).sum()
            ),
        },
        {
            "指标": "男性关联词更突出用户数",
            "数值": int(
                (
                    user_style_df[
                        "gender_associated_language_style"
                    ]
                    == "男性关联词更突出"
                ).sum()
            ),
        },
        {
            "指标": "性别关联表达不明显用户数",
            "数值": int(
                (
                    user_style_df[
                        "gender_associated_language_style"
                    ]
                    == "性别关联表达不明显"
                ).sum()
            ),
        },
    ])

    overall_statistics_file = (
        TABLE_DIR
        / "language_style_weak_inference_statistics.csv"
    )

    overall_statistics_df.to_csv(
        overall_statistics_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 14. 生成文字报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "language_style_weak_inference_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(
            "大众点评用户画像项目：语言风格弱推断分析报告\n"
        )
        file.write("=" * 84 + "\n\n")

        file.write("一、指标构建说明\n")
        file.write(
            "1. 语言复杂度倾向：由平均句长、词汇多样性、"
            "逻辑连接词频率和正式分析表达频率共同构成；\n"
        )
        file.write(
            "2. 年龄关联表达倾向：由年轻化网络词、"
            "网络表达、情绪标点与正式分析表达的相对强度构成；\n"
        )
        file.write(
            "3. 性别关联语言风格：统计女性关联词与男性关联词的"
            "出现情况，仅描述文本语言信号，不代表用户真实性别。\n\n"
        )

        file.write("二、四类用户群体语言风格汇总\n")
        file.write(
            group_summary_df.to_string(index=False)
        )

        file.write("\n\n三、语言复杂度倾向分布\n")
        file.write(
            complexity_distribution.to_string(index=False)
        )

        file.write("\n\n四、年龄关联表达倾向分布\n")
        file.write(
            age_distribution.to_string(index=False)
        )

        file.write("\n\n五、性别关联语言风格信号分布\n")
        file.write(
            gender_distribution.to_string(index=False)
        )

        file.write("\n\n六、重要限制说明\n")
        file.write(
            "本分析仅根据用户公开评论中的语言形式构建统计性代理指标。"
            "语言复杂度不等同于真实教育程度，年轻化网络表达不等同于真实年龄，"
            "性别关联词信号也不等同于真实性别身份。"
            "因此，所有结果仅用于群体画像与行为模式分析，"
            "不得用于个体身份认定、歧视性决策或高风险场景。\n"
        )

    # --------------------------------------------------------
    # 15. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 84)
    print("✓ 语言风格弱推断分析完成")
    print("=" * 84)

    print("\n四类群体语言风格代理指标：")
    print(
        group_summary_df[
            [
                "cluster",
                "cluster_profile_name",
                "平均语言复杂度指数",
                "平均年轻化表达指数",
                "平均逻辑连接词每百字次数",
                "平均正式分析词每百字次数",
                "平均年轻化网络词每百字次数",
                "平均女性关联词每百字次数",
                "平均男性关联词每百字次数",
            ]
        ].to_string(index=False)
    )

    print("\n生成文件：")
    print(f"1. 评论级语言风格特征：{review_style_file}")
    print(f"2. 全部用户语言风格画像：{all_users_style_file}")
    print(f"3. 聚类用户语言风格画像：{clustered_style_file}")
    print(f"4. 群体语言风格汇总：{group_summary_file}")
    print(f"5. 语言复杂度分布：{complexity_distribution_file}")
    print(f"6. 年龄表达分布：{age_distribution_file}")
    print(f"7. 性别关联语言风格分布：{gender_distribution_file}")
    print(
        "8. 语言风格热力图："
        f"{FIGURE_DIR / 'cluster_language_style_proxy_heatmap.png'}"
    )
    print(
        "9. 语言复杂度图："
        f"{FIGURE_DIR / 'cluster_language_complexity_distribution.png'}"
    )
    print(
        "10. 年龄表达图："
        f"{FIGURE_DIR / 'cluster_age_expression_distribution.png'}"
    )
    print(
        "11. 性别关联词图："
        f"{FIGURE_DIR / 'cluster_gender_associated_language_distribution.png'}"
    )


if __name__ == "__main__":
    main()