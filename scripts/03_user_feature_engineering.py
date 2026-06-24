from pathlib import Path
import re
import unicodedata

import jieba
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# 大众点评用户画像项目
# 第三阶段：用户级特征工程
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEANED_FILE = PROJECT_ROOT / "data" / "processed" / "cleaned_reviews.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# 聚类只使用评论数不少于 3 条的稳定用户
MIN_REVIEWS_FOR_CLUSTER = 3


# ============================================================
# 文本词典
# 这些词典用于构建“表达风格代理特征”，而不是对用户做真实身份判定。
# ============================================================

POSITIVE_WORDS = [
    "好吃", "不错", "喜欢", "推荐", "满意", "赞", "很好",
    "棒", "惊喜", "美味", "新鲜", "划算", "值得", "优秀",
    "舒服", "贴心", "正宗", "给力", "完美", "超赞"
]

NEGATIVE_WORDS = [
    "难吃", "失望", "一般", "差", "不好吃", "贵", "坑",
    "服务差", "慢", "脏", "咸", "油腻", "不推荐", "失望",
    "冷淡", "态度差", "难等", "排队", "不值", "踩雷"
]

NETWORK_EXPRESSIONS = [
    "哈哈", "哈哈哈", "呵呵", "嘻嘻", "哇", "哎呀",
    "棒棒哒", "萌", "超", "赞", "打卡", "朋友圈",
    "网红", "种草", "拔草", "颜值", "给力", "宝宝",
    "么么哒", "666", "yyds", "hin", "蛮"
]

SELF_REFERENCE_WORDS = [
    "我", "我们", "本人", "咱", "咱们", "俺"
]


def count_keyword_occurrences(text: str, keywords: list[str]) -> int:
    """
    统计一段文本中关键词出现次数。
    """
    return sum(text.count(word) for word in keywords)


def is_valid_token(token: str) -> bool:
    """
    判断 jieba 分词结果是否可作为有效词汇。

    保留：
    - 中文词
    - 英文字母
    - 数字

    去掉：
    - 单纯标点
    - 空格
    - 无意义符号
    """
    token = token.strip()

    if not token:
        return False

    return bool(
        re.search(r"[\u4e00-\u9fffA-Za-z0-9]", token)
    )


def count_emoji_symbols(text: str) -> int:
    """
    粗略统计 Unicode 表情或图形符号数量。

    注意：
    数据年代较早，部分表情可能已被转换为问号，
    因此该指标仅作为辅助表达风格特征。
    """
    count = 0

    for char in text:
        category = unicodedata.category(char)

        if category in {"So", "Sk"}:
            count += 1

    return count


def extract_text_features(text: str) -> tuple:
    """
    从单条评论中提取文本风格、语言复杂度和情绪表达特征。
    """
    if not isinstance(text, str):
        text = ""

    text = text.strip()

    if not text:
        return (
            0, 0, 0.0, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0
        )

    # 去除空格后统计字符数
    clean_text = re.sub(r"\s+", "", text)
    char_count = len(clean_text)

    # 按中文、英文常见句末标点切分句子
    sentence_list = [
        sentence.strip()
        for sentence in re.split(r"[。！？!?；;]+", text)
        if sentence.strip()
    ]

    sentence_count = max(len(sentence_list), 1)
    avg_sentence_length = char_count / sentence_count

    # jieba 中文分词
    tokens = [
        token
        for token in jieba.lcut(text)
        if is_valid_token(token)
    ]

    token_count = len(tokens)
    unique_token_count = len(set(tokens))

    vocabulary_diversity = (
        unique_token_count / token_count
        if token_count > 0 else 0.0
    )

    avg_token_length = (
        sum(len(token) for token in tokens) / token_count
        if token_count > 0 else 0.0
    )

    exclamation_count = len(re.findall(r"[!！]", text))
    question_count = len(re.findall(r"[?？]", text))
    ellipsis_count = len(re.findall(r"(?:\.\.\.|…)", text))

    emoji_symbol_count = count_emoji_symbols(text)

    positive_word_count = count_keyword_occurrences(
        text,
        POSITIVE_WORDS
    )

    negative_word_count = count_keyword_occurrences(
        text,
        NEGATIVE_WORDS
    )

    network_expression_count = count_keyword_occurrences(
        text,
        NETWORK_EXPRESSIONS
    )

    self_reference_count = count_keyword_occurrences(
        text,
        SELF_REFERENCE_WORDS
    )

    return (
        char_count,
        sentence_count,
        avg_sentence_length,
        token_count,
        unique_token_count,
        vocabulary_diversity,
        avg_token_length,
        exclamation_count,
        question_count,
        ellipsis_count,
        emoji_symbol_count,
        positive_word_count,
        negative_word_count,
        network_expression_count,
        self_reference_count
    )


def create_text_feature_dataframe(text_series: pd.Series) -> pd.DataFrame:
    """
    对全部评论逐条提取文本特征。

    由于评论量较大，本步骤可能需要几分钟。
    """
    feature_columns = [
        "text_char_count_recalculated",
        "sentence_count",
        "avg_sentence_length",
        "token_count",
        "unique_token_count",
        "vocabulary_diversity",
        "avg_token_length",
        "exclamation_count",
        "question_count",
        "ellipsis_count",
        "emoji_symbol_count",
        "positive_word_count",
        "negative_word_count",
        "network_expression_count",
        "self_reference_count"
    ]

    feature_rows = []

    print("\n开始提取评论文本特征……")
    print("提示：该步骤会进行 jieba 中文分词，运行数分钟属于正常情况。")

    for text in tqdm(
        text_series.fillna("").astype(str),
        total=len(text_series),
        desc="文本特征提取"
    ):
        feature_rows.append(extract_text_features(text))

    return pd.DataFrame(
        feature_rows,
        columns=feature_columns,
        index=text_series.index
    )


def build_user_feature_summary(user_df: pd.DataFrame) -> pd.DataFrame:
    """
    生成用户特征统计摘要，用于报告和后续检查。
    """
    numeric_columns = user_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    summary = user_df[numeric_columns].describe().T.reset_index()
    summary = summary.rename(columns={"index": "特征名称"})

    missing_rate = (
        user_df[numeric_columns]
        .isna()
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
    )

    missing_rate.columns = [
        "特征名称",
        "缺失率(%)"
    ]

    summary = summary.merge(
        missing_rate,
        on="特征名称",
        how="left"
    )

    return summary


def main():
    print("=" * 78)
    print("大众点评用户画像项目：第三阶段 用户级特征工程")
    print("=" * 78)

    if not CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"未找到清洗后的数据文件：\n{CLEANED_FILE}\n\n"
            "请先运行 scripts\\02_data_cleaning.py。"
        )

    # --------------------------------------------------------
    # 1. 读取清洗后的评论数据
    # --------------------------------------------------------
    print("\n正在读取清洗后的评论数据……")

    df = pd.read_csv(
        CLEANED_FILE,
        encoding="utf-8-sig",
        low_memory=False
    )

    print(f"评论记录数：{len(df):,}")
    print(f"用户数量：{df['reviewer'].nunique():,}")

    # --------------------------------------------------------
    # 2. 确保数值字段格式正确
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
        "review_month",
        "review_day",
        "has_complete_date",
        "has_favorite_foods"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # --------------------------------------------------------
    # 3. 生成时间辅助字段
    # --------------------------------------------------------
    df["review_date_dt"] = pd.to_datetime(
        df["review_date"],
        errors="coerce"
    )

    # 完整年月信息只根据含年份的真实日期构建
    df["review_year_month"] = (
        df["review_date_dt"]
        .dt.to_period("M")
        .astype(str)
    )

    df.loc[
        df["review_date_dt"].isna(),
        "review_year_month"
    ] = np.nan

    # --------------------------------------------------------
    # 4. 每条评论的文本特征
    # --------------------------------------------------------
    text_features = create_text_feature_dataframe(
        df["content_clean"]
    )

    df = pd.concat(
        [df, text_features],
        axis=1
    )

    # --------------------------------------------------------
    # 5. 衍生评论级行为特征
    # --------------------------------------------------------
    global_price_median = df["price_per_person"].median()

    df["high_price_flag"] = np.where(
        df["price_per_person"].notna(),
        (df["price_per_person"] >= global_price_median).astype(float),
        np.nan
    )

    df["high_rating_flag"] = (
        df["rating"] >= 4
    ).astype(int)

    df["low_rating_flag"] = (
        df["rating"] <= 2
    ).astype(int)

    df["positive_expression_ratio"] = (
        df["positive_word_count"]
        / df["text_char_count_recalculated"].clip(lower=1)
    )

    df["negative_expression_ratio"] = (
        df["negative_word_count"]
        / df["text_char_count_recalculated"].clip(lower=1)
    )

    df["emotion_expression_ratio"] = (
        (
            df["exclamation_count"]
            + df["question_count"]
            + df["emoji_symbol_count"]
            + df["positive_word_count"]
            + df["negative_word_count"]
        )
        / df["text_char_count_recalculated"].clip(lower=1)
    )

    df["network_expression_ratio"] = (
        df["network_expression_count"]
        / df["text_char_count_recalculated"].clip(lower=1)
    )

    df["self_reference_ratio"] = (
        df["self_reference_count"]
        / df["text_char_count_recalculated"].clip(lower=1)
    )

    # --------------------------------------------------------
    # 6. 构建用户基础特征
    # --------------------------------------------------------
    print("\n正在聚合用户行为、消费、评分和文本特征……")

    user_features = df.groupby("reviewer").agg(
        review_count=("review_id", "count"),

        avg_rating=("rating", "mean"),
        rating_std=("rating", "std"),
        min_rating=("rating", "min"),
        max_rating=("rating", "max"),
        high_rating_ratio=("high_rating_flag", "mean"),
        low_rating_ratio=("low_rating_flag", "mean"),

        avg_taste_score=("score_taste", "mean"),
        avg_environment_score=("score_environment", "mean"),
        avg_service_score=("score_service", "mean"),

        avg_price=("price_per_person", "mean"),
        median_price=("price_per_person", "median"),
        max_price=("price_per_person", "max"),
        price_observation_count=("price_per_person", "count"),
        high_price_ratio=("high_price_flag", "mean"),

        thumbs_up_sum=("num_thumbs_up", "sum"),
        avg_thumbs_up=("num_thumbs_up", "mean"),
        response_sum=("num_response", "sum"),
        avg_response=("num_response", "mean"),

        avg_reviewer_value=("reviewer_value", "mean"),
        max_reviewer_value=("reviewer_value", "max"),
        avg_reviewer_rank=("reviewer_rank", "mean"),

        avg_text_char_count=("text_char_count_recalculated", "mean"),
        avg_sentence_count=("sentence_count", "mean"),
        avg_sentence_length=("avg_sentence_length", "mean"),
        avg_token_count=("token_count", "mean"),
        avg_unique_token_count=("unique_token_count", "mean"),
        avg_vocabulary_diversity=("vocabulary_diversity", "mean"),
        avg_token_length=("avg_token_length", "mean"),

        avg_exclamation_count=("exclamation_count", "mean"),
        avg_question_count=("question_count", "mean"),
        avg_ellipsis_count=("ellipsis_count", "mean"),
        avg_emoji_symbol_count=("emoji_symbol_count", "mean"),

        avg_positive_word_count=("positive_word_count", "mean"),
        avg_negative_word_count=("negative_word_count", "mean"),
        avg_network_expression_count=("network_expression_count", "mean"),
        avg_self_reference_count=("self_reference_count", "mean"),

        avg_positive_expression_ratio=(
            "positive_expression_ratio",
            "mean"
        ),
        avg_negative_expression_ratio=(
            "negative_expression_ratio",
            "mean"
        ),
        avg_emotion_expression_ratio=(
            "emotion_expression_ratio",
            "mean"
        ),
        avg_network_expression_ratio=(
            "network_expression_ratio",
            "mean"
        ),
        avg_self_reference_ratio=(
            "self_reference_ratio",
            "mean"
        ),

        favorite_food_review_count=(
            "has_favorite_foods",
            "sum"
        ),
        favorite_food_review_ratio=(
            "has_favorite_foods",
            "mean"
        ),

        complete_date_review_count=(
            "has_complete_date",
            "sum"
        ),
        complete_date_review_ratio=(
            "has_complete_date",
            "mean"
        )
    )

    # --------------------------------------------------------
    # 7. 商户探索程度
    # --------------------------------------------------------
    merchant_features = df.groupby("reviewer").agg(
        merchant_count=("merchant", "nunique")
    )

    # 评论数越多，但餐厅数不一定越多
    # 该比例越高，表示用户更倾向尝试不同商户
    merchant_features["merchant_exploration_ratio"] = (
        merchant_features["merchant_count"]
        / user_features["review_count"]
    )

    # --------------------------------------------------------
    # 8. 时间活跃特征
    # --------------------------------------------------------
    time_features = df.groupby("reviewer").agg(
        active_calendar_month_count=(
            "review_year_month",
            "nunique"
        ),
        review_month_count=(
            "review_month",
            "nunique"
        ),
        first_review_date=(
            "review_date_dt",
            "min"
        ),
        last_review_date=(
            "review_date_dt",
            "max"
        )
    )

    time_features["active_day_span"] = (
        time_features["last_review_date"]
        - time_features["first_review_date"]
    ).dt.days

    # 仅保留数值特征，日期字段另存但不参与后续聚类
    time_features = time_features.drop(
        columns=[
            "first_review_date",
            "last_review_date"
        ]
    )

    # --------------------------------------------------------
    # 9. 合并为最终用户画像表
    # --------------------------------------------------------
    user_features = (
        user_features
        .join(merchant_features, how="left")
        .join(time_features, how="left")
        .reset_index()
    )

    # 语言复杂度代理指标：
    # 后续聚类前会进行标准化，这里先保留原始可解释特征。
    user_features["language_complexity_proxy"] = (
        user_features["avg_sentence_length"]
        * user_features["avg_vocabulary_diversity"]
    )

    # 情绪表达代理指标
    user_features["emotional_expression_proxy"] = (
        user_features["avg_emotion_expression_ratio"]
    )

    # 网络化表达代理指标
    user_features["network_style_proxy"] = (
        user_features["avg_network_expression_ratio"]
    )

    # 标记是否进入聚类样本
    user_features["is_cluster_candidate"] = (
        user_features["review_count"]
        >= MIN_REVIEWS_FOR_CLUSTER
    ).astype(int)

    # --------------------------------------------------------
    # 10. 保存所有用户特征
    # --------------------------------------------------------
    all_users_file = (
        PROCESSED_DIR
        / "user_profile_features_all.csv"
    )

    user_features.to_csv(
        all_users_file,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11. 保存聚类候选用户
    # --------------------------------------------------------
    cluster_candidates = user_features.loc[
        user_features["is_cluster_candidate"] == 1
    ].copy()

    candidate_file = (
        PROCESSED_DIR
        / "user_profile_cluster_candidates.csv"
    )

    cluster_candidates.to_csv(
        candidate_file,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 12. 输出特征统计摘要
    # --------------------------------------------------------
    summary_df = build_user_feature_summary(
        user_features
    )

    summary_file = (
        TABLE_DIR
        / "user_feature_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 13. 用户评论数量分布
    # --------------------------------------------------------
    review_count_distribution = pd.cut(
        user_features["review_count"],
        bins=[0, 1, 2, 4, 9, 19, np.inf],
        labels=[
            "1条评论",
            "2条评论",
            "3-4条评论",
            "5-9条评论",
            "10-19条评论",
            "20条及以上评论"
        ]
    ).value_counts().sort_index()

    review_count_distribution = (
        review_count_distribution
        .reset_index()
    )

    review_count_distribution.columns = [
        "评论数量区间",
        "用户数量"
    ]

    review_count_file = (
        TABLE_DIR
        / "user_review_count_distribution.csv"
    )

    review_count_distribution.to_csv(
        review_count_file,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 14. 输出总体统计
    # --------------------------------------------------------
    statistics_df = pd.DataFrame([
        {
            "指标": "清洗后评论总数",
            "数值": len(df)
        },
        {
            "指标": "全部用户数",
            "数值": user_features["reviewer"].nunique()
        },
        {
            "指标": "聚类候选用户数（评论数≥3）",
            "数值": len(cluster_candidates)
        },
        {
            "指标": "聚类候选用户比例(%)",
            "数值": round(
                len(cluster_candidates)
                / len(user_features)
                * 100,
                2
            )
        },
        {
            "指标": "全体用户平均评论数",
            "数值": round(
                user_features["review_count"].mean(),
                2
            )
        },
        {
            "指标": "全体用户平均评分",
            "数值": round(
                user_features["avg_rating"].mean(),
                3
            )
        },
        {
            "指标": "全体用户平均消费金额",
            "数值": round(
                user_features["avg_price"].mean(),
                2
            )
        },
        {
            "指标": "总体价格中位数",
            "数值": round(
                global_price_median,
                2
            )
        }
    ])

    statistics_file = (
        TABLE_DIR
        / "user_feature_engineering_statistics.csv"
    )

    statistics_df.to_csv(
        statistics_file,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 15. 写入文字报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "user_feature_engineering_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(
            "大众点评用户画像项目：第三阶段用户特征工程报告\n"
        )
        file.write("=" * 78 + "\n")
        file.write(
            f"评论总数：{len(df):,}\n"
        )
        file.write(
            f"全部用户数：{user_features['reviewer'].nunique():,}\n"
        )
        file.write(
            f"聚类候选用户数（评论数≥{MIN_REVIEWS_FOR_CLUSTER}）："
            f"{len(cluster_candidates):,}\n"
        )
        file.write(
            f"总体价格中位数：{global_price_median:.2f}\n\n"
        )

        file.write("主要用户画像维度：\n")
        file.write("1. 消费行为：平均消费、最高消费、高消费比例\n")
        file.write("2. 评分习惯：平均评分、评分波动、高低评分比例\n")
        file.write("3. 活跃程度：评论数量、活跃月份、评论时间跨度\n")
        file.write("4. 商户探索：不同餐厅数量、餐厅探索比例\n")
        file.write("5. 互动表现：点赞量、回复量\n")
        file.write("6. 文本风格：评论长度、句长、词汇多样性\n")
        file.write("7. 表达倾向：情绪表达、网络化表达、自我指向表达\n")
        file.write("8. 菜品偏好：喜欢菜品填写频率\n\n")

        file.write("说明：\n")
        file.write(
            "语言复杂度、网络化表达和情绪表达均作为群体画像的"
            "代理特征，不作为对个人真实年龄、性别或教育背景的"
            "确定性判断。\n"
        )

    # --------------------------------------------------------
    # 16. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 78)
    print("✓ 用户级特征工程完成")
    print("=" * 78)

    print(f"全部用户数：{user_features['reviewer'].nunique():,}")
    print(
        f"聚类候选用户数（评论数≥{MIN_REVIEWS_FOR_CLUSTER}）："
        f"{len(cluster_candidates):,}"
    )
    print(
        f"总体价格中位数：{global_price_median:.2f}"
    )

    print("\n生成文件：")
    print(f"1. 全部用户画像表：{all_users_file}")
    print(f"2. 聚类候选用户表：{candidate_file}")
    print(f"3. 用户特征统计摘要：{summary_file}")
    print(f"4. 用户评论数量分布：{review_count_file}")
    print(f"5. 特征工程统计表：{statistics_file}")
    print(f"6. 特征工程文字报告：{report_file}")


if __name__ == "__main__":
    main()