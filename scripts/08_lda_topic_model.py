from pathlib import Path
import json
import re

import jieba
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from tqdm import tqdm

from gensim import corpora
from gensim.models import CoherenceModel, LdaModel


# ============================================================
# 大众点评用户画像项目
# 第八阶段：LDA 用户兴趣主题挖掘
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

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

for directory in [
    PROCESSED_DIR,
    MODEL_DIR,
    TABLE_DIR,
    FIGURE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. 参数配置
# ============================================================

RANDOM_STATE = 42

# 每个用户群体最多抽取多少条评论。
# 四类群体最多共使用 32,000 条评论，兼顾速度与代表性。
MAX_DOCUMENTS_PER_CLUSTER = 8000

# 主题数候选范围
TOPIC_CANDIDATES = [4, 5, 6]

# LDA 训练参数
DIAGNOSTIC_PASSES = 4
FINAL_PASSES = 8
ITERATIONS = 100

# 字典过滤参数
NO_BELOW = 10
NO_ABOVE = 0.55
KEEP_N = 12000

# 每个主题展示的关键词数量
TOP_WORD_COUNT = 15

# 计算 Coherence Score 时使用的文本数量
COHERENCE_SAMPLE_SIZE = 6000


# ============================================================
# 2. 中文停用词与餐饮领域词典
# ============================================================

STOPWORDS = {
    "的", "了", "是", "在", "也", "都", "和", "就", "还",
    "很", "有", "我", "我们", "你", "你们", "他", "她",
    "他们", "它", "这", "那", "这个", "那个", "一个",
    "一些", "一下", "一点", "自己", "这里", "那里",
    "感觉", "觉得", "真的", "就是", "还是", "如果",
    "因为", "所以", "但是", "而且", "然后", "可以",
    "没有", "不是", "不会", "已经", "比较", "非常",
    "挺", "超级", "特别", "可能", "时候", "地方",
    "东西", "店里", "店家", "餐厅", "饭店", "店",
    "吃", "去", "来", "点", "份", "个", "次",
    "里面", "外面", "今天", "昨天", "朋友", "大家",
    "总体", "总体来说", "服务员", "老板", "评论",
    "大众点评", "点评", "广州", "粤菜", "好吃",
    "不错", "喜欢", "推荐", "很好", "一般", "不错",
    "哈哈", "哈哈哈", "哈哈哈哈", "真的很", "感觉很",
    "一下子", "一个人", "两个人", "这家店", "这家",
    "他们家", "我们家", "第一次", "下次", "每次",
    "应该", "完全", "其实", "真的", "确实", "比较",
    "感觉到", "总体上", "总体而言", "这么", "那么",
}

CUSTOM_TERMS = [
    "性价比",
    "服务态度",
    "服务员",
    "用餐环境",
    "环境卫生",
    "排队等位",
    "朋友聚餐",
    "家庭聚餐",
    "商务宴请",
    "下午茶",
    "早茶",
    "人均消费",
    "停车位",
    "菜品",
    "出品",
    "分量",
    "口味",
    "装修",
    "氛围",
    "拍照",
    "打卡",
    "新鲜",
    "烧鹅",
    "虾饺",
    "肠粉",
    "煲仔饭",
    "脆皮猪手",
    "金沙红米肠",
    "豉油皇鹅肠",
    "红烧乳鸽",
    "盐焗乳鸽",
    "海鲜",
    "甜品",
    "乳鸽",
    "叉烧",
    "点心",
]


def configure_chinese_font():
    """
    设置 Windows 中文字体，避免图表中文乱码。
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


def register_custom_terms():
    """
    将餐饮领域常见复合词加入 jieba。
    """
    for term in CUSTOM_TERMS:
        jieba.add_word(term)


def normalize_text(value) -> str:
    """
    基础文本清洗。
    """
    if pd.isna(value):
        return ""

    text = str(value)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


def is_valid_token(token: str) -> bool:
    """
    判断分词结果是否保留。
    """
    token = token.strip()

    if len(token) < 2:
        return False

    if token in STOPWORDS:
        return False

    # 纯数字没有主题分析价值
    if token.isdigit():
        return False

    # 保留中文、英文、数字混合词
    if not re.search(r"[\u4e00-\u9fffA-Za-z]", token):
        return False

    return True


def tokenize_document(content_review: str, favorite_foods: str) -> list[str]:
    """
    将评论文本和 Favorite_foods 拼接后进行分词。

    这样既利用了评论中对服务、环境、价格等体验的表达，
    也利用了用户主动填写的菜品偏好信息。
    """
    review_text = normalize_text(content_review)
    food_text = normalize_text(favorite_foods)

    combined_text = f"{review_text} {food_text}".strip()

    if not combined_text:
        return []

    tokens = jieba.lcut(combined_text)

    valid_tokens = [
        token.strip()
        for token in tokens
        if is_valid_token(token)
    ]

    return valid_tokens


def build_balanced_sample(
    reviews_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    按群体均衡抽样，避免最大群体主导主题模型。
    """
    sampled_groups = []
    statistics_rows = []

    for cluster_id in sorted(reviews_df["cluster"].unique()):
        group_df = reviews_df.loc[
            reviews_df["cluster"] == cluster_id
        ].copy()

        sample_size = min(
            MAX_DOCUMENTS_PER_CLUSTER,
            len(group_df),
        )

        sampled_group = group_df.sample(
            n=sample_size,
            random_state=RANDOM_STATE + int(cluster_id),
        )

        sampled_groups.append(sampled_group)

        statistics_rows.append({
            "cluster": int(cluster_id),
            "群体名称": group_df["cluster_profile_name"].iloc[0],
            "该群体原始评论数": len(group_df),
            "LDA抽样评论数": sample_size,
            "抽样比例(%)": round(
                sample_size / len(group_df) * 100,
                2,
            ),
        })

    sampled_df = pd.concat(
        sampled_groups,
        ignore_index=True,
    )

    sample_statistics_df = pd.DataFrame(
        statistics_rows
    )

    return sampled_df, sample_statistics_df


def train_lda_model(
    corpus,
    dictionary,
    num_topics: int,
    passes: int,
) -> LdaModel:
    """
    训练 LDA 模型。
    """
    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=RANDOM_STATE,
        chunksize=1500,
        passes=passes,
        iterations=ITERATIONS,
        alpha="auto",
        eta="auto",
        minimum_probability=0.0,
        eval_every=None,
    )

    return model


def save_coherence_plot(
    diagnostic_df: pd.DataFrame,
    output_file: Path,
):
    """
    保存不同主题数的 Coherence Score 图。
    """
    plt.figure(figsize=(8, 5))

    plt.plot(
        diagnostic_df["主题数量"],
        diagnostic_df["CoherenceScore"],
        marker="o",
    )

    plt.xticks(diagnostic_df["主题数量"])
    plt.xlabel("主题数量")
    plt.ylabel("Coherence Score")
    plt.title("不同主题数量的 LDA 一致性得分")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_cluster_topic_distribution_plot(
    distribution_df: pd.DataFrame,
    topic_count: int,
    output_file: Path,
):
    """
    保存不同用户群体的主题偏好堆叠柱状图。
    """
    plot_df = distribution_df.copy()

    # 注意：
    # groupby 后的真实字段名是 cluster_profile_name，
    # 不使用中文字段名，避免 Pandas itertuples 属性访问报错。
    labels = [
        f"群体 {int(row['cluster'])}\n{row['cluster_profile_name']}"
        for _, row in plot_df.iterrows()
    ]

    topic_columns = [
        f"topic_{topic_id}_probability"
        for topic_id in range(topic_count)
    ]

    bottom = np.zeros(len(plot_df))

    plt.figure(figsize=(11, 6))

    for topic_id, column in enumerate(topic_columns):
        values = plot_df[column].to_numpy()

        plt.bar(
            labels,
            values,
            bottom=bottom,
            label=f"主题 {topic_id}",
        )

        bottom += values

    plt.xlabel("用户群体")
    plt.ylabel("平均主题概率")
    plt.title("不同用户群体的 LDA 兴趣主题分布")
    plt.legend(title="主题编号")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_topic_keyword_bar_chart(
    topic_detail_df: pd.DataFrame,
    topic_id: int,
    output_file: Path,
):
    """
    保存单个主题的关键词权重柱状图。
    """
    plot_df = topic_detail_df.loc[
        topic_detail_df["topic_id"] == topic_id
    ].copy()

    plot_df = plot_df.sort_values(
        by="关键词权重",
        ascending=True,
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        plot_df["关键词"],
        plot_df["关键词权重"],
    )

    plt.xlabel("关键词权重")
    plt.ylabel("关键词")
    plt.title(f"LDA 主题 {topic_id} 的关键词")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def main():
    configure_chinese_font()
    register_custom_terms()

    print("=" * 84)
    print("大众点评用户画像项目：第八阶段 LDA 用户兴趣主题挖掘")
    print("=" * 84)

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
            + "\n\n请确认已完成数据清洗和群体标签命名。"
        )

    # --------------------------------------------------------
    # 1. 读取评论数据和已标记用户数据
    # --------------------------------------------------------
    print("\n正在读取评论数据与用户聚类标签……")

    reviews_df = pd.read_csv(
        CLEANED_REVIEWS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    users_df = pd.read_csv(
        LABELED_USERS_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    user_cluster_map = users_df[
        [
            "reviewer",
            "cluster",
            "cluster_profile_name",
            "cluster_display_name",
        ]
    ].drop_duplicates(subset=["reviewer"])

    reviews_df = reviews_df.merge(
        user_cluster_map,
        on="reviewer",
        how="inner",
    )

    reviews_df["cluster"] = reviews_df["cluster"].astype(int)

    print(f"进入 LDA 的稳定用户评论数：{len(reviews_df):,}")
    print(f"涉及用户群体数：{reviews_df['cluster'].nunique()}")

    # --------------------------------------------------------
    # 2. 分群体均衡抽样
    # --------------------------------------------------------
    sampled_df, sample_statistics_df = build_balanced_sample(
        reviews_df
    )

    sample_statistics_file = (
        TABLE_DIR
        / "lda_sampling_statistics.csv"
    )

    sample_statistics_df.to_csv(
        sample_statistics_file,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nLDA 分群体抽样情况：")
    print(sample_statistics_df.to_string(index=False))

    # --------------------------------------------------------
    # 3. 中文分词
    # --------------------------------------------------------
    print("\n开始进行中文分词与停用词过滤……")
    print("提示：本步骤需要几分钟，请不要关闭终端。")

    tokenized_documents = []

    for row in tqdm(
        sampled_df[
            ["content_clean", "favorite_foods_clean"]
        ].itertuples(index=False),
        total=len(sampled_df),
        desc="LDA文本分词",
    ):
        tokens = tokenize_document(
            content_review=row.content_clean,
            favorite_foods=row.favorite_foods_clean,
        )

        tokenized_documents.append(tokens)

    token_count_series = pd.Series(
        [len(tokens) for tokens in tokenized_documents],
        index=sampled_df.index,
    )

    valid_text_mask = token_count_series >= 5

    sampled_df = sampled_df.loc[
        valid_text_mask
    ].copy().reset_index(drop=True)

    tokenized_documents = [
        tokens
        for tokens, is_valid in zip(
            tokenized_documents,
            valid_text_mask.tolist(),
        )
        if is_valid
    ]

    if len(tokenized_documents) == 0:
        raise RuntimeError(
            "经过文本过滤后没有可用于 LDA 的文档。"
        )

    print(
        f"有效 LDA 文档数量：{len(tokenized_documents):,}"
    )

    # --------------------------------------------------------
    # 4. 构建词典和语料库
    # --------------------------------------------------------
    print("\n正在构建 LDA 字典与词袋语料库……")

    dictionary = corpora.Dictionary(tokenized_documents)

    dictionary.filter_extremes(
        no_below=NO_BELOW,
        no_above=NO_ABOVE,
        keep_n=KEEP_N,
    )

    corpus = [
        dictionary.doc2bow(tokens)
        for tokens in tokenized_documents
    ]

    valid_corpus_indices = [
        index
        for index, bow in enumerate(corpus)
        if len(bow) > 0
    ]

    sampled_df = sampled_df.iloc[
        valid_corpus_indices
    ].copy().reset_index(drop=True)

    tokenized_documents = [
        tokenized_documents[index]
        for index in valid_corpus_indices
    ]

    corpus = [
        corpus[index]
        for index in valid_corpus_indices
    ]

    if not corpus:
        raise RuntimeError(
            "词典过滤后没有有效语料。"
            "请适当降低 NO_BELOW 或提高 NO_ABOVE。"
        )

    print(f"最终有效文档数量：{len(corpus):,}")
    print(f"最终词典词汇数量：{len(dictionary):,}")

    # --------------------------------------------------------
    # 5. 保存 LDA 样本与分词结果
    # --------------------------------------------------------
    sampled_df["lda_tokens"] = [
        " ".join(tokens)
        for tokens in tokenized_documents
    ]

    lda_sample_file = (
        PROCESSED_DIR
        / "lda_balanced_review_sample.csv"
    )

    sampled_df.to_csv(
        lda_sample_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 6. 使用 Coherence Score 选择主题数
    # --------------------------------------------------------
    coherence_sample_size = min(
        COHERENCE_SAMPLE_SIZE,
        len(tokenized_documents),
    )

    rng = np.random.default_rng(RANDOM_STATE)

    coherence_indices = rng.choice(
        len(tokenized_documents),
        size=coherence_sample_size,
        replace=False,
    )

    coherence_texts = [
        tokenized_documents[index]
        for index in coherence_indices
    ]

    print("\n开始测试不同主题数量……")
    print(f"候选主题数：{TOPIC_CANDIDATES}")
    print(f"Coherence 抽样文本数：{coherence_sample_size:,}")

    diagnostic_rows = []

    for topic_count in TOPIC_CANDIDATES:
        print(f"正在训练诊断模型：主题数 = {topic_count}")

        diagnostic_model = train_lda_model(
            corpus=corpus,
            dictionary=dictionary,
            num_topics=topic_count,
            passes=DIAGNOSTIC_PASSES,
        )

        coherence_model = CoherenceModel(
            model=diagnostic_model,
            texts=coherence_texts,
            dictionary=dictionary,
            coherence="c_v",
            processes=1,
        )

        coherence_score = coherence_model.get_coherence()

        log_perplexity = diagnostic_model.log_perplexity(
            corpus
        )

        diagnostic_rows.append({
            "主题数量": topic_count,
            "CoherenceScore": round(
                float(coherence_score),
                6,
            ),
            "LogPerplexity": round(
                float(log_perplexity),
                6,
            ),
        })

    diagnostic_df = pd.DataFrame(diagnostic_rows)

    diagnostic_file = (
        TABLE_DIR
        / "lda_topic_number_diagnostics.csv"
    )

    diagnostic_df.to_csv(
        diagnostic_file,
        index=False,
        encoding="utf-8-sig",
    )

    save_coherence_plot(
        diagnostic_df=diagnostic_df,
        output_file=(
            FIGURE_DIR
            / "lda_coherence_score_curve.png"
        ),
    )

    recommended_topic_count = int(
        diagnostic_df.sort_values(
            by=["CoherenceScore", "主题数量"],
            ascending=[False, True],
        ).iloc[0]["主题数量"]
    )

    print(
        f"\n根据 Coherence Score，推荐主题数量："
        f"{recommended_topic_count}"
    )

    # --------------------------------------------------------
    # 7. 训练最终 LDA 模型
    # --------------------------------------------------------
    print("\n正在训练最终 LDA 模型……")

    final_lda_model = train_lda_model(
        corpus=corpus,
        dictionary=dictionary,
        num_topics=recommended_topic_count,
        passes=FINAL_PASSES,
    )

    final_coherence_model = CoherenceModel(
        model=final_lda_model,
        texts=coherence_texts,
        dictionary=dictionary,
        coherence="c_v",
        processes=1,
    )

    final_coherence_score = float(
        final_coherence_model.get_coherence()
    )

    final_log_perplexity = float(
        final_lda_model.log_perplexity(corpus)
    )

    # --------------------------------------------------------
    # 8. 输出主题关键词
    # --------------------------------------------------------
    topic_summary_rows = []
    topic_detail_rows = []

    for topic_id in range(recommended_topic_count):
        topic_terms = final_lda_model.show_topic(
            topic_id,
            topn=TOP_WORD_COUNT,
        )

        keywords = []

        for rank, (word, weight) in enumerate(
            topic_terms,
            start=1,
        ):
            keywords.append(word)

            topic_detail_rows.append({
                "topic_id": topic_id,
                "主题名称": f"主题 {topic_id}",
                "关键词排名": rank,
                "关键词": word,
                "关键词权重": round(float(weight), 8),
            })

        topic_summary_rows.append({
            "topic_id": topic_id,
            "主题名称": f"主题 {topic_id}",
            "主题关键词": "、".join(keywords),
        })

    topic_summary_df = pd.DataFrame(
        topic_summary_rows
    )

    topic_detail_df = pd.DataFrame(
        topic_detail_rows
    )

    topic_summary_file = (
        TABLE_DIR
        / "lda_topic_summary.csv"
    )

    topic_detail_file = (
        TABLE_DIR
        / "lda_topic_keyword_detail.csv"
    )

    topic_summary_df.to_csv(
        topic_summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    topic_detail_df.to_csv(
        topic_detail_file,
        index=False,
        encoding="utf-8-sig",
    )

    for topic_id in range(recommended_topic_count):
        save_topic_keyword_bar_chart(
            topic_detail_df=topic_detail_df,
            topic_id=topic_id,
            output_file=(
                FIGURE_DIR
                / f"lda_topic_{topic_id}_keywords.png"
            ),
        )

    # --------------------------------------------------------
    # 9. 计算每条评论的主题概率
    # --------------------------------------------------------
    print("\n正在计算每条评论的主题概率……")

    topic_probability_matrix = np.zeros(
        (
            len(corpus),
            recommended_topic_count,
        )
    )

    for document_index, bow in enumerate(corpus):
        topic_distribution = final_lda_model.get_document_topics(
            bow,
            minimum_probability=0.0,
        )

        for topic_id, probability in topic_distribution:
            topic_probability_matrix[
                document_index,
                topic_id,
            ] = probability

    dominant_topic_ids = topic_probability_matrix.argmax(axis=1)
    dominant_topic_probabilities = topic_probability_matrix.max(
        axis=1
    )

    document_topic_df = sampled_df[
        [
            "review_id",
            "reviewer",
            "merchant",
            "cluster",
            "cluster_profile_name",
            "cluster_display_name",
            "content_clean",
            "favorite_foods_clean",
        ]
    ].copy()

    document_topic_df["dominant_topic_id"] = dominant_topic_ids
    document_topic_df["dominant_topic_name"] = (
        "主题 "
        + document_topic_df["dominant_topic_id"].astype(str)
    )
    document_topic_df[
        "dominant_topic_probability"
    ] = dominant_topic_probabilities.round(6)

    for topic_id in range(recommended_topic_count):
        document_topic_df[
            f"topic_{topic_id}_probability"
        ] = topic_probability_matrix[:, topic_id].round(6)

    document_topic_file = (
        PROCESSED_DIR
        / "lda_document_topic_results.csv"
    )

    document_topic_df.to_csv(
        document_topic_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 10. 计算不同用户群体的主题偏好
    # --------------------------------------------------------
    topic_probability_columns = [
        f"topic_{topic_id}_probability"
        for topic_id in range(recommended_topic_count)
    ]

    cluster_topic_distribution_df = (
        document_topic_df
        .groupby(
            [
                "cluster",
                "cluster_profile_name",
            ]
        )[topic_probability_columns]
        .mean()
        .reset_index()
    )

    cluster_topic_distribution_df[
        "dominant_interest_topic_id"
    ] = (
        cluster_topic_distribution_df[
            topic_probability_columns
        ]
        .to_numpy()
        .argmax(axis=1)
    )

    cluster_topic_distribution_df[
        "dominant_interest_topic"
    ] = (
        "主题 "
        + cluster_topic_distribution_df[
            "dominant_interest_topic_id"
        ].astype(str)
    )

    cluster_topic_distribution_df[
        "dominant_interest_probability"
    ] = cluster_topic_distribution_df.apply(
        lambda row: row[
            f"topic_{int(row['dominant_interest_topic_id'])}_probability"
        ],
        axis=1,
    ).round(6)

    cluster_topic_distribution_file = (
        TABLE_DIR
        / "cluster_topic_distribution.csv"
    )

    cluster_topic_distribution_df.to_csv(
        cluster_topic_distribution_file,
        index=False,
        encoding="utf-8-sig",
    )

    save_cluster_topic_distribution_plot(
        distribution_df=cluster_topic_distribution_df,
        topic_count=recommended_topic_count,
        output_file=(
            FIGURE_DIR
            / "cluster_lda_topic_distribution.png"
        ),
    )

    # --------------------------------------------------------
    # 11. 提取每个主题的代表性评论
    # --------------------------------------------------------
    representative_reviews = []

    for topic_id in range(recommended_topic_count):
        topic_column = f"topic_{topic_id}_probability"

        top_reviews = (
            document_topic_df
            .sort_values(
                by=topic_column,
                ascending=False,
            )
            .head(5)
            .copy()
        )

        top_reviews["representative_topic_id"] = topic_id
        top_reviews["representative_topic_name"] = (
            f"主题 {topic_id}"
        )
        top_reviews["representative_probability"] = (
            top_reviews[topic_column]
        )

        representative_reviews.append(
            top_reviews[
                [
                    "representative_topic_id",
                    "representative_topic_name",
                    "representative_probability",
                    "cluster",
                    "cluster_profile_name",
                    "merchant",
                    "content_clean",
                    "favorite_foods_clean",
                ]
            ]
        )

    representative_reviews_df = pd.concat(
        representative_reviews,
        ignore_index=True,
    )

    representative_reviews_file = (
        TABLE_DIR
        / "lda_representative_reviews.csv"
    )

    representative_reviews_df.to_csv(
        representative_reviews_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 12. 保存模型和元数据
    # --------------------------------------------------------
    lda_model_file = (
        MODEL_DIR
        / "lda_user_interest_model.gensim"
    )

    dictionary_file = (
        MODEL_DIR
        / "lda_user_interest_dictionary.gensim"
    )

    metadata_file = (
        MODEL_DIR
        / "lda_user_interest_metadata.json"
    )

    final_lda_model.save(str(lda_model_file))
    dictionary.save(str(dictionary_file))

    metadata = {
        "recommended_topic_count": recommended_topic_count,
        "random_state": RANDOM_STATE,
        "sampled_document_count": len(document_topic_df),
        "dictionary_size": len(dictionary),
        "final_coherence_score": round(final_coherence_score, 6),
        "final_log_perplexity": round(final_log_perplexity, 6),
        "topic_candidates": TOPIC_CANDIDATES,
        "max_documents_per_cluster": MAX_DOCUMENTS_PER_CLUSTER,
    }

    with open(
        metadata_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # 13. 输出统计报告
    # --------------------------------------------------------
    statistics_df = pd.DataFrame([
        {
            "指标": "进入LDA的稳定用户评论数",
            "数值": len(reviews_df),
        },
        {
            "指标": "LDA均衡抽样评论数",
            "数值": len(document_topic_df),
        },
        {
            "指标": "最终有效词典词汇数",
            "数值": len(dictionary),
        },
        {
            "指标": "最终主题数量",
            "数值": recommended_topic_count,
        },
        {
            "指标": "最终CoherenceScore",
            "数值": round(final_coherence_score, 6),
        },
        {
            "指标": "最终LogPerplexity",
            "数值": round(final_log_perplexity, 6),
        },
    ])

    statistics_file = (
        TABLE_DIR
        / "lda_topic_model_statistics.csv"
    )

    statistics_df.to_csv(
        statistics_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 14. 输出文字报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "lda_topic_model_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(
            "大众点评用户画像项目：LDA 用户兴趣主题挖掘报告\n"
        )
        file.write("=" * 84 + "\n")
        file.write(
            f"进入 LDA 的稳定用户评论数：{len(reviews_df):,}\n"
        )
        file.write(
            f"LDA 均衡抽样评论数：{len(document_topic_df):,}\n"
        )
        file.write(
            f"词典词汇数：{len(dictionary):,}\n"
        )
        file.write(
            f"最终主题数量：{recommended_topic_count}\n"
        )
        file.write(
            f"最终 Coherence Score：{final_coherence_score:.6f}\n"
        )
        file.write(
            f"最终 Log Perplexity：{final_log_perplexity:.6f}\n\n"
        )

        file.write("主题数诊断结果：\n")
        file.write(
            diagnostic_df.to_string(index=False)
        )

        file.write("\n\n最终主题关键词：\n")
        file.write(
            topic_summary_df.to_string(index=False)
        )

        file.write("\n\n不同用户群体的主题偏好分布：\n")
        file.write(
            cluster_topic_distribution_df.to_string(
                index=False
            )
        )

        file.write("\n\n方法说明：\n")
        file.write(
            "主题模型输入由评论文本 Content_review 与用户主动填写的 "
            "Favorite_foods 字段共同构成。为避免最大用户群体主导模型，"
            "对四类用户群体分别进行上限均衡抽样。"
        )

    # --------------------------------------------------------
    # 15. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 84)
    print("✓ LDA 用户兴趣主题挖掘完成")
    print("=" * 84)

    print(f"最终有效文档数：{len(document_topic_df):,}")
    print(f"最终词典词汇数：{len(dictionary):,}")
    print(f"最终主题数量：{recommended_topic_count}")
    print(f"最终 Coherence Score：{final_coherence_score:.6f}")
    print(f"最终 Log Perplexity：{final_log_perplexity:.6f}")

    print("\n主题数诊断结果：")
    print(diagnostic_df.to_string(index=False))

    print("\n最终主题关键词：")
    print(topic_summary_df.to_string(index=False))

    print("\n各用户群体主题偏好：")
    print(
        cluster_topic_distribution_df.to_string(
            index=False
        )
    )

    print("\n最重要的生成文件：")
    print(f"1. 主题数诊断表：{diagnostic_file}")
    print(f"2. 最终主题摘要：{topic_summary_file}")
    print(f"3. 主题关键词明细：{topic_detail_file}")
    print(f"4. 文档主题结果：{document_topic_file}")
    print(f"5. 群体主题偏好表：{cluster_topic_distribution_file}")
    print(f"6. 代表性评论：{representative_reviews_file}")
    print(f"7. 最终LDA模型：{lda_model_file}")
    print(
        "8. Coherence 图："
        f"{FIGURE_DIR / 'lda_coherence_score_curve.png'}"
    )
    print(
        "9. 群体主题分布图："
        f"{FIGURE_DIR / 'cluster_lda_topic_distribution.png'}"
    )


if __name__ == "__main__":
    main()