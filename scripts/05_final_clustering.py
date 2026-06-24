from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


# ============================================================
# 大众点评用户画像项目
# 第五阶段：最终 K-Means 聚类与群体画像生成
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "user_profile_cluster_candidates.csv"
)

PREPROCESSOR_FILE = (
    PROJECT_ROOT
    / "models"
    / "cluster_preprocessor.pkl"
)

TRANSFORMATION_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "cluster_feature_transformation_report.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

for directory in [PROCESSED_DIR, MODEL_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 聚类参数
# ------------------------------------------------------------

FINAL_K = 4
RANDOM_STATE = 42
SILHOUETTE_SAMPLE_SIZE = 10000


# ------------------------------------------------------------
# 用于展示群体画像的补充特征
# avg_price 没有参与聚类，但会用于解释群体消费水平
# ------------------------------------------------------------

PROFILE_FEATURES = [
    "review_count",
    "avg_rating",
    "rating_std",
    "avg_taste_score",
    "avg_environment_score",
    "avg_service_score",
    "avg_price",
    "merchant_count",
    "merchant_exploration_ratio",
    "avg_text_char_count",
    "avg_sentence_length",
    "avg_vocabulary_diversity",
    "avg_emotion_expression_ratio",
    "avg_network_expression_ratio",
    "favorite_food_review_ratio",
    "avg_thumbs_up",
    "active_calendar_month_count",
]

PROFILE_FEATURE_NAMES_CN = {
    "review_count": "平均评论数量",
    "avg_rating": "平均整体评分",
    "rating_std": "评分波动程度",
    "avg_taste_score": "平均味道评分",
    "avg_environment_score": "平均环境评分",
    "avg_service_score": "平均服务评分",
    "avg_price": "平均消费金额",
    "merchant_count": "不同餐厅数量",
    "merchant_exploration_ratio": "餐厅探索比例",
    "avg_text_char_count": "平均评论长度",
    "avg_sentence_length": "平均句长",
    "avg_vocabulary_diversity": "平均词汇多样性",
    "avg_emotion_expression_ratio": "情绪表达倾向",
    "avg_network_expression_ratio": "网络化表达倾向",
    "favorite_food_review_ratio": "喜欢菜品填写比例",
    "avg_thumbs_up": "平均获赞数量",
    "active_calendar_month_count": "活跃自然月数量",
}

# 雷达图不宜放太多维度，挑选最有解释性的 9 项
RADAR_FEATURES = [
    "review_count",
    "avg_rating",
    "avg_price",
    "merchant_exploration_ratio",
    "avg_text_char_count",
    "avg_vocabulary_diversity",
    "avg_emotion_expression_ratio",
    "favorite_food_review_ratio",
    "active_calendar_month_count",
]


def configure_chinese_font():
    """
    设置 Windows 中文字体，避免 matplotlib 图表乱码。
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


def prepare_features(
    df: pd.DataFrame,
    feature_names: list[str],
    feature_config: dict,
    transformation_report: pd.DataFrame,
) -> pd.DataFrame:
    """
    按照第四阶段已经确定的规则处理特征：
    1. 数值转换
    2. 对数变换
    3. 1% 至 99% 缩尾
    """
    prepared_df = df[feature_names].copy()

    transformation_report = transformation_report.set_index(
        "特征名称"
    )

    for feature in feature_names:
        prepared_df[feature] = pd.to_numeric(
            prepared_df[feature],
            errors="coerce",
        )

        prepared_df[feature] = prepared_df[feature].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        if feature_config[feature]["log_transform"]:
            prepared_df[feature] = np.log1p(
                prepared_df[feature].clip(lower=0)
            )

        lower_bound = transformation_report.loc[
            feature,
            "缩尾下界（1%分位）"
        ]

        upper_bound = transformation_report.loc[
            feature,
            "缩尾上界（99%分位）"
        ]

        prepared_df[feature] = prepared_df[feature].clip(
            lower=lower_bound,
            upper=upper_bound,
        )

    return prepared_df


def save_cluster_size_chart(
    cluster_size_df: pd.DataFrame,
    output_file: Path,
):
    """
    保存各用户群体规模柱状图。
    """
    plt.figure(figsize=(8, 5))

    plt.bar(
        cluster_size_df["群体名称"],
        cluster_size_df["用户数量"],
    )

    plt.xlabel("用户群体")
    plt.ylabel("用户数量")
    plt.title("不同用户群体的规模分布")

    for index, row in cluster_size_df.iterrows():
        plt.text(
            index,
            row["用户数量"],
            f"{int(row['用户数量']):,}\n{row['用户占比(%)']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_pca_scatter_plot(
    pca_df: pd.DataFrame,
    output_file: Path,
):
    """
    保存 PCA 二维聚类散点图。
    """
    plt.figure(figsize=(10, 7))

    for cluster_id in sorted(pca_df["cluster"].unique()):
        cluster_data = pca_df.loc[
            pca_df["cluster"] == cluster_id
        ]

        plt.scatter(
            cluster_data["pca_component_1"],
            cluster_data["pca_component_2"],
            s=8,
            alpha=0.45,
            label=f"群体 {cluster_id}",
        )

    plt.xlabel("主成分 1")
    plt.ylabel("主成分 2")
    plt.title("K-Means 用户群体聚类结果（PCA 二维投影）")
    plt.legend(title="用户群体")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_heatmap(
    profile_zscore: pd.DataFrame,
    output_file: Path,
):
    """
    生成群体特征 Z-score 热力图。
    值越高，说明该群体该特征高于总体平均水平。
    """
    heatmap_df = profile_zscore.copy()

    feature_columns = [
        column
        for column in heatmap_df.columns
        if column != "cluster"
    ]

    display_columns = [
        PROFILE_FEATURE_NAMES_CN[column]
        for column in feature_columns
    ]

    matrix = heatmap_df[feature_columns].to_numpy()

    plt.figure(figsize=(16, 5.5))

    image = plt.imshow(
        matrix,
        aspect="auto",
    )

    plt.colorbar(image, label="相对总体均值的标准化差异")

    plt.xticks(
        ticks=np.arange(len(display_columns)),
        labels=display_columns,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        ticks=np.arange(len(heatmap_df)),
        labels=[
            f"群体 {cluster_id}"
            for cluster_id in heatmap_df["cluster"]
        ],
    )

    plt.title("不同用户群体的特征差异热力图")

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            plt.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
            )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_radar_chart(
    radar_df: pd.DataFrame,
    output_file: Path,
):
    """
    生成不同用户群体的雷达图。

    雷达图使用各群体均值的 Min-Max 标准化结果，
    仅用于横向比较，不代表真实原始数值大小。
    """
    categories = [
        PROFILE_FEATURE_NAMES_CN[feature]
        for feature in RADAR_FEATURES
    ]

    values = radar_df[RADAR_FEATURES].to_numpy()

    angles = np.linspace(
        0,
        2 * np.pi,
        len(categories),
        endpoint=False,
    ).tolist()

    angles += angles[:1]

    figure, axis = plt.subplots(
        figsize=(9, 9),
        subplot_kw={"polar": True},
    )

    for _, row in radar_df.iterrows():
        group_values = row[RADAR_FEATURES].tolist()
        group_values += group_values[:1]

        axis.plot(
            angles,
            group_values,
            linewidth=2,
            label=f"群体 {int(row['cluster'])}",
        )

        axis.fill(
            angles,
            group_values,
            alpha=0.08,
        )

    axis.set_xticks(angles[:-1])
    axis.set_xticklabels(categories, fontsize=10)

    axis.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])

    axis.set_title(
        "不同用户群体的相对特征雷达图",
        pad=25,
    )

    axis.legend(
        loc="upper right",
        bbox_to_anchor=(1.25, 1.12),
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def create_cluster_interpretation_table(
    profile_raw: pd.DataFrame,
) -> pd.DataFrame:
    """
    根据群体特征均值生成辅助解释表。
    这只是数值参考，最终群体命名由后续人工分析完成。
    """
    result = profile_raw.copy()

    for feature in PROFILE_FEATURES:
        if feature not in result.columns:
            continue

        rank_column = f"{feature}_群体排名"

        result[rank_column] = (
            result[feature]
            .rank(
                ascending=False,
                method="min",
            )
            .astype(int)
        )

    return result


def main():
    configure_chinese_font()

    print("=" * 82)
    print("大众点评用户画像项目：第五阶段 最终 K-Means 聚类")
    print("=" * 82)

    required_files = [
        INPUT_FILE,
        PREPROCESSOR_FILE,
        TRANSFORMATION_FILE,
    ]

    missing_files = [
        str(file_path)
        for file_path in required_files
        if not file_path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "以下必要文件不存在，请先完成第四阶段：\n"
            + "\n".join(missing_files)
        )

    # --------------------------------------------------------
    # 1. 读取数据、预处理器和变换规则
    # --------------------------------------------------------
    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    preprocessor = joblib.load(PREPROCESSOR_FILE)

    feature_names = preprocessor["feature_names"]
    feature_config = preprocessor["feature_config"]
    imputer = preprocessor["imputer"]
    scaler = preprocessor["scaler"]

    transformation_report = pd.read_csv(
        TRANSFORMATION_FILE,
        encoding="utf-8-sig",
    )

    print(f"\n聚类用户数量：{len(df):,}")
    print(f"最终聚类数量 K：{FINAL_K}")
    print(f"聚类特征数量：{len(feature_names)}")

    # --------------------------------------------------------
    # 2. 按第四阶段规则准备特征
    # --------------------------------------------------------
    prepared_df = prepare_features(
        df=df,
        feature_names=feature_names,
        feature_config=feature_config,
        transformation_report=transformation_report,
    )

    x_imputed = imputer.transform(prepared_df)
    x_scaled = scaler.transform(x_imputed)

    # --------------------------------------------------------
    # 3. 最终 K-Means 训练
    # --------------------------------------------------------
    print("\n正在训练最终 K-Means 模型……")

    kmeans_model = KMeans(
        n_clusters=FINAL_K,
        random_state=RANDOM_STATE,
        n_init=50,
    )

    cluster_labels = kmeans_model.fit_predict(x_scaled)

    # --------------------------------------------------------
    # 4. 聚类质量指标
    # silhouette_score 使用 10,000 随机样本，避免 O(n²) 计算负担
    # --------------------------------------------------------
    sample_size = min(
        SILHOUETTE_SAMPLE_SIZE,
        len(x_scaled),
    )

    final_silhouette = silhouette_score(
        x_scaled,
        cluster_labels,
        sample_size=sample_size,
        random_state=RANDOM_STATE,
    )

    final_calinski_harabasz = calinski_harabasz_score(
        x_scaled,
        cluster_labels,
    )

    final_davies_bouldin = davies_bouldin_score(
        x_scaled,
        cluster_labels,
    )

    # --------------------------------------------------------
    # 5. PCA 降维，用于二维展示
    # --------------------------------------------------------
    print("正在进行 PCA 二维降维……")

    pca_model = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    pca_components = pca_model.fit_transform(x_scaled)

    # --------------------------------------------------------
    # 6. 写入每位用户的聚类标签
    # --------------------------------------------------------
    clustered_users = df.copy()

    clustered_users["cluster"] = cluster_labels
    clustered_users["cluster_name"] = (
        "群体 " + clustered_users["cluster"].astype(str)
    )

    clustered_users["pca_component_1"] = pca_components[:, 0]
    clustered_users["pca_component_2"] = pca_components[:, 1]

    clustered_users_file = (
        PROCESSED_DIR
        / "clustered_users_k4.csv"
    )

    clustered_users.to_csv(
        clustered_users_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 7. 群体规模统计
    # --------------------------------------------------------
    cluster_size_df = (
        clustered_users["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_size_df.columns = [
        "cluster",
        "用户数量",
    ]

    cluster_size_df["用户占比(%)"] = (
        cluster_size_df["用户数量"]
        / cluster_size_df["用户数量"].sum()
        * 100
    ).round(2)

    cluster_size_df["群体名称"] = (
        "群体 " + cluster_size_df["cluster"].astype(str)
    )

    cluster_size_df = cluster_size_df[
        [
            "cluster",
            "群体名称",
            "用户数量",
            "用户占比(%)",
        ]
    ]

    cluster_size_file = (
        TABLE_DIR
        / "cluster_size_distribution.csv"
    )

    cluster_size_df.to_csv(
        cluster_size_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 8. 群体原始特征均值表
    # --------------------------------------------------------
    available_profile_features = [
        feature
        for feature in PROFILE_FEATURES
        if feature in clustered_users.columns
    ]

    profile_raw = (
        clustered_users
        .groupby("cluster")[available_profile_features]
        .mean()
        .reset_index()
    )

    profile_raw["群体名称"] = (
        "群体 " + profile_raw["cluster"].astype(str)
    )

    profile_raw = profile_raw[
        ["cluster", "群体名称"] + available_profile_features
    ]

    profile_raw_file = (
        TABLE_DIR
        / "cluster_profile_raw_means.csv"
    )

    profile_raw.to_csv(
        profile_raw_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 9. 群体特征 Z-score 表
    # 值 > 0：群体高于总体均值
    # 值 < 0：群体低于总体均值
    # --------------------------------------------------------
    overall_mean = clustered_users[
        available_profile_features
    ].mean()

    overall_std = clustered_users[
        available_profile_features
    ].std().replace(0, np.nan)

    profile_zscore = profile_raw[
        ["cluster"] + available_profile_features
    ].copy()

    for feature in available_profile_features:
        profile_zscore[feature] = (
            profile_raw[feature] - overall_mean[feature]
        ) / overall_std[feature]

    profile_zscore_file = (
        TABLE_DIR
        / "cluster_profile_zscore.csv"
    )

    profile_zscore.to_csv(
        profile_zscore_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 10. 生成雷达图使用的 Min-Max 标准化数据
    # --------------------------------------------------------
    radar_available_features = [
        feature
        for feature in RADAR_FEATURES
        if feature in profile_raw.columns
    ]

    radar_df = profile_raw[
        ["cluster"] + radar_available_features
    ].copy()

    for feature in radar_available_features:
        min_value = radar_df[feature].min()
        max_value = radar_df[feature].max()

        if max_value == min_value:
            radar_df[feature] = 0.5
        else:
            radar_df[feature] = (
                radar_df[feature] - min_value
            ) / (max_value - min_value)

    radar_file = (
        TABLE_DIR
        / "cluster_radar_normalized.csv"
    )

    radar_df.to_csv(
        radar_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 11. 群体辅助解释表
    # --------------------------------------------------------
    interpretation_df = create_cluster_interpretation_table(
        profile_raw=profile_raw
    )

    interpretation_file = (
        TABLE_DIR
        / "cluster_profile_interpretation_reference.csv"
    )

    interpretation_df.to_csv(
        interpretation_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 12. 聚类评价指标表
    # --------------------------------------------------------
    evaluation_df = pd.DataFrame([
        {
            "指标": "最终聚类数量K",
            "数值": FINAL_K,
        },
        {
            "指标": "聚类用户数量",
            "数值": len(clustered_users),
        },
        {
            "指标": "SSE（簇内平方和）",
            "数值": round(
                float(kmeans_model.inertia_),
                4,
            ),
        },
        {
            "指标": "轮廓系数（随机样本）",
            "数值": round(
                float(final_silhouette),
                6,
            ),
        },
        {
            "指标": "Calinski-Harabasz指数",
            "数值": round(
                float(final_calinski_harabasz),
                4,
            ),
        },
        {
            "指标": "Davies-Bouldin指数",
            "数值": round(
                float(final_davies_bouldin),
                6,
            ),
        },
        {
            "指标": "PCA主成分1解释方差比",
            "数值": round(
                float(pca_model.explained_variance_ratio_[0]),
                6,
            ),
        },
        {
            "指标": "PCA主成分2解释方差比",
            "数值": round(
                float(pca_model.explained_variance_ratio_[1]),
                6,
            ),
        },
        {
            "指标": "PCA前两主成分累计解释方差比",
            "数值": round(
                float(
                    pca_model.explained_variance_ratio_.sum()
                ),
                6,
            ),
        },
    ])

    evaluation_file = (
        TABLE_DIR
        / "final_cluster_evaluation.csv"
    )

    evaluation_df.to_csv(
        evaluation_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 13. 保存模型
    # --------------------------------------------------------
    final_model_file = (
        MODEL_DIR
        / "kmeans_user_profile_k4.pkl"
    )

    joblib.dump(
        {
            "kmeans_model": kmeans_model,
            "pca_model": pca_model,
            "imputer": imputer,
            "scaler": scaler,
            "feature_names": feature_names,
            "feature_config": feature_config,
            "final_k": FINAL_K,
            "random_state": RANDOM_STATE,
        },
        final_model_file,
    )

    cluster_mapping_file = (
        MODEL_DIR
        / "cluster_label_mapping.json"
    )

    default_cluster_mapping = {
        str(cluster_id): f"群体 {cluster_id}"
        for cluster_id in sorted(
            clustered_users["cluster"].unique()
        )
    }

    with open(
        cluster_mapping_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            default_cluster_mapping,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # 14. 保存图表
    # --------------------------------------------------------
    save_cluster_size_chart(
        cluster_size_df=cluster_size_df,
        output_file=(
            FIGURE_DIR
            / "cluster_size_distribution.png"
        ),
    )

    pca_df = clustered_users[
        [
            "reviewer",
            "cluster",
            "pca_component_1",
            "pca_component_2",
        ]
    ].copy()

    save_pca_scatter_plot(
        pca_df=pca_df,
        output_file=(
            FIGURE_DIR
            / "kmeans_pca_scatter_k4.png"
        ),
    )

    save_heatmap(
        profile_zscore=profile_zscore,
        output_file=(
            FIGURE_DIR
            / "cluster_profile_heatmap.png"
        ),
    )

    # 函数内部使用全局 RADAR_FEATURES，因此确保只传入存在的字段
    original_radar_features = RADAR_FEATURES.copy()

    try:
        RADAR_FEATURES[:] = radar_available_features

        save_radar_chart(
            radar_df=radar_df,
            output_file=(
                FIGURE_DIR
                / "cluster_profile_radar.png"
            ),
        )
    finally:
        RADAR_FEATURES[:] = original_radar_features

    # --------------------------------------------------------
    # 15. 输出文字报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "final_cluster_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "大众点评用户画像项目：最终 K-Means 聚类报告\n"
        )
        file.write("=" * 82 + "\n")
        file.write(
            f"聚类用户数量：{len(clustered_users):,}\n"
        )
        file.write(
            f"最终聚类数量：K = {FINAL_K}\n"
        )
        file.write(
            f"轮廓系数（随机{sample_size:,}个样本）："
            f"{final_silhouette:.6f}\n"
        )
        file.write(
            f"Calinski-Harabasz 指数："
            f"{final_calinski_harabasz:.4f}\n"
        )
        file.write(
            f"Davies-Bouldin 指数："
            f"{final_davies_bouldin:.6f}\n"
        )
        file.write(
            f"PCA 前两主成分累计解释方差比："
            f"{pca_model.explained_variance_ratio_.sum():.6f}\n\n"
        )

        file.write("各群体规模：\n")
        file.write(
            cluster_size_df.to_string(index=False)
        )

        file.write("\n\n群体特征均值：\n")
        file.write(
            profile_raw.to_string(index=False)
        )

        file.write("\n\n说明：\n")
        file.write(
            "Cluster 编号由模型自动生成，没有高低优劣含义。"
            "后续将依据消费、评分、活跃度、文本风格和兴趣偏好等"
            "特征，为不同群体进行可解释的画像命名。\n"
        )

    # --------------------------------------------------------
    # 16. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 82)
    print("✓ 最终 K-Means 聚类完成")
    print("=" * 82)

    print(f"最终 K 值：{FINAL_K}")
    print(f"聚类用户数量：{len(clustered_users):,}")
    print(f"轮廓系数（随机样本）：{final_silhouette:.6f}")
    print(f"Calinski-Harabasz 指数：{final_calinski_harabasz:.4f}")
    print(f"Davies-Bouldin 指数：{final_davies_bouldin:.6f}")

    print("\n各群体规模：")
    print(cluster_size_df.to_string(index=False))

    print("\n最重要的生成文件：")
    print(f"1. 用户聚类结果：{clustered_users_file}")
    print(f"2. 群体规模统计：{cluster_size_file}")
    print(f"3. 群体原始均值画像：{profile_raw_file}")
    print(f"4. 群体标准化差异表：{profile_zscore_file}")
    print(f"5. 最终模型文件：{final_model_file}")
    print(f"6. 聚类评价指标：{evaluation_file}")
    print(
        "7. PCA 散点图："
        f"{FIGURE_DIR / 'kmeans_pca_scatter_k4.png'}"
    )
    print(
        "8. 雷达图："
        f"{FIGURE_DIR / 'cluster_profile_radar.png'}"
    )
    print(
        "9. 热力图："
        f"{FIGURE_DIR / 'cluster_profile_heatmap.png'}"
    )


if __name__ == "__main__":
    main()