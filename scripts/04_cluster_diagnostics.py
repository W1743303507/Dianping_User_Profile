from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


# ============================================================
# 大众点评用户画像项目
# 第四阶段：聚类前诊断、标准化与 K 值选择
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "user_profile_cluster_candidates.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

for directory in [PROCESSED_DIR, MODEL_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. 聚类参数
# ------------------------------------------------------------

RANDOM_STATE = 42

# K 值诊断范围
K_VALUES = list(range(3, 8))

# 为控制运行时间，K 值诊断在随机样本上完成
DIAGNOSTIC_SAMPLE_SIZE = 10000


# ------------------------------------------------------------
# 2. 聚类特征设计
# 第一轮聚类不直接加入 avg_price。
#
# 原因：
# Price_per_person 原始缺失率较高，
# 直接填补可能把“缺失模式”误认为用户行为差异。
#
# 价格会在聚类完成后作为群体消费水平的补充解释指标。
# ------------------------------------------------------------

FEATURE_CONFIG = {
    "review_count": {
        "中文名称": "评论活跃度",
        "类别": "活跃行为",
        "log_transform": True,
    },
    "avg_rating": {
        "中文名称": "平均整体评分",
        "类别": "评分习惯",
        "log_transform": False,
    },
    "rating_std": {
        "中文名称": "评分波动程度",
        "类别": "评分习惯",
        "log_transform": False,
    },
    "avg_taste_score": {
        "中文名称": "平均味道评分",
        "类别": "评分偏好",
        "log_transform": False,
    },
    "avg_environment_score": {
        "中文名称": "平均环境评分",
        "类别": "评分偏好",
        "log_transform": False,
    },
    "avg_service_score": {
        "中文名称": "平均服务评分",
        "类别": "评分偏好",
        "log_transform": False,
    },
    "merchant_count": {
        "中文名称": "餐厅探索数量",
        "类别": "消费行为",
        "log_transform": True,
    },
    "merchant_exploration_ratio": {
        "中文名称": "餐厅探索比例",
        "类别": "消费行为",
        "log_transform": False,
    },
    "avg_text_char_count": {
        "中文名称": "平均评论长度",
        "类别": "语言复杂度",
        "log_transform": True,
    },
    "avg_sentence_length": {
        "中文名称": "平均句长",
        "类别": "语言复杂度",
        "log_transform": False,
    },
    "avg_vocabulary_diversity": {
        "中文名称": "平均词汇多样性",
        "类别": "语言复杂度",
        "log_transform": False,
    },
    "avg_emotion_expression_ratio": {
        "中文名称": "情绪表达倾向",
        "类别": "表达风格",
        "log_transform": False,
    },
    "avg_network_expression_ratio": {
        "中文名称": "网络化表达倾向",
        "类别": "表达风格",
        "log_transform": False,
    },
    "favorite_food_review_ratio": {
        "中文名称": "喜欢菜品填写比例",
        "类别": "兴趣偏好",
        "log_transform": False,
    },
    "avg_thumbs_up": {
        "中文名称": "平均获赞数量",
        "类别": "互动表现",
        "log_transform": True,
    },
    "active_calendar_month_count": {
        "中文名称": "活跃自然月数量",
        "类别": "时间行为",
        "log_transform": True,
    },
}

FEATURES = list(FEATURE_CONFIG.keys())


def configure_chinese_font():
    """
    自动尝试设置 Windows 常用中文字体，
    避免 matplotlib 图表出现中文乱码。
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


def winsorize_series(
    series: pd.Series,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> tuple[pd.Series, float, float]:
    """
    使用 1% 和 99% 分位数进行缩尾处理，
    控制极端值对 K-Means 欧氏距离的影响。
    """
    valid_values = series.dropna()

    if valid_values.empty:
        return series.copy(), np.nan, np.nan

    lower_bound = valid_values.quantile(lower_quantile)
    upper_bound = valid_values.quantile(upper_quantile)

    clipped_series = series.clip(
        lower=lower_bound,
        upper=upper_bound,
    )

    return clipped_series, lower_bound, upper_bound


def save_feature_missingness_plot(
    missing_report: pd.DataFrame,
    output_file: Path,
):
    """
    绘制聚类特征缺失率图。
    """
    plot_df = missing_report.sort_values(
        by="缺失率(%)",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))
    plt.barh(
        plot_df["中文名称"],
        plot_df["缺失率(%)"],
    )
    plt.xlabel("缺失率（%）")
    plt.ylabel("聚类特征")
    plt.title("聚类特征缺失率")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_elbow_plot(
    diagnostic_df: pd.DataFrame,
    output_file: Path,
):
    """
    绘制 K-Means 肘部法图。
    """
    plt.figure(figsize=(8, 5))
    plt.plot(
        diagnostic_df["K值"],
        diagnostic_df["SSE"],
        marker="o",
    )
    plt.xticks(diagnostic_df["K值"])
    plt.xlabel("聚类数量 K")
    plt.ylabel("SSE（簇内平方和）")
    plt.title("K-Means 肘部法图")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_silhouette_plot(
    diagnostic_df: pd.DataFrame,
    output_file: Path,
):
    """
    绘制轮廓系数变化图。
    """
    plt.figure(figsize=(8, 5))
    plt.plot(
        diagnostic_df["K值"],
        diagnostic_df["轮廓系数"],
        marker="o",
    )
    plt.xticks(diagnostic_df["K值"])
    plt.xlabel("聚类数量 K")
    plt.ylabel("轮廓系数")
    plt.title("不同 K 值的轮廓系数")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def main():
    configure_chinese_font()

    print("=" * 80)
    print("大众点评用户画像项目：第四阶段 聚类诊断与 K 值选择")
    print("=" * 80)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"未找到聚类候选用户文件：\n{INPUT_FILE}\n\n"
            "请先运行 scripts\\03_user_feature_engineering.py。"
        )

    # --------------------------------------------------------
    # 1. 读取用户级特征数据
    # --------------------------------------------------------
    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    print(f"\n聚类候选用户数：{len(df):,}")
    print(f"聚类特征数量：{len(FEATURES)}")

    missing_columns = [
        feature
        for feature in FEATURES
        if feature not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            "以下聚类特征未找到：\n"
            f"{missing_columns}\n\n"
            f"当前可用字段：\n{df.columns.tolist()}"
        )

    # --------------------------------------------------------
    # 2. 提取并检查特征
    # --------------------------------------------------------
    feature_df = df[["reviewer"] + FEATURES].copy()

    for feature in FEATURES:
        feature_df[feature] = pd.to_numeric(
            feature_df[feature],
            errors="coerce",
        )

    feature_df = feature_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # 输出缺失率报告
    missing_report_rows = []

    for feature in FEATURES:
        missing_report_rows.append({
            "特征名称": feature,
            "中文名称": FEATURE_CONFIG[feature]["中文名称"],
            "特征类别": FEATURE_CONFIG[feature]["类别"],
            "缺失数量": int(feature_df[feature].isna().sum()),
            "缺失率(%)": round(
                feature_df[feature].isna().mean() * 100,
                2,
            ),
        })

    missing_report = pd.DataFrame(missing_report_rows)

    missing_report_file = (
        TABLE_DIR
        / "cluster_feature_missing_report.csv"
    )

    missing_report.to_csv(
        missing_report_file,
        index=False,
        encoding="utf-8-sig",
    )

    save_feature_missingness_plot(
        missing_report=missing_report,
        output_file=(
            FIGURE_DIR
            / "cluster_feature_missing_rate.png"
        ),
    )

    # --------------------------------------------------------
    # 3. 特征变换
    # --------------------------------------------------------
    prepared_df = feature_df.copy()
    transformation_rows = []

    for feature in FEATURES:
        is_log_transform = FEATURE_CONFIG[feature]["log_transform"]

        if is_log_transform:
            prepared_df[feature] = np.log1p(
                prepared_df[feature].clip(lower=0)
            )

        prepared_df[feature], lower_bound, upper_bound = (
            winsorize_series(
                prepared_df[feature],
                lower_quantile=0.01,
                upper_quantile=0.99,
            )
        )

        transformation_rows.append({
            "特征名称": feature,
            "中文名称": FEATURE_CONFIG[feature]["中文名称"],
            "是否对数变换": "是" if is_log_transform else "否",
            "缩尾下界（1%分位）": lower_bound,
            "缩尾上界（99%分位）": upper_bound,
        })

    transformation_report = pd.DataFrame(
        transformation_rows
    )

    transformation_file = (
        TABLE_DIR
        / "cluster_feature_transformation_report.csv"
    )

    transformation_report.to_csv(
        transformation_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 4. 缺失值填补与标准化
    # --------------------------------------------------------
    imputer = SimpleImputer(strategy="median")

    x_imputed = imputer.fit_transform(
        prepared_df[FEATURES]
    )

    scaler = StandardScaler()

    x_scaled = scaler.fit_transform(x_imputed)

    # 保存后续最终聚类需要的预处理结果
    prepared_feature_matrix = pd.DataFrame(
        x_imputed,
        columns=FEATURES,
    )

    prepared_feature_matrix.insert(
        0,
        "reviewer",
        prepared_df["reviewer"].values,
    )

    prepared_matrix_file = (
        PROCESSED_DIR
        / "cluster_feature_matrix_prepared.csv"
    )

    prepared_feature_matrix.to_csv(
        prepared_matrix_file,
        index=False,
        encoding="utf-8-sig",
    )

    preprocessor_file = (
        MODEL_DIR
        / "cluster_preprocessor.pkl"
    )

    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler,
            "feature_names": FEATURES,
            "feature_config": FEATURE_CONFIG,
        },
        preprocessor_file,
    )

    feature_config_file = (
        MODEL_DIR
        / "cluster_feature_config.json"
    )

    with open(
        feature_config_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            FEATURE_CONFIG,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # 5. K 值诊断抽样
    # --------------------------------------------------------
    sample_size = min(
        DIAGNOSTIC_SAMPLE_SIZE,
        len(x_scaled),
    )

    rng = np.random.default_rng(RANDOM_STATE)

    sample_indices = rng.choice(
        len(x_scaled),
        size=sample_size,
        replace=False,
    )

    x_sample = x_scaled[sample_indices]

    print("\n开始测试不同 K 值……")
    print(f"诊断样本量：{sample_size:,}")
    print(f"测试范围：K = {K_VALUES}")

    diagnostic_rows = []

    for k in K_VALUES:
        print(f"正在测试 K = {k} ……")

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )

        labels = model.fit_predict(x_sample)

        sse = float(model.inertia_)
        silhouette = float(
            silhouette_score(x_sample, labels)
        )
        calinski_harabasz = float(
            calinski_harabasz_score(x_sample, labels)
        )
        davies_bouldin = float(
            davies_bouldin_score(x_sample, labels)
        )

        diagnostic_rows.append({
            "K值": k,
            "SSE": round(sse, 4),
            "轮廓系数": round(silhouette, 6),
            "Calinski_Harabasz指数": round(
                calinski_harabasz,
                4,
            ),
            "Davies_Bouldin指数": round(
                davies_bouldin,
                6,
            ),
        })

    diagnostic_df = pd.DataFrame(diagnostic_rows)

    diagnostic_file = (
        TABLE_DIR
        / "cluster_k_diagnostics.csv"
    )

    diagnostic_df.to_csv(
        diagnostic_file,
        index=False,
        encoding="utf-8-sig",
    )

    save_elbow_plot(
        diagnostic_df=diagnostic_df,
        output_file=(
            FIGURE_DIR
            / "kmeans_elbow_curve.png"
        ),
    )

    save_silhouette_plot(
        diagnostic_df=diagnostic_df,
        output_file=(
            FIGURE_DIR
            / "kmeans_silhouette_curve.png"
        ),
    )

    # --------------------------------------------------------
    # 6. 推荐 K 值
    # 以轮廓系数最高为首要依据。
    # 最终 K 还会结合肘部法和群体可解释性决定。
    # --------------------------------------------------------
    recommended_row = diagnostic_df.loc[
        diagnostic_df["轮廓系数"].idxmax()
    ]

    recommended_k = int(recommended_row["K值"])

    # --------------------------------------------------------
    # 7. 保存报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "cluster_diagnostics_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "大众点评用户画像项目：聚类前诊断与 K 值选择报告\n"
        )
        file.write("=" * 80 + "\n")
        file.write(
            f"聚类候选用户数量：{len(df):,}\n"
        )
        file.write(
            f"参与聚类的特征数量：{len(FEATURES)}\n"
        )
        file.write(
            f"诊断随机样本量：{sample_size:,}\n"
        )
        file.write(
            f"测试 K 值范围：{K_VALUES}\n\n"
        )

        file.write("特征处理方式：\n")
        file.write(
            "1. 对评论数量、餐厅数量、评论长度、"
            "互动量和活跃月数进行 log1p 对数变换；\n"
        )
        file.write(
            "2. 使用 1% 至 99% 分位数缩尾处理极端值；\n"
        )
        file.write(
            "3. 使用中位数填补缺失值；\n"
        )
        file.write(
            "4. 使用 StandardScaler 进行 Z-score 标准化。\n\n"
        )

        file.write("K 值诊断结果：\n")
        file.write(
            diagnostic_df.to_string(index=False)
        )

        file.write("\n\n")
        file.write(
            f"按照轮廓系数，推荐优先考察 K = {recommended_k}。\n"
        )
        file.write(
            "最终 K 值仍需结合肘部法图、轮廓系数、"
            "群体规模与画像可解释性共同确定。\n"
        )

    # --------------------------------------------------------
    # 8. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 80)
    print("✓ 聚类诊断完成")
    print("=" * 80)

    print(f"聚类候选用户数：{len(df):,}")
    print(f"参与聚类特征数：{len(FEATURES)}")
    print(f"诊断样本量：{sample_size:,}")

    print("\nK 值诊断结果：")
    print(diagnostic_df.to_string(index=False))

    print(
        f"\n根据轮廓系数，优先推荐考察：K = {recommended_k}"
    )

    print("\n生成文件：")
    print(f"1. K 值诊断表：{diagnostic_file}")
    print(f"2. 特征缺失报告：{missing_report_file}")
    print(f"3. 特征变换报告：{transformation_file}")
    print(f"4. 聚类输入矩阵：{prepared_matrix_file}")
    print(f"5. 预处理器模型：{preprocessor_file}")
    print(f"6. 诊断文字报告：{report_file}")
    print(
        "7. 肘部法图："
        f"{FIGURE_DIR / 'kmeans_elbow_curve.png'}"
    )
    print(
        "8. 轮廓系数图："
        f"{FIGURE_DIR / 'kmeans_silhouette_curve.png'}"
    )


if __name__ == "__main__":
    main()