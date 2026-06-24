from pathlib import Path
import json

import pandas as pd


# ============================================================
# 大众点评用户画像项目
# 第六阶段：用户群体命名与画像摘要生成
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustered_users_k4.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
MODEL_DIR = PROJECT_ROOT / "models"

for directory in [PROCESSED_DIR, TABLE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 基于第五阶段真实聚类结果确定的群体标签
# 注意：Cluster 编号本身没有优劣含义，只是模型的编号。
# ------------------------------------------------------------

CLUSTER_PROFILE_MAPPING = {
    0: {
        "群体名称": "简洁高满意型",
        "画像描述": (
            "整体评分高且稳定，评论长度较短，"
            "更倾向于快速表达正向用餐体验。"
        ),
        "核心特征": (
            "平均评分最高、评分波动最低、"
            "平均评论长度最低。"
        ),
        "运营启示": (
            "维持菜品和服务稳定性，并通过会员积分、"
            "菜品评价引导等方式提高复购和反馈深度。"
        ),
    },
    1: {
        "群体名称": "审慎评价型",
        "画像描述": (
            "整体评分相对较低，评分波动较大，"
            "对味道、环境和服务体验具有更明显的区分性。"
        ),
        "核心特征": (
            "平均整体评分最低，味道、环境、服务评分相对较低，"
            "评分波动最高。"
        ),
        "运营启示": (
            "重点关注负面体验反馈、服务响应速度和出品稳定性，"
            "将其评论作为服务改进的重要参考。"
        ),
    },
    2: {
        "群体名称": "高频探索型",
        "画像描述": (
            "评论频率高、到访餐厅数量多、活跃周期长，"
            "具有明显的餐饮探索和持续分享特征。"
        ),
        "核心特征": (
            "评论数量、不同餐厅数量、活跃自然月数量均为四组最高。"
        ),
        "运营启示": (
            "适合用于新品试吃、餐厅发现、跨店推荐和平台主题活动，"
            "是高潜力的探索型餐饮用户。"
        ),
    },
    3: {
        "群体名称": "深度内容分享型",
        "画像描述": (
            "评论内容长、句子更完整、菜品填写比例高，"
            "更愿意记录具体用餐过程和菜品体验。"
        ),
        "核心特征": (
            "平均评论长度最长、平均句长最长、"
            "喜欢菜品填写比例最高、平均获赞相对较高。"
        ),
        "运营启示": (
            "适合通过优质评论激励、菜品推荐征集和内容展示机制，"
            "促进其生成更丰富的用户口碑内容。"
        ),
    },
}


def validate_cluster_ids(df: pd.DataFrame):
    """
    检查最终聚类文件中的群体编号是否与映射表一致。
    """
    cluster_ids = set(df["cluster"].dropna().astype(int).unique())
    mapping_ids = set(CLUSTER_PROFILE_MAPPING.keys())

    if cluster_ids != mapping_ids:
        raise ValueError(
            "聚类编号与群体命名映射不一致。\n"
            f"文件中的编号：{sorted(cluster_ids)}\n"
            f"映射表中的编号：{sorted(mapping_ids)}"
        )


def main():
    print("=" * 78)
    print("大众点评用户画像项目：第六阶段 群体画像命名")
    print("=" * 78)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"未找到最终聚类结果文件：\n{INPUT_FILE}\n\n"
            "请先运行 scripts\\05_final_clustering.py。"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    validate_cluster_ids(df)

    # --------------------------------------------------------
    # 1. 写入正式群体名称与解释
    # --------------------------------------------------------
    df["cluster_profile_name"] = df["cluster"].map(
        lambda x: CLUSTER_PROFILE_MAPPING[int(x)]["群体名称"]
    )

    df["cluster_profile_description"] = df["cluster"].map(
        lambda x: CLUSTER_PROFILE_MAPPING[int(x)]["画像描述"]
    )

    # 保留统一的群体编号显示字段
    df["cluster_display_name"] = (
        "群体 "
        + df["cluster"].astype(str)
        + "："
        + df["cluster_profile_name"]
    )

    # --------------------------------------------------------
    # 2. 保存带正式画像标签的用户级数据
    # --------------------------------------------------------
    labeled_users_file = (
        PROCESSED_DIR
        / "clustered_users_k4_labeled.csv"
    )

    df.to_csv(
        labeled_users_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 3. 统计各群体画像数据
    # --------------------------------------------------------
    numeric_columns = [
        "review_count",
        "avg_rating",
        "rating_std",
        "avg_taste_score",
        "avg_environment_score",
        "avg_service_score",
        "avg_price",
        "price_observation_count",
        "merchant_count",
        "avg_text_char_count",
        "avg_sentence_length",
        "avg_vocabulary_diversity",
        "avg_emotion_expression_ratio",
        "avg_network_expression_ratio",
        "favorite_food_review_ratio",
        "avg_thumbs_up",
        "active_calendar_month_count",
    ]

    available_numeric_columns = [
        column
        for column in numeric_columns
        if column in df.columns
    ]

    profile_summary = (
        df.groupby(["cluster", "cluster_profile_name"])
        .agg(
            用户数量=("reviewer", "count"),
            平均评论数量=("review_count", "mean"),
            平均整体评分=("avg_rating", "mean"),
            平均评分波动=("rating_std", "mean"),
            平均味道评分=("avg_taste_score", "mean"),
            平均环境评分=("avg_environment_score", "mean"),
            平均服务评分=("avg_service_score", "mean"),
            平均评论长度=("avg_text_char_count", "mean"),
            平均句长=("avg_sentence_length", "mean"),
            平均词汇多样性=("avg_vocabulary_diversity", "mean"),
            平均情绪表达倾向=("avg_emotion_expression_ratio", "mean"),
            平均网络表达倾向=("avg_network_expression_ratio", "mean"),
            喜欢菜品填写比例=("favorite_food_review_ratio", "mean"),
            平均获赞数量=("avg_thumbs_up", "mean"),
            平均活跃自然月数量=("active_calendar_month_count", "mean"),
        )
        .reset_index()
    )

    # 人均价格仅作为描述特征，单独计算覆盖情况
    if "price_observation_count" in df.columns:
        price_coverage = (
            df.assign(
                has_price_record=(
                    pd.to_numeric(
                        df["price_observation_count"],
                        errors="coerce",
                    )
                    > 0
                ).astype(int)
            )
            .groupby("cluster")
            .agg(
                有人均消费记录的用户占比=(
                    "has_price_record",
                    "mean",
                ),
                平均已记录人均消费=("avg_price", "mean"),
            )
            .reset_index()
        )

        price_coverage["有人均消费记录的用户占比"] = (
            price_coverage["有人均消费记录的用户占比"] * 100
        ).round(2)

        profile_summary = profile_summary.merge(
            price_coverage,
            on="cluster",
            how="left",
        )

    profile_summary["用户占比(%)"] = (
        profile_summary["用户数量"]
        / profile_summary["用户数量"].sum()
        * 100
    ).round(2)

    profile_summary["画像描述"] = profile_summary["cluster"].map(
        lambda x: CLUSTER_PROFILE_MAPPING[int(x)]["画像描述"]
    )

    profile_summary["核心特征"] = profile_summary["cluster"].map(
        lambda x: CLUSTER_PROFILE_MAPPING[int(x)]["核心特征"]
    )

    profile_summary["运营启示"] = profile_summary["cluster"].map(
        lambda x: CLUSTER_PROFILE_MAPPING[int(x)]["运营启示"]
    )

    profile_summary_file = (
        TABLE_DIR
        / "cluster_profile_labeled_summary.csv"
    )

    profile_summary.to_csv(
        profile_summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 4. 保存群体标签映射，供 Streamlit 页面读取
    # --------------------------------------------------------
    mapping_file = (
        MODEL_DIR
        / "cluster_profile_mapping.json"
    )

    with open(mapping_file, "w", encoding="utf-8") as file:
        json.dump(
            CLUSTER_PROFILE_MAPPING,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # 5. 保存文字版群体画像说明
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "cluster_profile_interpretation_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write("大众点评用户画像项目：四类用户群体画像解释\n")
        file.write("=" * 78 + "\n\n")

        for cluster_id in sorted(CLUSTER_PROFILE_MAPPING.keys()):
            profile = CLUSTER_PROFILE_MAPPING[cluster_id]

            group_row = profile_summary.loc[
                profile_summary["cluster"] == cluster_id
            ].iloc[0]

            file.write(
                f"群体 {cluster_id}：{profile['群体名称']}\n"
            )
            file.write(
                f"用户数量：{int(group_row['用户数量']):,} 人\n"
            )
            file.write(
                f"用户占比：{group_row['用户占比(%)']:.2f}%\n"
            )
            file.write(
                f"画像描述：{profile['画像描述']}\n"
            )
            file.write(
                f"核心特征：{profile['核心特征']}\n"
            )
            file.write(
                f"运营启示：{profile['运营启示']}\n"
            )
            file.write("-" * 78 + "\n")

        file.write("\n说明：\n")
        file.write(
            "群体名称依据聚类后各群体在评分、评论活跃度、"
            "文本表达、菜品填写和互动行为等特征上的相对差异确定。"
            "群体名称仅用于描述统计意义上的用户群体，"
            "不代表对单个用户真实身份或固定属性的确定性判断。\n"
        )

        file.write(
            "\n人均消费字段说明：\n"
            "由于 Price_per_person 字段存在较多缺失，"
            "平均已记录人均消费仅作为群体描述性指标，"
            "未作为最终 K-Means 聚类的输入特征。\n"
        )

    # --------------------------------------------------------
    # 6. 输出运行结果
    # --------------------------------------------------------
    print("\n✓ 群体标签写入完成")

    print("\n四类用户群体：")
    for cluster_id in sorted(CLUSTER_PROFILE_MAPPING.keys()):
        profile = CLUSTER_PROFILE_MAPPING[cluster_id]

        group_row = profile_summary.loc[
            profile_summary["cluster"] == cluster_id
        ].iloc[0]

        print(
            f"群体 {cluster_id}：{profile['群体名称']} | "
            f"{int(group_row['用户数量']):,} 人 | "
            f"{group_row['用户占比(%)']:.2f}%"
        )

    print("\n生成文件：")
    print(f"1. 带标签的用户聚类结果：{labeled_users_file}")
    print(f"2. 群体画像汇总表：{profile_summary_file}")
    print(f"3. 群体标签映射：{mapping_file}")
    print(f"4. 群体解释文字报告：{report_file}")


if __name__ == "__main__":
    main()