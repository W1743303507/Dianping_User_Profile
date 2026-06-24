from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


# ============================================================
# 大众点评用户画像项目
# 第九阶段：LDA 主题命名与群体兴趣解释
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOPIC_SUMMARY_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "lda_topic_summary.csv"
)

CLUSTER_TOPIC_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "cluster_topic_distribution.csv"
)

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
MODEL_DIR = PROJECT_ROOT / "models"

for directory in [TABLE_DIR, FIGURE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 基于第八阶段真实关键词结果确定主题标签
# ============================================================

TOPIC_MAPPING = {
    0: {
        "主题名称": "综合用餐体验主题",
        "主题说明": (
            "围绕味道、环境、服务、出品、价格和装修等"
            "整体用餐体验展开的综合评价。"
        ),
        "兴趣标签": "味道-环境-服务综合体验",
        "关键词解释": (
            "味道、环境、服务、出品、价格、装修、性价比"
        ),
    },
    1: {
        "主题名称": "早茶点心与食材新鲜主题",
        "主题说明": (
            "主要讨论虾饺、凤爪、红米肠、肠粉、榴莲等"
            "早茶点心与食材口感、新鲜程度。"
        ),
        "兴趣标签": "早茶点心与食材口感",
        "关键词解释": (
            "虾饺、牛肉、凤爪、榴莲、排骨、红米肠、肠粉"
        ),
    },
    2: {
        "主题名称": "招牌热菜与口味体验主题",
        "主题说明": (
            "主要讨论叉烧、烧鹅、乳鸽、猪手、豆腐、菠萝包等"
            "招牌热菜及其具体口味体验。"
        ),
        "兴趣标签": "招牌粤菜与热菜口味",
        "关键词解释": (
            "叉烧、豆腐、乳鸽、烧鹅、脆皮、猪手、菠萝包、甜品"
        ),
    },
    3: {
        "主题名称": "到店流程与排队服务主题",
        "主题说明": (
            "主要反映等位、排队、座位、团购、上菜速度等"
            "到店服务流程与就餐便利性问题。"
        ),
        "兴趣标签": "排队等位与服务流程",
        "关键词解释": (
            "等位、位置、团购、上菜、排队、之前、一直"
        ),
    },
}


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


def validate_topic_ids(topic_summary_df: pd.DataFrame):
    """
    检查主题编号是否和预设映射一致。
    """
    model_topic_ids = set(
        topic_summary_df["topic_id"]
        .dropna()
        .astype(int)
        .unique()
    )

    mapping_topic_ids = set(TOPIC_MAPPING.keys())

    if model_topic_ids != mapping_topic_ids:
        raise ValueError(
            "LDA 模型主题编号与主题映射表不一致。\n"
            f"模型主题编号：{sorted(model_topic_ids)}\n"
            f"映射表主题编号：{sorted(mapping_topic_ids)}"
        )


def save_labeled_cluster_topic_plot(
    cluster_topic_df: pd.DataFrame,
    topic_ids: list[int],
    output_file: Path,
):
    """
    绘制带正式主题名称的群体兴趣偏好堆叠柱状图。
    """
    plot_df = cluster_topic_df.copy()

    group_labels = [
        f"群体 {int(row['cluster'])}\n{row['cluster_profile_name']}"
        for _, row in plot_df.iterrows()
    ]

    bottom = np.zeros(len(plot_df))

    plt.figure(figsize=(13, 7))

    for topic_id in topic_ids:
        probability_column = f"topic_{topic_id}_probability"
        topic_name = TOPIC_MAPPING[topic_id]["主题名称"]

        values = plot_df[probability_column].to_numpy()

        plt.bar(
            group_labels,
            values,
            bottom=bottom,
            label=topic_name,
        )

        bottom += values

    plt.xlabel("用户群体")
    plt.ylabel("平均主题概率")
    plt.title("不同用户群体的餐饮兴趣主题偏好")
    plt.legend(
        title="LDA 兴趣主题",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_topic_comparison_heatmap(
    cluster_topic_df: pd.DataFrame,
    topic_ids: list[int],
    output_file: Path,
):
    """
    绘制不同群体主题概率热力图。
    """
    probability_columns = [
        f"topic_{topic_id}_probability"
        for topic_id in topic_ids
    ]

    matrix = cluster_topic_df[probability_columns].to_numpy()

    topic_labels = [
        TOPIC_MAPPING[topic_id]["主题名称"]
        for topic_id in topic_ids
    ]

    group_labels = [
        f"群体 {int(row['cluster'])}\n{row['cluster_profile_name']}"
        for _, row in cluster_topic_df.iterrows()
    ]

    plt.figure(figsize=(12, 5.5))

    image = plt.imshow(
        matrix,
        aspect="auto",
    )

    plt.colorbar(
        image,
        label="平均主题概率",
    )

    plt.xticks(
        ticks=np.arange(len(topic_labels)),
        labels=topic_labels,
        rotation=25,
        ha="right",
    )

    plt.yticks(
        ticks=np.arange(len(group_labels)),
        labels=group_labels,
    )

    plt.title("不同用户群体的主题兴趣差异热力图")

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


def build_cluster_interest_interpretation(
    cluster_topic_df: pd.DataFrame,
    topic_ids: list[int],
) -> pd.DataFrame:
    """
    计算每个用户群体的主题偏好排名，
    形成适用于报告和系统展示的解释表。
    """
    result_rows = []

    for _, row in cluster_topic_df.iterrows():
        cluster_id = int(row["cluster"])
        profile_name = row["cluster_profile_name"]

        topic_scores = []

        for topic_id in topic_ids:
            probability_column = f"topic_{topic_id}_probability"

            topic_scores.append({
                "topic_id": topic_id,
                "主题名称": TOPIC_MAPPING[topic_id]["主题名称"],
                "兴趣标签": TOPIC_MAPPING[topic_id]["兴趣标签"],
                "主题概率": float(row[probability_column]),
            })

        topic_scores = sorted(
            topic_scores,
            key=lambda item: item["主题概率"],
            reverse=True,
        )

        dominant_topic = topic_scores[0]
        secondary_topic = topic_scores[1]

        result_rows.append({
            "cluster": cluster_id,
            "群体名称": profile_name,
            "主要兴趣主题": dominant_topic["主题名称"],
            "主要兴趣标签": dominant_topic["兴趣标签"],
            "主要主题概率": round(
                dominant_topic["主题概率"],
                6,
            ),
            "次级兴趣主题": secondary_topic["主题名称"],
            "次级兴趣标签": secondary_topic["兴趣标签"],
            "次级主题概率": round(
                secondary_topic["主题概率"],
                6,
            ),
            "群体兴趣解释": (
                f"{profile_name}用户最关注"
                f"“{dominant_topic['主题名称']}”，"
                f"同时相对更关注"
                f"“{secondary_topic['主题名称']}”。"
            ),
        })

    return pd.DataFrame(result_rows)


def main():
    configure_chinese_font()

    print("=" * 82)
    print("大众点评用户画像项目：第九阶段 LDA 主题命名与兴趣解释")
    print("=" * 82)

    required_files = [
        TOPIC_SUMMARY_FILE,
        CLUSTER_TOPIC_FILE,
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
            + "\n\n请先运行 scripts\\08_lda_topic_model.py。"
        )

    # --------------------------------------------------------
    # 1. 读取 LDA 结果
    # --------------------------------------------------------
    topic_summary_df = pd.read_csv(
        TOPIC_SUMMARY_FILE,
        encoding="utf-8-sig",
    )

    cluster_topic_df = pd.read_csv(
        CLUSTER_TOPIC_FILE,
        encoding="utf-8-sig",
    )

    validate_topic_ids(topic_summary_df)

    topic_ids = sorted(TOPIC_MAPPING.keys())

    # --------------------------------------------------------
    # 2. 写入正式主题名称
    # --------------------------------------------------------
    topic_summary_df["正式主题名称"] = (
        topic_summary_df["topic_id"]
        .astype(int)
        .map(lambda x: TOPIC_MAPPING[x]["主题名称"])
    )

    topic_summary_df["兴趣标签"] = (
        topic_summary_df["topic_id"]
        .astype(int)
        .map(lambda x: TOPIC_MAPPING[x]["兴趣标签"])
    )

    topic_summary_df["主题说明"] = (
        topic_summary_df["topic_id"]
        .astype(int)
        .map(lambda x: TOPIC_MAPPING[x]["主题说明"])
    )

    topic_summary_df["关键词解释"] = (
        topic_summary_df["topic_id"]
        .astype(int)
        .map(lambda x: TOPIC_MAPPING[x]["关键词解释"])
    )

    topic_summary_df = topic_summary_df[
        [
            "topic_id",
            "主题名称",
            "正式主题名称",
            "兴趣标签",
            "主题关键词",
            "关键词解释",
            "主题说明",
        ]
    ]

    labeled_topic_summary_file = (
        TABLE_DIR
        / "lda_topic_summary_labeled.csv"
    )

    topic_summary_df.to_csv(
        labeled_topic_summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 3. 将正式主题名称写入群体主题分布表
    # --------------------------------------------------------
    cluster_topic_df["dominant_interest_topic_name"] = (
        cluster_topic_df["dominant_interest_topic_id"]
        .astype(int)
        .map(lambda x: TOPIC_MAPPING[x]["主题名称"])
    )

    cluster_topic_df["dominant_interest_label"] = (
        cluster_topic_df["dominant_interest_topic_id"]
        .astype(int)
        .map(lambda x: TOPIC_MAPPING[x]["兴趣标签"])
    )

    labeled_cluster_topic_file = (
        TABLE_DIR
        / "cluster_topic_distribution_labeled.csv"
    )

    cluster_topic_df.to_csv(
        labeled_cluster_topic_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 4. 构建群体兴趣解释表
    # --------------------------------------------------------
    cluster_interest_df = build_cluster_interest_interpretation(
        cluster_topic_df=cluster_topic_df,
        topic_ids=topic_ids,
    )

    cluster_interest_file = (
        TABLE_DIR
        / "cluster_interest_interpretation.csv"
    )

    cluster_interest_df.to_csv(
        cluster_interest_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 5. 保存图表
    # --------------------------------------------------------
    save_labeled_cluster_topic_plot(
        cluster_topic_df=cluster_topic_df,
        topic_ids=topic_ids,
        output_file=(
            FIGURE_DIR
            / "cluster_interest_topic_distribution_labeled.png"
        ),
    )

    save_topic_comparison_heatmap(
        cluster_topic_df=cluster_topic_df,
        topic_ids=topic_ids,
        output_file=(
            FIGURE_DIR
            / "cluster_interest_topic_heatmap.png"
        ),
    )

    # --------------------------------------------------------
    # 6. 保存主题映射配置
    # --------------------------------------------------------
    mapping_file = (
        MODEL_DIR
        / "lda_topic_mapping.json"
    )

    with open(mapping_file, "w", encoding="utf-8") as file:
        json.dump(
            TOPIC_MAPPING,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # 7. 输出文字报告
    # --------------------------------------------------------
    report_file = (
        TABLE_DIR
        / "lda_topic_interpretation_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write("大众点评用户画像项目：LDA 兴趣主题解释报告\n")
        file.write("=" * 82 + "\n\n")

        file.write("一、LDA 主题命名结果\n")
        file.write(topic_summary_df.to_string(index=False))

        file.write("\n\n二、不同用户群体兴趣偏好解释\n")
        file.write(cluster_interest_df.to_string(index=False))

        file.write("\n\n三、解释说明\n")
        file.write(
            "主题概率反映的是各群体评论样本在不同主题上的平均分布，"
            "并不表示某位用户只关注某一个主题。"
            "四类群体均对综合用餐体验具有较高关注，"
            "因此群体差异应结合次级主题和相对概率进行理解。\n"
        )

        file.write(
            "审慎评价型用户在到店流程与排队服务主题上的概率相对最高，"
            "说明其更容易关注排队、座位、上菜及服务流程问题；"
            "高频探索型用户在招牌热菜与口味体验主题上的概率相对最高；"
            "深度内容分享型用户在早茶点心与食材新鲜主题上的概率相对最高，"
            "更倾向于记录具体菜品及口感细节。\n"
        )

    # --------------------------------------------------------
    # 8. 终端输出
    # --------------------------------------------------------
    print("\n" + "=" * 82)
    print("✓ LDA 主题标签写入完成")
    print("=" * 82)

    print("\n正式主题命名：")
    for topic_id in topic_ids:
        print(
            f"主题 {topic_id}："
            f"{TOPIC_MAPPING[topic_id]['主题名称']}"
        )

    print("\n用户群体兴趣解释：")
    print(cluster_interest_df.to_string(index=False))

    print("\n生成文件：")
    print(f"1. 带标签主题摘要：{labeled_topic_summary_file}")
    print(f"2. 带标签群体主题表：{labeled_cluster_topic_file}")
    print(f"3. 群体兴趣解释表：{cluster_interest_file}")
    print(f"4. 主题映射文件：{mapping_file}")
    print(f"5. 主题解释文字报告：{report_file}")
    print(
        "6. 兴趣主题分布图："
        f"{FIGURE_DIR / 'cluster_interest_topic_distribution_labeled.png'}"
    )
    print(
        "7. 兴趣主题热力图："
        f"{FIGURE_DIR / 'cluster_interest_topic_heatmap.png'}"
    )


if __name__ == "__main__":
    main()