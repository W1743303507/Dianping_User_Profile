from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs" / "figures" / "report_diagrams"
DPI = 300

FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyh.ttf"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]


def detect_chinese_font():
    for font_path in FONT_CANDIDATES:
        if font_path.exists():
            return font_manager.FontProperties(fname=str(font_path))

    fallback_names = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in fallback_names:
        if name in available:
            return font_manager.FontProperties(family=name)

    return font_manager.FontProperties()


FONT = detect_chinese_font()


def setup_matplotlib():
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    try:
        plt.rcParams["font.family"] = FONT.get_name()
    except Exception:
        pass


def create_canvas(title, figsize=(14, 8)):
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5,
        0.965,
        title,
        ha="center",
        va="top",
        fontsize=22,
        fontweight="bold",
        fontproperties=FONT,
        color="#1f2933",
    )
    return fig, ax


def wrap_text(text, width=14):
    wrapped_lines = []
    for paragraph in str(text).splitlines():
        if not paragraph:
            wrapped_lines.append("")
            continue

        current = ""
        current_width = 0.0
        for char in paragraph:
            char_width = 0.55 if char.isascii() else 1.0
            if current and current_width + char_width > width:
                wrapped_lines.append(current)
                current = char
                current_width = char_width
            else:
                current += char
                current_width += char_width
        if current:
            wrapped_lines.append(current)
    return "\n".join(wrapped_lines)


def add_box(
    ax,
    x,
    y,
    w,
    h,
    text,
    face="#F7FAFC",
    edge="#3B6EA8",
    fontsize=11,
    weight="normal",
    radius=0.025,
    lw=1.8,
    wrap=14,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(box)
    box.set_zorder(2)
    ax.text(
        x + w / 2,
        y + h / 2,
        wrap_text(text, wrap),
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        fontproperties=FONT,
        color="#17202A",
        linespacing=1.38,
        zorder=3,
    )
    return box


def add_arrow(ax, start, end, color="#4B5563", lw=1.8, style="-|>", rad=0.0):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=15,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=3,
        shrinkB=3,
    )
    arrow.set_zorder(1)
    ax.add_patch(arrow)
    return arrow


def add_layer_band(ax, y, h, label, color):
    band = FancyBboxPatch(
        (0.035, y),
        0.93,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.018",
        linewidth=1.2,
        edgecolor=color,
        facecolor=color,
        alpha=0.11,
    )
    ax.add_patch(band)
    band.set_zorder(0)
    ax.text(
        0.083,
        y + h / 2,
        wrap_text(label, 5),
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        fontproperties=FONT,
        color=color,
        linespacing=1.2,
        zorder=2,
    )


def save_figure(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(str(path))


def diagram_system_architecture():
    fig, ax = create_canvas("大众点评用户画像与行为模式分析系统总体架构")

    layers = [
        (0.735, 0.16, "数据层", "#2C7A7B"),
        (0.535, 0.16, "数据处理与特征层", "#2B6CB0"),
        (0.335, 0.16, "分析建模层", "#6B46C1"),
        (0.135, 0.16, "应用展示层", "#B7791F"),
    ]
    for y, h, label, color in layers:
        add_layer_band(ax, y, h, label, color)

    add_box(ax, 0.13, 0.775, 0.23, 0.08, "原始大众点评评论数据", "#E6FFFA", "#2C7A7B", 13, "bold", wrap=12)
    add_box(
        ax,
        0.41,
        0.75,
        0.49,
        0.13,
        "字段：Review_ID、Merchant、Rating、Score_taste、Score_environment、Score_service、Price_per_person、Time、Content_review、Favorite_foods等",
        "#E6FFFA",
        "#2C7A7B",
        10,
        wrap=42,
    )

    feature_items = [
        "数据清洗与字段标准化",
        "用户级特征工程",
        "评论文本分词与关键词提取",
        "商户属性偏好向量",
        "语言风格代理指标",
    ]
    xs = [0.13, 0.29, 0.45, 0.61, 0.77]
    for x, item in zip(xs, feature_items):
        add_box(ax, x, 0.575, 0.12, 0.08, item, "#EBF8FF", "#2B6CB0", 10, wrap=8)

    model_items = [
        "K-Means用户聚类",
        "Favorite_foods菜品偏好统计",
        "LDA餐饮兴趣主题模型",
        "群体画像与行为模式分析",
    ]
    xs = [0.16, 0.36, 0.56, 0.76]
    for x, item in zip(xs, model_items):
        add_box(ax, x, 0.375, 0.15, 0.08, item, "#F3E8FF", "#6B46C1", 10, wrap=10)

    app_items = ["Streamlit可视化系统", "用户群体画像", "商户属性偏好", "菜品偏好", "兴趣主题", "用户画像查询"]
    xs = [0.12, 0.265, 0.41, 0.555, 0.70, 0.845]
    for x, item in zip(xs, app_items):
        add_box(ax, x, 0.175, 0.11, 0.08, item, "#FFF8E1", "#B7791F", 9.5, wrap=8)

    for y1, y2 in [(0.735, 0.695), (0.535, 0.495), (0.335, 0.295)]:
        add_arrow(ax, (0.5, y1), (0.5, y2), color="#566573", lw=2.0)

    save_figure(fig, "图3-1_system_architecture.png")


def diagram_data_processing_flow():
    fig, ax = create_canvas("用户画像构建与行为模式分析流程")

    top_nodes = [
        ("原始评论数据", 0.055),
        ("数据质量审计", 0.205),
        ("去重、缺失值与异常值处理", 0.355),
        ("清洗后评论数据", 0.505),
        ("用户级聚合", 0.655),
        ("构建评分、消费、互动、文本、时间、菜品等特征", 0.805),
    ]
    for text, x in top_nodes:
        add_box(ax, x, 0.66, 0.115, 0.095, text, "#E8F5E9", "#2E7D32", 10, wrap=10)
    for i in range(len(top_nodes) - 1):
        add_arrow(ax, (top_nodes[i][1] + 0.115, 0.707), (top_nodes[i + 1][1], 0.707), "#4B5563")

    add_arrow(ax, (0.862, 0.66), (0.76, 0.55), "#4B5563", rad=-0.25)
    add_box(ax, 0.68, 0.43, 0.17, 0.10, "K-Means聚类", "#F3E8FF", "#6B46C1", 13, "bold", wrap=12)
    add_arrow(ax, (0.68, 0.48), (0.56, 0.48), "#4B5563")
    add_box(
        ax,
        0.34,
        0.39,
        0.20,
        0.18,
        "四类用户群体\n简洁高满意型\n审慎评价型\n高频探索型\n深度内容分享型",
        "#FDF2F8",
        "#BE185D",
        10.5,
        "bold",
        wrap=11,
    )
    add_arrow(ax, (0.34, 0.48), (0.20, 0.48), "#4B5563")
    add_box(
        ax,
        0.055,
        0.36,
        0.15,
        0.24,
        "商户属性偏好分析\nFavorite_foods菜品偏好分析\nLDA兴趣主题挖掘\n语言风格代理指标",
        "#EBF8FF",
        "#2B6CB0",
        9.8,
        wrap=12,
    )
    add_arrow(ax, (0.13, 0.36), (0.13, 0.26), "#4B5563")
    add_box(
        ax,
        0.34,
        0.17,
        0.28,
        0.10,
        "Streamlit系统展示与结果导出",
        "#FFF8E1",
        "#B7791F",
        13,
        "bold",
        wrap=16,
    )
    add_arrow(ax, (0.205, 0.23), (0.34, 0.22), "#4B5563", rad=-0.1)

    save_figure(fig, "图3-2_data_processing_flow.png")


def diagram_user_feature_system():
    fig, ax = create_canvas("用户基础画像特征体系")

    add_box(ax, 0.405, 0.45, 0.19, 0.12, "用户基础画像", "#FFF8E1", "#B7791F", 17, "bold", wrap=8)

    modules = [
        ("消费与评分特征\n平均评分\n味道、环境、服务评分\n人均消费\n评分波动", 0.375, 0.73, "#E6FFFA", "#2C7A7B"),
        ("活跃与探索特征\n评论次数\n餐厅数量\n活跃月数\n餐厅探索比例", 0.07, 0.59, "#EBF8FF", "#2B6CB0"),
        ("互动特征\n点赞数量\n回复数量\n用户等级\n用户排名", 0.07, 0.34, "#F3E8FF", "#6B46C1"),
        ("文本表达特征\n评论长度\n平均句长\n词汇多样性\n情绪表达比例", 0.07, 0.09, "#FDF2F8", "#BE185D"),
        ("商户属性偏好\n味道与菜品质量\n环境与氛围\n服务与到店流程\n价格与性价比", 0.68, 0.59, "#FFF8E1", "#B7791F"),
        ("菜品与兴趣特征\nFavorite_foods\n菜品提及次数\nLDA主题概率\n兴趣标签", 0.68, 0.34, "#F0FDF4", "#15803D"),
        ("语言风格代理指标\n语言复杂度倾向\n年轻化网络表达倾向\n性别关联语言信号", 0.68, 0.09, "#FEF2F2", "#B91C1C"),
    ]

    for text, x, y, face, edge in modules:
        add_box(ax, x, y, 0.25, 0.15, text, face, edge, 9.8, wrap=13)
        sx = x + 0.125
        sy = y + 0.075
        add_arrow(ax, (0.5, 0.51), (sx, sy), color=edge, lw=1.5, style="-", rad=0.05)

    save_figure(fig, "图3-3_user_feature_system.png")


def diagram_streamlit_modules():
    fig, ax = create_canvas("用户画像分析系统功能模块图")

    add_box(ax, 0.385, 0.43, 0.23, 0.13, "大众点评用户画像分析系统", "#FFF8E1", "#B7791F", 15, "bold", wrap=11)

    modules = [
        ("项目总览\n数据规模\n分析流程\n群体概览", 0.07, 0.66, "#E6FFFA", "#2C7A7B"),
        ("用户聚类画像\nK值选择\nPCA分布\n群体特征", 0.37, 0.70, "#F3E8FF", "#6B46C1"),
        ("商户属性偏好\n四维偏好向量\n群体对比", 0.67, 0.66, "#EBF8FF", "#2B6CB0"),
        ("菜品偏好分析\nTop菜品\n词云\n群体菜品差异", 0.07, 0.25, "#F0FDF4", "#15803D"),
        ("LDA兴趣主题\n主题关键词\n群体主题分布", 0.30, 0.12, "#FDF2F8", "#BE185D"),
        ("语言风格代理指标\n复杂度\n网络表达\n弱推断说明", 0.53, 0.12, "#FEF2F2", "#B91C1C"),
        ("用户画像查询\n用户筛选\n标签查看\n结果下载", 0.76, 0.25, "#FFF7ED", "#C2410C"),
    ]
    for text, x, y, face, edge in modules:
        add_box(ax, x, y, 0.17, 0.15, text, face, edge, 9.7, wrap=10)
        add_arrow(ax, (0.5, 0.495), (x + 0.085, y + 0.075), color=edge, lw=1.5, style="-", rad=0.05)

    save_figure(fig, "图3-4_streamlit_function_modules.png")


def diagram_user_query_flow():
    fig, ax = create_canvas("用户画像查询与结果导出流程")

    nodes = [
        ("进入Streamlit系统", 0.08, 0.68),
        ("选择用户群体或输入用户名关键词", 0.31, 0.68),
        ("读取聚类画像、商户属性向量、语言风格代理指标", 0.58, 0.68),
        ("汇总显示用户评论数量、平均评分、餐厅数量、群体标签、主导商户属性、兴趣标签", 0.58, 0.36),
        ("展示筛选结果表", 0.31, 0.36),
        ("下载CSV结果", 0.08, 0.36),
    ]
    sizes = [
        (0.15, 0.10),
        (0.19, 0.10),
        (0.26, 0.10),
        (0.26, 0.14),
        (0.19, 0.10),
        (0.15, 0.10),
    ]
    colors = [
        ("#E6FFFA", "#2C7A7B"),
        ("#EBF8FF", "#2B6CB0"),
        ("#F3E8FF", "#6B46C1"),
        ("#FFF8E1", "#B7791F"),
        ("#F0FDF4", "#15803D"),
        ("#FDF2F8", "#BE185D"),
    ]
    for (text, x, y), (w, h), (face, edge) in zip(nodes, sizes, colors):
        add_box(ax, x, y, w, h, text, face, edge, 11, "bold" if text in {"进入Streamlit系统", "下载CSV结果"} else "normal", wrap=15)

    add_arrow(ax, (0.23, 0.73), (0.31, 0.73))
    add_arrow(ax, (0.50, 0.73), (0.58, 0.73))
    add_arrow(ax, (0.71, 0.68), (0.71, 0.50))
    add_arrow(ax, (0.58, 0.43), (0.50, 0.41))
    add_arrow(ax, (0.31, 0.41), (0.23, 0.41))

    save_figure(fig, "图3-5_user_query_flow.png")


def main():
    setup_matplotlib()
    diagram_system_architecture()
    diagram_data_processing_flow()
    diagram_user_feature_system()
    diagram_streamlit_modules()
    diagram_user_query_flow()


if __name__ == "__main__":
    main()
