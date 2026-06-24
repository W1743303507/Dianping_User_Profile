from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# 大众点评用户基础画像构建与行为模式分析系统
# Streamlit 最终展示页面
# ============================================================

st.set_page_config(
    page_title="大众点评用户画像分析系统",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
WORDCLOUD_DIR = PROJECT_ROOT / "outputs" / "wordclouds"


# ============================================================
# 页面样式
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #6B7280;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }

    .insight-box {
        background-color: #F8FAFC;
        border-left: 5px solid #2563EB;
        padding: 1rem 1.1rem;
        border-radius: 0.35rem;
        margin: 0.6rem 0 1rem 0;
    }

    .warning-box {
        background-color: #FFFBEB;
        border-left: 5px solid #D97706;
        padding: 1rem 1.1rem;
        border-radius: 0.35rem;
        margin: 0.6rem 0 1rem 0;
    }

    .footer-note {
        color: #6B7280;
        font-size: 0.9rem;
        margin-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 数据读取工具
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(relative_path: str) -> pd.DataFrame:
    """
    读取 CSV 文件，优先使用 utf-8-sig 编码。
    """
    file_path = PROJECT_ROOT / relative_path

    if not file_path.exists():
        return pd.DataFrame()

    encodings = ["utf-8-sig", "utf-8", "gb18030"]

    for encoding in encodings:
        try:
            return pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue

    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_query_profile_data() -> pd.DataFrame:
    """
    加载用户查询页面需要的聚类、商户属性和语言风格数据。
    """
    cluster_df = load_csv(
        "data/processed/clustered_users_k4_labeled.csv"
    )

    attribute_df = load_csv(
        "data/processed/"
        "clustered_users_with_merchant_attribute_vector.csv"
    )

    style_df = load_csv(
        "data/processed/"
        "clustered_users_with_language_style_proxies.csv"
    )

    if cluster_df.empty:
        return pd.DataFrame()

    result_df = cluster_df.copy()

    if not attribute_df.empty:
        attribute_columns = [
            "reviewer",
            "dominant_merchant_attribute",
            "merchant_attribute_focus_pattern",
            "taste_attention_share",
            "environment_attention_share",
            "service_attention_share",
            "price_value_attention_share",
            "avg_taste_satisfaction",
            "avg_environment_satisfaction",
            "avg_service_satisfaction",
        ]

        available_attribute_columns = [
            column
            for column in attribute_columns
            if column in attribute_df.columns
        ]

        result_df = result_df.merge(
            attribute_df[available_attribute_columns]
            .drop_duplicates(subset=["reviewer"]),
            on="reviewer",
            how="left",
        )

    if not style_df.empty:
        style_columns = [
            "reviewer",
            "education_related_language_tendency",
            "age_related_expression_tendency",
            "gender_associated_language_style",
            "language_complexity_index",
            "youthful_expression_index",
        ]

        available_style_columns = [
            column
            for column in style_columns
            if column in style_df.columns
        ]

        result_df = result_df.merge(
            style_df[available_style_columns]
            .drop_duplicates(subset=["reviewer"]),
            on="reviewer",
            how="left",
        )

    return result_df


def get_existing_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> list[str]:
    """
    返回 DataFrame 中真实存在的字段。
    """
    return [
        column
        for column in columns
        if column in df.columns
    ]


def get_numeric_value(
    row: pd.Series,
    column_name: str,
    digits: int = 2,
    suffix: str = "",
) -> str:
    """
    安全格式化数值。
    """
    if column_name not in row.index:
        return "—"

    value = row[column_name]

    if pd.isna(value):
        return "—"

    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def get_integer_value(
    row: pd.Series,
    column_name: str,
) -> str:
    """
    安全格式化整数。
    """
    if column_name not in row.index:
        return "—"

    value = row[column_name]

    if pd.isna(value):
        return "—"

    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return str(value)


def show_image(
    file_name: str,
    caption: str | None = None,
    folder: Path = FIGURE_DIR,
):
    """
    安全展示图片。
    """
    file_path = folder / file_name

    if file_path.exists():
        st.image(
            str(file_path),
            caption=caption,
            use_container_width=True,
        )
    else:
        st.warning(f"未找到图表文件：{file_name}")


def filter_cluster(
    df: pd.DataFrame,
    cluster_id: int,
) -> pd.DataFrame:
    """
    按群体编号过滤数据。
    """
    if df.empty or "cluster" not in df.columns:
        return pd.DataFrame()

    cluster_series = pd.to_numeric(
        df["cluster"],
        errors="coerce",
    )

    return df.loc[
        cluster_series == cluster_id
    ].copy()


def create_horizontal_bar(
    df: pd.DataFrame,
    label_column: str,
    value_column: str,
    title: str,
    top_n: int | None = None,
):
    """
    创建通用横向柱状图。
    """
    plot_df = df.copy()

    if top_n is not None:
        plot_df = plot_df.head(top_n)

    plot_df = plot_df.sort_values(
        by=value_column,
        ascending=True,
    )

    figure = px.bar(
        plot_df,
        x=value_column,
        y=label_column,
        orientation="h",
        text=value_column,
        title=title,
    )

    figure.update_layout(
        height=520,
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20,
        ),
        xaxis_title="",
        yaxis_title="",
    )

    figure.update_traces(
        texttemplate="%{text}",
        textposition="outside",
        cliponaxis=False,
    )

    return figure


# ============================================================
# 静态解释内容
# ============================================================

CLUSTER_INTERPRETATIONS = {
    0: {
        "群体名称": "简洁高满意型",
        "核心特征": (
            "整体评分高且稳定，评论文本较短，"
            "属于快速表达正向用餐体验的用户群体。"
        ),
        "商户属性": (
            "味道与菜品质量是主要关注点，"
            "同时对价格与服务保持较均衡关注。"
        ),
        "运营启示": (
            "保持菜品与服务稳定性，并利用会员积分、"
            "菜品评价引导等方式提高复购和评论深度。"
        ),
    },
    1: {
        "群体名称": "审慎评价型",
        "核心特征": (
            "平均评分相对较低、评分波动更大，"
            "更容易对不同餐厅体验作出区分。"
        ),
        "商户属性": (
            "对服务、排队、等位、上菜效率等流程问题更敏感。"
        ),
        "运营启示": (
            "重点改善服务响应、排队管理、出品稳定性和"
            "负面评价闭环处理。"
        ),
    },
    2: {
        "群体名称": "高频探索型",
        "核心特征": (
            "评论频率高、到访餐厅数量多、活跃周期长，"
            "属于持续进行餐饮探索的用户。"
        ),
        "商户属性": (
            "更关注招牌菜、热菜口味和具体菜品体验。"
        ),
        "运营启示": (
            "适合新品试吃、跨店推荐、美食榜单、"
            "主题活动和餐饮路线推荐。"
        ),
    },
    3: {
        "群体名称": "深度内容分享型",
        "核心特征": (
            "评论文本长、喜欢菜品填写比例高、"
            "内容细节丰富且互动表现相对较好。"
        ),
        "商户属性": (
            "菜品质量关注最突出，尤其关注具体食材、"
            "口感、点心和招牌菜。"
        ),
        "运营启示": (
            "适合优质点评激励、招牌菜推荐官、"
            "图文内容展示和餐厅口碑共创。"
        ),
    },
}


# ============================================================
# 加载系统数据
# ============================================================

profile_summary_df = load_csv(
    "outputs/tables/cluster_profile_labeled_summary.csv"
)

merchant_overall_df = load_csv(
    "outputs/tables/"
    "overall_merchant_attribute_attention_summary.csv"
)

merchant_vector_df = load_csv(
    "outputs/tables/"
    "cluster_merchant_attribute_preference_vector.csv"
)

food_overall_df = load_csv(
    "outputs/tables/favorite_food_overall_frequency.csv"
)

food_cluster_df = load_csv(
    "outputs/tables/favorite_food_by_cluster_frequency.csv"
)

food_cluster_stats_df = load_csv(
    "outputs/tables/favorite_food_cluster_statistics.csv"
)

lda_topic_df = load_csv(
    "outputs/tables/lda_topic_summary_labeled.csv"
)

lda_cluster_df = load_csv(
    "outputs/tables/cluster_topic_distribution_labeled.csv"
)

cluster_interest_df = load_csv(
    "outputs/tables/cluster_interest_interpretation.csv"
)

lda_statistics_df = load_csv(
    "outputs/tables/lda_topic_model_statistics.csv"
)

language_summary_df = load_csv(
    "outputs/tables/cluster_language_style_proxy_summary.csv"
)

cluster_name_map = {}

if not profile_summary_df.empty:
    for _, row in profile_summary_df.iterrows():
        cluster_name_map[int(row["cluster"])] = row[
            "cluster_profile_name"
        ]

if not cluster_name_map:
    cluster_name_map = {
        0: "简洁高满意型",
        1: "审慎评价型",
        2: "高频探索型",
        3: "深度内容分享型",
    }

cluster_options = {
    f"群体 {cluster_id}：{cluster_name}": cluster_id
    for cluster_id, cluster_name in cluster_name_map.items()
}


# ============================================================
# 侧边栏
# ============================================================

with st.sidebar:
    st.markdown("## 🍽️ 用户画像分析系统")
    st.caption(
        "基于大众点评广州粤菜餐厅评论数据构建"
    )

    st.divider()

    st.markdown("### 系统能力")
    st.markdown(
        """
        - 用户基础画像构建  
        - K-Means 用户群体聚类  
        - 商户属性偏好向量  
        - Favorite_foods 菜品偏好  
        - LDA 兴趣主题挖掘  
        - 语言风格代理指标分析  
        """
    )

    st.divider()

    core_files = [
        TABLE_DIR / "cluster_profile_labeled_summary.csv",
        TABLE_DIR / "favorite_food_overall_frequency.csv",
        TABLE_DIR / "lda_topic_summary_labeled.csv",
        TABLE_DIR / "cluster_language_style_proxy_summary.csv",
    ]

    missing_core_files = [
        file_path.name
        for file_path in core_files
        if not file_path.exists()
    ]

    if missing_core_files:
        st.warning(
            "部分核心结果文件未找到：\n"
            + "\n".join(missing_core_files)
        )
    else:
        st.success("核心分析结果文件已检测完成")

    st.divider()

    st.caption(
        "说明：教育、年龄和性别相关内容仅为"
        "评论文本语言风格的统计性代理指标，"
        "不用于推断用户真实身份。"
    )


# ============================================================
# 页面标题与 Tabs
# ============================================================

st.markdown(
    '<div class="main-title">大众点评用户基础画像构建与行为模式分析</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    '基于广州粤菜餐厅评论数据的用户聚类、兴趣偏好与语言风格分析系统'
    '</div>',
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "📊 项目总览",
        "👥 用户聚类画像",
        "🏪 商户属性偏好",
        "🥢 菜品偏好分析",
        "🧠 LDA 兴趣主题",
        "🗣️ 语言风格代理指标",
        "🔎 用户画像查询",
    ]
)


# ============================================================
# Tab 1：项目总览
# ============================================================

with tabs[0]:
    st.markdown(
        '<div class="section-title">项目总体结果</div>',
        unsafe_allow_html=True,
    )

    metric_col_1, metric_col_2, metric_col_3, metric_col_4, metric_col_5 = (
        st.columns(5)
    )

    metric_col_1.metric(
        "原始评论数",
        "467,455",
    )

    metric_col_2.metric(
        "清洗后评论数",
        "453,838",
    )

    metric_col_3.metric(
        "用户数量",
        "294,084",
    )

    metric_col_4.metric(
        "聚类用户数",
        "33,026",
    )

    metric_col_5.metric(
        "LDA 兴趣主题数",
        "4",
    )

    st.markdown(
        """
        <div class="insight-box">
        <b>项目核心结论：</b>
        本研究从用户消费行为、评分行为、商户探索行为、文本表达、
        菜品偏好、商户属性关注和语言风格等多个维度构建用户画像，
        最终识别出四类具有明显差异的餐饮消费用户群体。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">分析流程</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ```text
        原始评论数据
            ↓
        数据清洗与字段标准化
            ↓
        用户级特征工程
            ↓
        K-Means 用户群体聚类
            ↓
        商户属性偏好 + 菜品偏好 + LDA兴趣主题
            ↓
        语言风格代理指标
            ↓
        四类用户群体综合画像
        ```
        """
    )

    left_column, right_column = st.columns(2)

    with left_column:
        show_image(
            "cluster_size_distribution.png",
            "四类用户群体规模分布",
        )

    with right_column:
        show_image(
            "kmeans_pca_scatter_k4.png",
            "K-Means 聚类 PCA 二维可视化",
        )

    st.markdown(
        '<div class="section-title">四类用户群体概览</div>',
        unsafe_allow_html=True,
    )

    if not profile_summary_df.empty:
        overview_columns = [
            "cluster",
            "cluster_profile_name",
            "用户数量",
            "用户占比(%)",
            "平均整体评分",
            "平均评论数量",
            "平均评论长度",
            "画像描述",
        ]

        st.dataframe(
            profile_summary_df[
                get_existing_columns(
                    profile_summary_df,
                    overview_columns,
                )
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("未读取到群体画像汇总表。")


# ============================================================
# Tab 2：用户聚类画像
# ============================================================

with tabs[1]:
    st.markdown(
        '<div class="section-title">K-Means 用户群体聚类结果</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="insight-box">
        最终采用 K=4 的聚类方案。该方案在候选 K 值中具有更好的轮廓系数表现，
        同时兼顾群体可解释性与实际业务分析价值。
        </div>
        """,
        unsafe_allow_html=True,
    )

    diagnostics_col_1, diagnostics_col_2 = st.columns(2)

    with diagnostics_col_1:
        show_image(
            "kmeans_elbow_curve.png",
            "K-Means 肘部法曲线",
        )

    with diagnostics_col_2:
        show_image(
            "kmeans_silhouette_curve.png",
            "不同 K 值的轮廓系数",
        )

    profile_col_1, profile_col_2 = st.columns(2)

    with profile_col_1:
        show_image(
            "cluster_profile_heatmap.png",
            "四类用户群体特征热力图",
        )

    with profile_col_2:
        show_image(
            "cluster_profile_radar.png",
            "四类用户群体画像雷达图",
        )

    selected_cluster_label = st.selectbox(
        "选择要查看的用户群体",
        options=list(cluster_options.keys()),
        key="cluster_profile_selector",
    )

    selected_cluster_id = cluster_options[
        selected_cluster_label
    ]

    selected_cluster_name = cluster_name_map[
        selected_cluster_id
    ]

    selected_profile = CLUSTER_INTERPRETATIONS[
        selected_cluster_id
    ]

    st.markdown(
        f"### 群体 {selected_cluster_id}：{selected_cluster_name}"
    )

    metric_source_df = filter_cluster(
        profile_summary_df,
        selected_cluster_id,
    )

    if not metric_source_df.empty:
        row = metric_source_df.iloc[0]

        group_metric_1, group_metric_2, group_metric_3, group_metric_4 = (
            st.columns(4)
        )

        group_metric_1.metric(
            "用户数量",
            get_integer_value(row, "用户数量"),
        )

        group_metric_2.metric(
            "用户占比",
            get_numeric_value(
                row,
                "用户占比(%)",
                digits=2,
                suffix="%",
            ),
        )

        group_metric_3.metric(
            "平均整体评分",
            get_numeric_value(
                row,
                "平均整体评分",
            ),
        )

        group_metric_4.metric(
            "平均评论数量",
            get_numeric_value(
                row,
                "平均评论数量",
            ),
        )

    st.markdown(
        f"""
        <div class="insight-box">
        <b>群体特点：</b>{selected_profile["核心特征"]}<br><br>
        <b>商户属性关注：</b>{selected_profile["商户属性"]}<br><br>
        <b>运营启示：</b>{selected_profile["运营启示"]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not profile_summary_df.empty:
        st.markdown("#### 群体画像指标明细")

        detail_columns = [
            "平均评论数量",
            "平均整体评分",
            "平均评分波动",
            "平均味道评分",
            "平均环境评分",
            "平均服务评分",
            "平均评论长度",
            "平均句长",
            "平均词汇多样性",
            "喜欢菜品填写比例",
            "平均获赞数量",
            "平均活跃自然月数量",
        ]

        detail_data = metric_source_df[
            get_existing_columns(
                metric_source_df,
                detail_columns,
            )
        ].T.reset_index()

        detail_data.columns = [
            "画像指标",
            "群体平均值",
        ]

        st.dataframe(
            detail_data,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# Tab 3：商户属性偏好
# ============================================================

with tabs[2]:
    st.markdown(
        '<div class="section-title">商户属性偏好向量</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="insight-box">
        用户商户属性偏好向量由四个维度构成：
        味道与菜品质量、环境与氛围、服务与到店流程、价格与性价比。
        该向量反映用户在评论中更常关注什么，而不是简单反映满意度。
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not merchant_overall_df.empty:
        overall_attribute_chart = create_horizontal_bar(
            merchant_overall_df,
            label_column="属性名称",
            value_column="总提及次数",
            title="总体商户属性关注排序",
        )

        st.plotly_chart(
            overall_attribute_chart,
            use_container_width=True,
        )

        st.dataframe(
            merchant_overall_df,
            use_container_width=True,
            hide_index=True,
        )

    merchant_col_1, merchant_col_2 = st.columns(2)

    with merchant_col_1:
        show_image(
            "cluster_merchant_attribute_radar.png",
            "四类用户群体商户属性偏好雷达图",
        )

    with merchant_col_2:
        show_image(
            "cluster_merchant_attribute_heatmap.png",
            "四类用户群体商户属性偏好热力图",
        )

    show_image(
        "cluster_dominant_merchant_attribute_distribution.png",
        "不同群体的主导商户属性关注分布",
    )

    selected_merchant_cluster_label = st.selectbox(
        "选择群体查看商户属性偏好",
        options=list(cluster_options.keys()),
        key="merchant_cluster_selector",
    )

    selected_merchant_cluster_id = cluster_options[
        selected_merchant_cluster_label
    ]

    selected_merchant_df = filter_cluster(
        merchant_vector_df,
        selected_merchant_cluster_id,
    )

    if not selected_merchant_df.empty:
        merchant_row = selected_merchant_df.iloc[0]

        preference_mapping = {
            "味道与菜品质量": (
                "taste_group_attention_share"
            ),
            "环境与氛围": (
                "environment_group_attention_share"
            ),
            "服务与到店流程": (
                "service_group_attention_share"
            ),
            "价格与性价比": (
                "price_value_group_attention_share"
            ),
        }

        preference_rows = []

        for label, column_name in preference_mapping.items():
            if column_name in merchant_row.index:
                preference_rows.append(
                    {
                        "商户属性": label,
                        "关注占比": merchant_row[column_name],
                    }
                )

        preference_df = pd.DataFrame(preference_rows)

        if not preference_df.empty:
            preference_chart = create_horizontal_bar(
                preference_df,
                label_column="商户属性",
                value_column="关注占比",
                title=(
                    f"群体 {selected_merchant_cluster_id}："
                    f"{cluster_name_map[selected_merchant_cluster_id]}"
                    "的商户属性偏好"
                ),
            )

            preference_chart.update_traces(
                texttemplate="%{text:.2%}",
            )

            preference_chart.update_xaxes(
                tickformat=".0%",
            )

            st.plotly_chart(
                preference_chart,
                use_container_width=True,
            )

        if "dominant_group_attribute" in merchant_row.index:
            st.info(
                "该群体的主导商户属性关注为："
                f"**{merchant_row['dominant_group_attribute']}**"
            )


# ============================================================
# Tab 4：菜品偏好
# ============================================================

with tabs[3]:
    st.markdown(
        '<div class="section-title">Favorite_foods 菜品偏好分析</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="insight-box">
        从 53,974 条包含喜欢菜品记录的评论中，
        共解析出 116,534 次菜品提及和 8,235 种不同菜品。
        结果反映用户主动填写的显性菜品偏好。
        </div>
        """,
        unsafe_allow_html=True,
    )

    food_col_1, food_col_2 = st.columns([1.15, 0.85])

    with food_col_1:
        if not food_overall_df.empty:
            overall_food_chart = create_horizontal_bar(
                food_overall_df,
                label_column="菜品名称",
                value_column="提及次数",
                title="总体最喜欢菜品 Top15",
                top_n=15,
            )

            st.plotly_chart(
                overall_food_chart,
                use_container_width=True,
            )

    with food_col_2:
        show_image(
            "favorite_food_overall_wordcloud.png",
            "总体喜欢菜品词云",
            folder=WORDCLOUD_DIR,
        )

    selected_food_cluster_label = st.selectbox(
        "选择群体查看菜品偏好",
        options=list(cluster_options.keys()),
        key="food_cluster_selector",
    )

    selected_food_cluster_id = cluster_options[
        selected_food_cluster_label
    ]

    selected_food_df = filter_cluster(
        food_cluster_df,
        selected_food_cluster_id,
    )

    selected_food_stats_df = filter_cluster(
        food_cluster_stats_df,
        selected_food_cluster_id,
    )

    if not selected_food_stats_df.empty:
        food_stat_row = selected_food_stats_df.iloc[0]

        food_metric_1, food_metric_2, food_metric_3 = st.columns(3)

        food_metric_1.metric(
            "菜品提及总次数",
            get_integer_value(
                food_stat_row,
                "菜品提及总次数",
            ),
        )

        food_metric_2.metric(
            "不同菜品数量",
            get_integer_value(
                food_stat_row,
                "不同菜品数量",
            ),
        )

        top_food_name = (
            food_stat_row["Top1菜品"]
            if "Top1菜品" in food_stat_row.index
            else "—"
        )

        food_metric_3.metric(
            "群体 Top1 菜品",
            top_food_name,
        )

    food_detail_col_1, food_detail_col_2 = st.columns(
        [1.15, 0.85]
    )

    with food_detail_col_1:
        if not selected_food_df.empty:
            selected_food_chart = create_horizontal_bar(
                selected_food_df,
                label_column="菜品名称",
                value_column="提及次数",
                title=(
                    f"群体 {selected_food_cluster_id}："
                    f"{cluster_name_map[selected_food_cluster_id]}"
                    "喜欢菜品 Top15"
                ),
                top_n=15,
            )

            st.plotly_chart(
                selected_food_chart,
                use_container_width=True,
            )

            st.dataframe(
                selected_food_df.head(20),
                use_container_width=True,
                hide_index=True,
            )

    with food_detail_col_2:
        show_image(
            (
                f"favorite_food_cluster_"
                f"{selected_food_cluster_id}_wordcloud.png"
            ),
            (
                f"群体 {selected_food_cluster_id}："
                f"{cluster_name_map[selected_food_cluster_id]}"
                "菜品词云"
            ),
            folder=WORDCLOUD_DIR,
        )


# ============================================================
# Tab 5：LDA 兴趣主题
# ============================================================

with tabs[4]:
    st.markdown(
        '<div class="section-title">LDA 餐饮兴趣主题挖掘</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="insight-box">
        LDA 模型将 Content_review 与 Favorite_foods 共同作为输入，
        最终识别出四个餐饮兴趣主题。为避免大规模群体主导主题模型，
        训练阶段采用四类用户群体均衡抽样。
        </div>
        """,
        unsafe_allow_html=True,
    )

    lda_metric_1, lda_metric_2, lda_metric_3 = st.columns(3)

    final_topic_count = "4"
    final_coherence = "0.438525"
    final_perplexity = "-7.818486"

    if not lda_statistics_df.empty:
        metric_map = dict(
            zip(
                lda_statistics_df["指标"],
                lda_statistics_df["数值"],
            )
        )

        final_topic_count = str(
            metric_map.get(
                "最终主题数量",
                final_topic_count,
            )
        )

        final_coherence = str(
            metric_map.get(
                "最终CoherenceScore",
                final_coherence,
            )
        )

        final_perplexity = str(
            metric_map.get(
                "最终LogPerplexity",
                final_perplexity,
            )
        )

    lda_metric_1.metric(
        "最终主题数量",
        final_topic_count,
    )

    lda_metric_2.metric(
        "Coherence Score",
        final_coherence,
    )

    lda_metric_3.metric(
        "Log Perplexity",
        final_perplexity,
    )

    lda_col_1, lda_col_2 = st.columns(2)

    with lda_col_1:
        show_image(
            "lda_coherence_score_curve.png",
            "不同主题数量的 Coherence Score",
        )

    with lda_col_2:
        show_image(
            "cluster_interest_topic_distribution_labeled.png",
            "不同用户群体的餐饮兴趣主题分布",
        )

    show_image(
        "cluster_interest_topic_heatmap.png",
        "不同群体兴趣主题差异热力图",
    )

    st.markdown("### 四类 LDA 餐饮兴趣主题")

    if not lda_topic_df.empty:
        topic_columns = [
            "topic_id",
            "正式主题名称",
            "兴趣标签",
            "主题关键词",
            "主题说明",
        ]

        st.dataframe(
            lda_topic_df[
                get_existing_columns(
                    lda_topic_df,
                    topic_columns,
                )
            ],
            use_container_width=True,
            hide_index=True,
        )

    selected_lda_cluster_label = st.selectbox(
        "选择群体查看主要兴趣主题",
        options=list(cluster_options.keys()),
        key="lda_cluster_selector",
    )

    selected_lda_cluster_id = cluster_options[
        selected_lda_cluster_label
    ]

    selected_interest_df = filter_cluster(
        cluster_interest_df,
        selected_lda_cluster_id,
    )

    if not selected_interest_df.empty:
        interest_row = selected_interest_df.iloc[0]

        primary_topic = interest_row.get(
            "主要兴趣主题",
            "—",
        )

        secondary_topic = interest_row.get(
            "次级兴趣主题",
            "—",
        )

        primary_probability = interest_row.get(
            "主要主题概率",
            None,
        )

        secondary_probability = interest_row.get(
            "次级主题概率",
            None,
        )

        interest_metric_1, interest_metric_2 = st.columns(2)

        interest_metric_1.metric(
            "主要兴趣主题",
            primary_topic,
            (
                f"{float(primary_probability):.2%}"
                if pd.notna(primary_probability)
                else None
            ),
        )

        interest_metric_2.metric(
            "次级兴趣主题",
            secondary_topic,
            (
                f"{float(secondary_probability):.2%}"
                if pd.notna(secondary_probability)
                else None
            ),
        )

        if "群体兴趣解释" in interest_row.index:
            st.info(
                interest_row["群体兴趣解释"]
            )

    with st.expander("查看各主题关键词图"):
        topic_image_columns = st.columns(2)

        for topic_id in range(4):
            with topic_image_columns[topic_id % 2]:
                show_image(
                    f"lda_topic_{topic_id}_keywords.png",
                    f"主题 {topic_id} 关键词权重",
                )


# ============================================================
# Tab 6：语言风格代理指标
# ============================================================

with tabs[5]:
    st.markdown(
        '<div class="section-title">语言风格代理指标分析</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="warning-box">
        <b>重要说明：</b>
        语言复杂度、年轻化网络表达和性别关联词信号，
        仅反映评论文本中的表达风格差异。
        它们不等同于用户真实教育水平、年龄或性别，
        不用于个人身份识别和个体层面判断。
        </div>
        """,
        unsafe_allow_html=True,
    )

    show_image(
        "cluster_language_style_proxy_heatmap.png",
        "不同用户群体语言风格代理指标差异",
    )

    style_col_1, style_col_2 = st.columns(2)

    with style_col_1:
        show_image(
            "cluster_language_complexity_distribution.png",
            "不同群体语言复杂度倾向分布",
        )

    with style_col_2:
        show_image(
            "cluster_age_expression_distribution.png",
            "不同群体年龄关联表达倾向分布",
        )

    with st.expander(
        "查看性别关联语言风格信号分布与限制说明"
    ):
        show_image(
            "cluster_gender_associated_language_distribution.png",
            "不同群体性别关联语言风格信号分布",
        )

        st.caption(
            "该图只统计特定词典中的语言信号。"
            "餐饮语境中的“甜品、下午茶、拍照、颜值”等词汇"
            "本身可能具有场景偏差，因此不应被用于推断用户真实性别。"
        )

    if not language_summary_df.empty:
        st.markdown("### 四类群体语言风格指标汇总")

        language_columns = [
            "cluster",
            "cluster_profile_name",
            "用户数量",
            "平均语言复杂度指数",
            "平均年轻化表达指数",
            "平均逻辑连接词每百字次数",
            "平均正式分析词每百字次数",
            "平均年轻化网络词每百字次数",
            "平均女性关联词每百字次数",
            "平均男性关联词每百字次数",
        ]

        st.dataframe(
            language_summary_df[
                get_existing_columns(
                    language_summary_df,
                    language_columns,
                )
            ],
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# Tab 7：用户画像查询
# ============================================================

with tabs[6]:
    st.markdown(
        '<div class="section-title">用户画像查询与群体筛选</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "该页面仅展示项目数据中的聚类用户画像结果，"
        "用于系统演示和群体特征查看。"
    )

    query_df = load_query_profile_data()

    if query_df.empty:
        st.warning(
            "未读取到聚类用户查询数据，请检查处理结果文件。"
        )
    else:
        filter_col_1, filter_col_2 = st.columns([1, 1])

        with filter_col_1:
            selected_query_cluster_name = st.selectbox(
                "按用户群体筛选",
                options=["全部用户"] + list(
                    cluster_options.keys()
                ),
                key="query_cluster_selector",
            )

        with filter_col_2:
            reviewer_keyword = st.text_input(
                "按用户名关键词搜索",
                placeholder="输入 reviewer 名称或其中一部分",
            )

        filtered_query_df = query_df.copy()

        if selected_query_cluster_name != "全部用户":
            selected_query_cluster_id = cluster_options[
                selected_query_cluster_name
            ]

            filtered_query_df = filter_cluster(
                filtered_query_df,
                selected_query_cluster_id,
            )

        if reviewer_keyword.strip():
            filtered_query_df = filtered_query_df.loc[
                filtered_query_df["reviewer"]
                .astype(str)
                .str.contains(
                    reviewer_keyword.strip(),
                    case=False,
                    na=False,
                )
            ]

        st.metric(
            "当前筛选结果用户数",
            f"{len(filtered_query_df):,}",
        )

        query_columns = [
            "reviewer",
            "cluster",
            "cluster_profile_name",
            "review_count",
            "avg_rating",
            "merchant_count",
            "avg_text_char_count",
            "dominant_merchant_attribute",
            "merchant_attribute_focus_pattern",
            "education_related_language_tendency",
            "age_related_expression_tendency",
            "gender_associated_language_style",
        ]

        available_query_columns = get_existing_columns(
            filtered_query_df,
            query_columns,
        )

        display_query_df = filtered_query_df[
            available_query_columns
        ].copy()

        rename_map = {
            "reviewer": "用户名称",
            "cluster": "群体编号",
            "cluster_profile_name": "群体名称",
            "review_count": "评论数量",
            "avg_rating": "平均评分",
            "merchant_count": "餐厅数量",
            "avg_text_char_count": "平均评论长度",
            "dominant_merchant_attribute": "主导商户属性",
            "merchant_attribute_focus_pattern": "商户属性关注模式",
            "education_related_language_tendency": "语言复杂度倾向",
            "age_related_expression_tendency": "年龄关联表达倾向",
            "gender_associated_language_style": "性别关联语言风格",
        }

        display_query_df = display_query_df.rename(
            columns=rename_map
        )

        st.dataframe(
            display_query_df.head(500),
            use_container_width=True,
            hide_index=True,
        )

        download_csv = display_query_df.to_csv(
            index=False,
            encoding="utf-8-sig",
        ).encode("utf-8-sig")

        st.download_button(
            label="下载当前筛选结果 CSV",
            data=download_csv,
            file_name="dianping_user_profile_filtered_result.csv",
            mime="text/csv",
        )


# ============================================================
# 页脚
# ============================================================

st.markdown(
    """
    <div class="footer-note">
    数据来源：大众点评广州粤菜餐厅评论数据。<br>
    本系统中的语言复杂度、年龄关联表达及性别关联词结果，
    均为文本语言风格代理指标，仅用于群体层面的探索性分析。
    </div>
    """,
    unsafe_allow_html=True,
)