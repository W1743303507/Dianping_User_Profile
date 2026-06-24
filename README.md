# 基于大众点评餐厅评论数据的用户基础画像构建与行为模式分析系统

本项目面向大众点评餐厅评论数据，构建用户基础画像与行为模式分析流程，并提供 Streamlit 可视化系统用于查看用户群体画像、商户属性偏好、菜品偏好、兴趣主题和用户画像查询结果。

## 项目目标

- 对大众点评餐厅评论数据进行质量审计、清洗和字段标准化。
- 从评分、消费、互动、文本、时间、菜品和商户属性等维度构建用户级画像特征。
- 使用 K-Means 聚类识别典型用户群体，并解释不同群体的行为模式。
- 分析 Favorite_foods 菜品偏好、商户属性偏好和 LDA 餐饮兴趣主题。
- 设计语言风格代理指标，用于辅助观察不同群体的表达差异。
- 构建 Streamlit 可视化系统，支持项目总览、画像分析和用户查询。

## 数据说明

原始数据不上传 GitHub。运行项目前，请将原始评论数据放置到：

```text
data/raw/dianping_reviews.csv
```

由于文件体积和数据使用限制，`data/raw/` 与 `data/processed/` 下的数据文件默认不提交到 GitHub。仓库中仅保留数据目录说明文件。

## 项目目录结构

```text
Dianping_User_Profile/
├─ app/
│  └─ streamlit_app.py
├─ data/
│  └─ README.md
├─ docs/
│  └─ 工程实践报告.docx
├─ models/
│  └─ *.json
├─ outputs/
│  ├─ figures/
│  │  └─ report_diagrams/
│  ├─ tables/
│  └─ wordclouds/
├─ scripts/
│  ├─ 01_data_audit.py
│  ├─ 02_data_cleaning.py
│  ├─ 03_user_feature_engineering.py
│  ├─ 04_cluster_diagnostics.py
│  ├─ 05_final_clustering.py
│  ├─ 06_cluster_profile_labeling.py
│  ├─ 07_favorite_food_analysis.py
│  ├─ 08_lda_topic_model.py
│  ├─ 09_lda_topic_labeling.py
│  ├─ 10_merchant_attribute_preference.py
│  ├─ 11_language_style_weak_inference.py
│  └─ 12_generate_report_diagrams.py
├─ README.md
├─ requirements.txt
└─ .gitignore
```

## Conda 环境创建与依赖安装

建议使用 Python 3.10：

```powershell
conda create -n dianping_profile python=3.10 -y
conda activate dianping_profile
pip install -r requirements.txt
```

如果已经存在 `dianping_profile` 环境，可直接激活后安装依赖：

```powershell
conda activate dianping_profile
pip install -r requirements.txt
```

## 分析流程

1. 数据质量审计：检查字段、缺失值、重复数据和基础分布。
2. 数据清洗：处理去重、缺失值、异常值和字段标准化。
3. 用户特征工程：聚合评分、消费、互动、文本、时间和菜品等用户级特征。
4. K-Means 聚类：构建用户画像特征矩阵，完成聚类诊断和最终聚类。
5. 商户属性偏好：从评论文本与评分中构建味道、环境、服务、价格等偏好向量。
6. 菜品偏好：基于 Favorite_foods 统计整体和群体菜品偏好。
7. LDA 兴趣主题：挖掘餐饮兴趣主题，并分析群体主题分布。
8. 语言风格代理指标：构建语言复杂度、网络表达等弱推断指标。
9. Streamlit 系统：展示项目总览、聚类画像、偏好分析、主题结果和用户画像查询。

## 四类用户群体

- 简洁高满意型
- 审慎评价型
- 高频探索型
- 深度内容分享型

## 启动系统

```powershell
python -m streamlit run app\streamlit_app.py
```

## 重要声明

本项目中的教育、年龄和性别相关结果仅为基于评论文本构造的语言风格代理指标，用于工程实践中的群体表达差异观察，不代表用户真实身份，也不应用于个体身份判断或敏感属性推断。
