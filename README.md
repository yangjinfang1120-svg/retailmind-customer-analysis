# RetailMind

**RetailMind: Customer Behavior Analysis and Value Prediction System**  
**RetailMind：客户行为分析与客户价值预测系统**

## 项目简介

RetailMind 是一个面向零售场景的数据分析与机器学习项目，围绕客户消费行为分析、客户分群和客户价值预测展开。

项目基于在线零售交易数据，完成了从数据清洗、探索性分析、RFM 客户分群，到高价值客户识别与可视化仪表盘展示的完整分析流程。最终目标是把原始交易记录转化为可解释的业务洞察，并为客户运营、客户维护和营销策略提供数据支持。

## 项目目标

- 分析客户购买行为与消费分布特征
- 基于 RFM 方法完成客户分群
- 识别高价值客户、忠诚客户与流失风险客户
- 构建高价值客户识别模型
- 通过报告与仪表盘展示分析结果

## 项目亮点

- 完整覆盖数据分析项目的核心流程：数据清洗、EDA、客户分群、价值预测、可视化展示
- 将 Notebook 分析过程、`src/` 复用代码、报告文档和 Streamlit 仪表盘串成统一成果
- 不只停留在“看数据”，而是进一步回答“哪些客户最重要、该如何运营”
- 提供了较完整的项目交付物，适合作为 GitHub 项目、课程项目或作品集项目展示

## 数据概览

- 有效交易记录数：`400,916`
- 客户数：`4,312`
- 订单数：`19,213`
- 数据时间范围：`2009-12-01 07:45:00` 到 `2010-12-09 20:01:00`
- 总销售额：`8,798,233.74`

原始数据文件位于：

- [online_retail.xlsx](D:\Code\retailmind-customer-analysis\data\raw\online_retail.xlsx)

清洗后与建模中间结果位于：

- [online_retail_cleaned.csv](D:\Code\retailmind-customer-analysis\data\processed\online_retail_cleaned.csv)
- [customer_rfm_segments.csv](D:\Code\retailmind-customer-analysis\data\processed\customer_rfm_segments.csv)
- [customer_value_predictions.csv](D:\Code\retailmind-customer-analysis\data\processed\customer_value_predictions.csv)

说明：

- 为避免仓库过大，`data/raw/` 与 `data/processed/` 中的数据文件默认不提交到 GitHub
- 克隆项目后，请先将原始数据放入 `data/raw/`，再按 Notebook 顺序运行以生成 `processed` 结果文件

## 核心分析流程

### 1. 数据清洗

在 [01_data_cleaning.ipynb](D:\Code\retailmind-customer-analysis\notebooks\01_data_cleaning.ipynb) 中完成了以下工作：

- 标准化字段名
- 处理缺失值和重复值
- 删除取消订单
- 删除异常数量和异常价格记录
- 构建 `TotalAmount` 字段
- 输出清洗后的交易数据

### 2. 探索性分析（EDA）

在 [02_eda.ipynb](D:\Code\retailmind-customer-analysis\notebooks\02_eda.ipynb) 中重点分析了：

- 月度销售趋势
- 客户消费金额分布
- 国家销售表现
- 热销商品分析
- 高价值客户贡献结构

关键结论包括：

- 销售高峰集中在 `2010-09` 到 `2010-11`
- `United Kingdom` 是绝对核心市场，贡献约 `83.9%` 的销售额
- 客户消费呈现明显长尾分布，少量高价值客户贡献了大量收入

### 3. 客户分群

在 [03_customer_segmentation.ipynb](D:\Code\retailmind-customer-analysis\notebooks\03_customer_segmentation.ipynb) 中，基于 `Recency`、`Frequency`、`Monetary` 完成 RFM 打分与规则分群。

分群结果包括：

- `Champions`
- `Loyal Customers`
- `Potential Loyalists`
- `At Risk`
- `Lost`
- `Big Spenders`
- `Others`

其中：

- `Champions` 约占客户数 `21%`，但贡献了 `65%` 的销售额
- `Loyal Customers` 贡献了 `18%` 的销售额
- `At Risk` 代表历史有价值但近期活跃度下降的客户

### 4. 客户价值预测

在 [04_value_prediction.ipynb](D:\Code\retailmind-customer-analysis\notebooks\04_value_prediction.ipynb) 中，构建了一个高价值客户识别模型，使用 `RandomForestClassifier` 作为基线模型。

当前定义方式为：

- 将累计消费金额位于前 `25%` 的客户定义为高价值客户

需要特别说明的是：

- 当前模型包含 `monetary`、`M_score` 等与目标高度相关的特征
- 因此模型结果更适合作为原型演示和方法展示
- 不适合作为严格意义上的未来预测能力结论

## 仪表盘展示

项目提供了一个基于 Streamlit 的可视化仪表盘：

- [app.py](D:\Code\retailmind-customer-analysis\dashboard\app.py)

仪表盘包含：

- 核心业务指标概览
- 月度销售趋势
- 国家与商品表现分析
- 客户分群结构展示
- 高价值客户预测结果展示
- 报告与结果文件下载入口

## 项目结构

```text
retailmind-customer-analysis/
├── data/
│   ├── raw/
│   │   └── online_retail.xlsx
│   ├── processed/
│   │   ├── online_retail_cleaned.csv
│   │   ├── customer_rfm_segments.csv
│   │   └── customer_value_predictions.csv
│   └── external/
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_customer_segmentation.ipynb
│   └── 04_value_prediction.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── segmentation.py
│   ├── prediction.py
│   ├── utils.py
│   └── __init__.py
├── dashboard/
│   └── app.py
├── reports/
│   ├── final_report.md
│   └── key_findings_summary.md
├── requirements.txt
├── PROJECT_ROADMAP.md
└── README.md
```

## 技术栈

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- scikit-learn
- XGBoost
- LightGBM
- Streamlit
- Jupyter Notebook

## 如何运行项目

### 1. 创建环境并安装依赖

```powershell
conda create -n retailmind python=3.10 -y
conda activate retailmind
pip install -r requirements.txt
```

### 2. 运行 Notebook

```powershell
jupyter notebook
```

建议按以下顺序运行：

1. [01_data_cleaning.ipynb](D:\Code\retailmind-customer-analysis\notebooks\01_data_cleaning.ipynb)
2. [02_eda.ipynb](D:\Code\retailmind-customer-analysis\notebooks\02_eda.ipynb)
3. [03_customer_segmentation.ipynb](D:\Code\retailmind-customer-analysis\notebooks\03_customer_segmentation.ipynb)
4. [04_value_prediction.ipynb](D:\Code\retailmind-customer-analysis\notebooks\04_value_prediction.ipynb)

### 3. 启动仪表盘

```powershell
streamlit run dashboard/app.py
```

启动后在浏览器打开：

- [http://localhost:8501](http://localhost:8501)

## 核心输出文件

- 清洗后交易数据：[online_retail_cleaned.csv](D:\Code\retailmind-customer-analysis\data\processed\online_retail_cleaned.csv)
- 客户分群结果：[customer_rfm_segments.csv](D:\Code\retailmind-customer-analysis\data\processed\customer_rfm_segments.csv)
- 客户价值预测结果：[customer_value_predictions.csv](D:\Code\retailmind-customer-analysis\data\processed\customer_value_predictions.csv)
- 项目总结报告：[final_report.md](D:\Code\retailmind-customer-analysis\reports\final_report.md)
- 核心结论摘要：[key_findings_summary.md](D:\Code\retailmind-customer-analysis\reports\key_findings_summary.md)

## 项目结论摘要

- 销售高峰月份是 `2010-11`
- 核心市场是 `United Kingdom`
- 客户价值高度集中，`Champions` 与 `Loyal Customers` 是最关键的人群
- 客户分群结果可以直接支持客户维护、召回和复购运营
- 当前价值预测模型适合作为原型展示，但后续需要进一步消除目标泄露问题

## 后续优化方向

- 改进客户价值预测任务定义，减少目标泄露
- 增加时间切分验证，使模型更贴近真实业务场景
- 进一步尝试客户终身价值预测（CLV）或客户复购预测
- 优化仪表盘视觉设计与交互体验
- 将 Notebook 中的核心流程进一步封装进 `src/` 代码模块中
