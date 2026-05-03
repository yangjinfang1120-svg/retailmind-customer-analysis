"""Streamlit dashboard for the RetailMind project."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="RetailMind Dashboard",
    page_icon="RM",
    layout="wide",
)

st.markdown(
    """
    <style>
    .rm-card {
        padding: 1rem 1.1rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #f7f4ee 0%, #ffffff 100%);
        border: 1px solid #eadfce;
        margin-bottom: 0.75rem;
    }
    .rm-title {
        font-size: 0.95rem;
        color: #6d5c45;
        margin-bottom: 0.25rem;
    }
    .rm-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.2rem;
    }
    .rm-note {
        font-size: 0.9rem;
        color: #5b6470;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = get_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_PATH = DATA_DIR / "online_retail_cleaned.csv"
RFM_PATH = DATA_DIR / "customer_rfm_segments.csv"
PRED_PATH = DATA_DIR / "customer_value_predictions.csv"


@st.cache_data
def load_cleaned_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    return df


@st.cache_data
def load_rfm_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_prediction_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("InvoiceMonth")
        .agg(
            revenue=("TotalAmount", "sum"),
            orders=("InvoiceNo", "nunique"),
            customers=("CustomerID", "nunique"),
        )
        .reset_index()
        .sort_values("InvoiceMonth")
    )


def build_country_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("Country")
        .agg(
            revenue=("TotalAmount", "sum"),
            customers=("CustomerID", "nunique"),
            orders=("InvoiceNo", "nunique"),
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )


def build_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["StockCode", "Description"])
        .agg(
            total_quantity=("Quantity", "sum"),
            revenue=("TotalAmount", "sum"),
            order_count=("InvoiceNo", "nunique"),
        )
        .reset_index()
        .sort_values("total_quantity", ascending=False)
    )


def build_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("segment")
        .agg(
            customers=("CustomerID", "nunique"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )
    summary["customer_ratio"] = summary["customers"] / summary["customers"].sum()
    summary["revenue_ratio"] = summary["total_revenue"] / summary["total_revenue"].sum()
    return summary


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        st.error(f"缺少{label}：{path}")
        st.stop()


def format_pct(value: float) -> str:
    return f"{value:.1%}"


def render_highlight_card(title: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="rm-card">
            <div class="rm-title">{title}</div>
            <div class="rm-value">{value}</div>
            <div class="rm-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("RetailMind 客户行为分析仪表盘")
st.caption("基于清洗数据、RFM 分群与高价值客户识别结果构建")

with st.sidebar:
    st.header("数据状态")
    st.write(f"项目目录：`{PROJECT_ROOT}`")
    st.write(f"清洗数据：`{CLEANED_PATH.name}`")
    st.write(f"分群结果：`{RFM_PATH.name}`")
    st.write(f"预测结果：`{PRED_PATH.name}`")

require_file(CLEANED_PATH, "清洗后数据文件")
require_file(RFM_PATH, "客户分群结果文件")
require_file(PRED_PATH, "客户价值预测结果文件")

cleaned_df = load_cleaned_data(CLEANED_PATH)
rfm_df = load_rfm_data(RFM_PATH)
pred_df = load_prediction_data(PRED_PATH)

monthly_summary = build_monthly_summary(cleaned_df)
country_summary = build_country_summary(cleaned_df)
product_summary = build_product_summary(cleaned_df)
segment_summary = build_segment_summary(rfm_df)

available_months = sorted(cleaned_df["InvoiceMonth"].unique().tolist())
available_countries = sorted(cleaned_df["Country"].unique().tolist())

high_value_threshold = pred_df.loc[pred_df["high_value_flag"] == 1, "monetary"].min()
predicted_high_value_count = int(pred_df["predicted_high_value_flag"].sum())
champion_count = int((rfm_df["segment"] == "Champions").sum())
top_country_row = country_summary.iloc[0]
top_month_row = monthly_summary.sort_values("revenue", ascending=False).iloc[0]
top_segment_row = segment_summary.iloc[0]
uk_revenue_share = top_country_row["revenue"] / cleaned_df["TotalAmount"].sum()

metric_cols = st.columns(5)
metric_cols[0].metric("总销售额", f"{cleaned_df['TotalAmount'].sum():,.2f}")
metric_cols[1].metric("客户数", f"{cleaned_df['CustomerID'].nunique():,}")
metric_cols[2].metric("订单数", f"{cleaned_df['InvoiceNo'].nunique():,}")
metric_cols[3].metric("Champions 客户数", f"{champion_count:,}")
metric_cols[4].metric("预测高价值客户数", f"{predicted_high_value_count:,}")

st.markdown(
    f"""
    **数据时间范围：** {cleaned_df["InvoiceDate"].min()} 到 {cleaned_df["InvoiceDate"].max()}  
    **高价值客户阈值：** {high_value_threshold:,.2f}
    """
)

overview_tab, segment_tab, prediction_tab, data_tab = st.tabs(
    ["业务总览", "客户分群", "价值预测", "明细数据"]
)

with overview_tab:
    st.subheader("经营亮点")
    highlight_cols = st.columns(4)
    with highlight_cols[0]:
        render_highlight_card(
            "销售高峰月份",
            str(top_month_row["InvoiceMonth"]),
            f"月销售额 {top_month_row['revenue']:,.2f}",
        )
    with highlight_cols[1]:
        render_highlight_card(
            "核心市场",
            str(top_country_row["Country"]),
            f"贡献总销售额 {uk_revenue_share:.1%}",
        )
    with highlight_cols[2]:
        render_highlight_card(
            "核心客户群",
            str(top_segment_row["segment"]),
            f"销售额占比 {top_segment_row['revenue_ratio']:.1%}",
        )
    with highlight_cols[3]:
        render_highlight_card(
            "高价值客户阈值",
            f"{high_value_threshold:,.2f}",
            "当前以累计消费金额前 25% 定义",
        )

    st.subheader("视图筛选")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_months = st.multiselect(
            "选择月份",
            options=available_months,
            default=available_months,
        )
    with filter_col2:
        selected_countries = st.multiselect(
            "选择国家",
            options=available_countries,
            default=available_countries[: min(8, len(available_countries))],
        )
        if "United Kingdom" in available_countries and "United Kingdom" not in selected_countries:
            selected_countries = ["United Kingdom"] + selected_countries

    if not selected_months:
        selected_months = available_months
    if not selected_countries:
        selected_countries = available_countries

    filtered_cleaned_df = cleaned_df[
        cleaned_df["InvoiceMonth"].isin(selected_months)
        & cleaned_df["Country"].isin(selected_countries)
    ].copy()

    if filtered_cleaned_df.empty:
        st.warning("当前筛选条件下没有可展示的数据，请调整月份或国家范围。")
        st.stop()

    filtered_monthly_summary = build_monthly_summary(filtered_cleaned_df)
    filtered_country_summary = build_country_summary(filtered_cleaned_df)
    filtered_product_summary = build_product_summary(filtered_cleaned_df)

    left_col, right_col = st.columns((1.3, 1))

    with left_col:
        st.subheader("月度销售趋势")
        trend_metric = st.radio(
            "选择指标",
            ["revenue", "orders", "customers"],
            horizontal=True,
            format_func=lambda x: {
                "revenue": "销售额",
                "orders": "订单数",
                "customers": "客户数",
            }[x],
        )
        trend_fig = px.line(
            filtered_monthly_summary,
            x="InvoiceMonth",
            y=trend_metric,
            markers=True,
            title="月度趋势",
        )
        trend_fig.update_layout(xaxis_title="月份", yaxis_title="")
        st.plotly_chart(trend_fig, width="stretch")

    with right_col:
        st.subheader("销售额前 10 国家")
        top_country_fig = px.bar(
            filtered_country_summary.head(10),
            x="revenue",
            y="Country",
            orientation="h",
            title="国家销售表现",
        )
        top_country_fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(top_country_fig, width="stretch")

    low_col, high_col = st.columns(2)

    with low_col:
        st.subheader("热销商品 Top 10")
        top_product_fig = px.bar(
            filtered_product_summary.head(10),
            x="total_quantity",
            y="Description",
            orientation="h",
            title="按销量排序",
        )
        top_product_fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(top_product_fig, width="stretch")

    with high_col:
        st.subheader("核心结论")
        top_month = filtered_monthly_summary.sort_values("revenue", ascending=False).iloc[0]
        top_country = filtered_country_summary.iloc[0]
        top_product = filtered_product_summary.iloc[0]
        st.markdown(
            f"""
            - 销售高峰月份：`{top_month['InvoiceMonth']}`，销售额 `{top_month['revenue']:,.2f}`
            - 核心市场：`{top_country['Country']}`，销售额 `{top_country['revenue']:,.2f}`
            - 最热销商品：`{top_product['Description']}`，销量 `{int(top_product['total_quantity']):,}`
            - 客户消费呈明显长尾分布，适合做分层运营
            """
        )

with segment_tab:
    st.subheader("分群业务解释")
    explain_cols = st.columns(3)
    with explain_cols[0]:
        render_highlight_card(
            "Champions",
            f"{champion_count:,} 人",
            "高活跃、高频次、高消费，是最值得重点维护的人群。",
        )
    with explain_cols[1]:
        at_risk_count = int((rfm_df["segment"] == "At Risk").sum())
        render_highlight_card(
            "At Risk",
            f"{at_risk_count:,} 人",
            "历史价值不低，但近期活跃度下降，适合召回运营。",
        )
    with explain_cols[2]:
        lost_count = int((rfm_df["segment"] == "Lost").sum())
        render_highlight_card(
            "Lost",
            f"{lost_count:,} 人",
            "长期未购买、价值较低，适合低成本唤醒。",
        )

    left_col, right_col = st.columns((1, 1))

    with left_col:
        st.subheader("客户分群结构")
        segment_customer_fig = px.bar(
            segment_summary,
            x="customers",
            y="segment",
            orientation="h",
            title="各分群客户数",
        )
        segment_customer_fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(segment_customer_fig, width="stretch")

    with right_col:
        st.subheader("分群销售贡献")
        segment_revenue_fig = px.bar(
            segment_summary,
            x="total_revenue",
            y="segment",
            orientation="h",
            title="各分群销售额",
        )
        segment_revenue_fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(segment_revenue_fig, width="stretch")

    st.subheader("RFM 分群散点图")
    scatter_fig = px.scatter(
        rfm_df,
        x="frequency",
        y="monetary",
        color="segment",
        hover_data=["CustomerID", "recency", "RFM_score"],
        title="Frequency vs Monetary",
    )
    st.plotly_chart(scatter_fig, width="stretch")

    st.subheader("分群汇总表")
    display_segment = segment_summary.copy()
    display_segment["customer_ratio"] = display_segment["customer_ratio"].map(format_pct)
    display_segment["revenue_ratio"] = display_segment["revenue_ratio"].map(format_pct)
    st.dataframe(display_segment, width="stretch")

with prediction_tab:
    pred_metric_cols = st.columns(3)
    pred_metric_cols[0].metric("真实高价值客户数", f"{int(pred_df['high_value_flag'].sum()):,}")
    pred_metric_cols[1].metric("预测为高价值客户数", f"{int(pred_df['predicted_high_value_flag'].sum()):,}")
    pred_metric_cols[2].metric(
        "平均预测概率",
        f"{pred_df['predicted_high_value_probability'].mean():.3f}",
    )

    left_col, right_col = st.columns((1.1, 0.9))

    with left_col:
        st.subheader("高价值客户预测概率分布")
        prob_fig = px.histogram(
            pred_df,
            x="predicted_high_value_probability",
            nbins=30,
            color="predicted_high_value_flag",
            title="预测概率分布",
        )
        st.plotly_chart(prob_fig, width="stretch")

    with right_col:
        st.subheader("模型观察")
        top_feature_text = """
        当前建模结果显示，最重要的信号主要来自：
        - cumulative spend (`monetary`)
        - total items (`total_items`)
        - monetary score (`M_score`)
        - frequency / total orders
        - Champions 分群标签

        注意：当前模型包含与目标高度相关的特征，因此更适合作为业务原型演示，而不是严格的未来预测模型。
        """
        st.info(top_feature_text)

    st.warning(
        "当前模型包含与目标高度相关的特征，如 monetary 和 M_score。"
        " 因此这里更适合用于业务原型展示，不建议直接当作严格的未来预测模型结论。"
    )

    st.subheader("预测概率最高的客户")
    top_n = st.slider("显示客户数量", min_value=5, max_value=30, value=10, step=5)
    top_predictions = pred_df.sort_values(
        "predicted_high_value_probability", ascending=False
    ).head(top_n)
    st.dataframe(top_predictions, width="stretch")

    st.subheader("按分群查看预测结果")
    segment_filter = st.multiselect(
        "选择分群",
        options=sorted(pred_df["segment"].unique().tolist()),
        default=sorted(pred_df["segment"].unique().tolist()),
    )
    filtered_pred_df = pred_df[pred_df["segment"].isin(segment_filter)]
    segment_pred_summary = (
        filtered_pred_df.groupby("segment")
        .agg(
            customers=("CustomerID", "nunique"),
            avg_probability=("predicted_high_value_probability", "mean"),
            predicted_high_value=("predicted_high_value_flag", "sum"),
        )
        .reset_index()
        .sort_values("avg_probability", ascending=False)
    )
    st.dataframe(segment_pred_summary, width="stretch")

with data_tab:
    st.subheader("数据明细查看")
    dataset_choice = st.selectbox(
        "选择数据集",
        [
            "清洗后交易数据",
            "客户分群结果",
            "客户价值预测结果",
        ],
    )

    if dataset_choice == "清洗后交易数据":
        st.dataframe(cleaned_df.head(200), width="stretch")
    elif dataset_choice == "客户分群结果":
        st.dataframe(rfm_df.head(200), width="stretch")
    else:
        st.dataframe(pred_df.head(200), width="stretch")

    st.download_button(
        "下载当前最终报告",
        data=(PROJECT_ROOT / "reports" / "final_report.md").read_text(encoding="utf-8"),
        file_name="retailmind_final_report.md",
        mime="text/markdown",
    )
    st.download_button(
        "下载客户分群结果 CSV",
        data=RFM_PATH.read_bytes(),
        file_name="customer_rfm_segments.csv",
        mime="text/csv",
    )
    st.download_button(
        "下载客户价值预测结果 CSV",
        data=PRED_PATH.read_bytes(),
        file_name="customer_value_predictions.csv",
        mime="text/csv",
    )
