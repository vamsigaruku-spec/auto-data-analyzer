import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Auto Data Analyzer",
    layout="wide"
)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("📊 Auto Data Analyzer Web App (Streamlit)")
st.write(
    "Upload your dataset and get **instant EDA, Visualizations, Correlations, and Insights**."
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.header("🔧 Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file", type=["csv"]
)

# --------------------------------------------------
# Main Logic
# --------------------------------------------------
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if uploaded_file:
        df = pd.read_csv(uploaded_file)

    # 🔧 FIX Arrow / dtype issues (PASTE THIS)
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str)


    st.success("✅ File uploaded successfully!")

    # ==================================================
    # KPI SECTION
    # ==================================================
    st.subheader("📌 Key Metrics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())
    col4.metric("Duplicate Rows", df.duplicated().sum())

    # ==================================================
    # TABS
    # ==================================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🔍 Preview", "📊 Visualizations", "🔥 Correlation", "📈 Statistics", "⬇️ Download"]
    )

    # ==================================================
    # TAB 1: DATA PREVIEW
    # ==================================================
    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20))
        st.write("Shape:", df.shape)
        st.write("Columns:", list(df.columns))

    # ==================================================
    # TAB 2: VISUALIZATIONS
    # ==================================================
    with tab2:
        st.subheader("Interactive Visualizations")

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

        if len(numeric_cols) >= 2:
            x_feature = st.sidebar.selectbox("Select X Axis", numeric_cols)
            y_feature = st.sidebar.selectbox("Select Y Axis", numeric_cols)

            plot_type = st.sidebar.selectbox(
                "Select Plot Type",
                ["Scatter Plot", "Line Plot", "Box Plot", "Histogram"]
            )

            if plot_type == "Scatter Plot":
                fig = px.scatter(df, x=x_feature, y=y_feature)
            elif plot_type == "Line Plot":
                fig = px.line(df, x=x_feature, y=y_feature)
            elif plot_type == "Box Plot":
                fig = px.box(df, x=x_feature, y=y_feature)
            else:
                fig = px.histogram(df, x=x_feature)

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Not enough numeric columns for plotting.")

    # ==================================================
    # TAB 3: CORRELATION ANALYSIS
    # ==================================================
    with tab3:
        st.subheader("Correlation Heatmap")

        corr = df.corr(numeric_only=True)

        if not corr.empty:
            fig = px.imshow(
                corr,
                color_continuous_scale="RdBu",
                title="Feature Correlation Heatmap"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No numeric columns available for correlation.")

        # Pearson & Spearman
        st.subheader("Correlation Between Two Features")

        if len(numeric_cols) >= 2:
            f1 = st.selectbox("Feature 1", numeric_cols, key="corr1")
            f2 = st.selectbox("Feature 2", numeric_cols, key="corr2")

            pearson_val, _ = pearsonr(df[f1], df[f2])
            spearman_val, _ = spearmanr(df[f1], df[f2])

            st.write(f"**Pearson Correlation:** {pearson_val:.4f}")
            st.write(f"**Spearman Correlation:** {spearman_val:.4f}")

    # ==================================================
    # TAB 4: STATISTICS
    # ==================================================
    with tab4:
        st.subheader("Statistical Summary")
        st.write(df.describe())

        st.subheader("Data Types")
        st.write(df.dtypes)

    # ==================================================
    # TAB 5: DOWNLOAD
    # ==================================================
    with tab5:
        st.subheader("Download Dataset")

        st.download_button(
            label="⬇️ Download CSV",
            data=df.to_csv(index=False),
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

else:
    st.info("⬆️ Please upload a CSV file to begin analysis.")
