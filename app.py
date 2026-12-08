import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
# Page configuration
st.set_page_config(page_title="Nike Sales EDA Dashboard", layout="wide")
st.header("Nike_Sales_report.csv", divider=True)
@st.cache_data
def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    
    # Standardize Region names
    region_map = {
        'bengaluru': 'Bengaluru',
        'Bangalore': 'Bengaluru',
        'hyderbad': 'Hyderabad',
        'Hyd': 'Hyderabad',
        'Hyderabad': 'Hyderabad'
    }
    df['Region_Clean'] = df['Region'].replace(region_map)
    
    # Parse mixed Order_Date formats
    df['Parsed_Date'] = pd.to_datetime(df['Order_Date'], format='mixed', dayfirst=True, errors='coerce')
    df['Year_Month'] = df['Parsed_Date'].dt.to_period('M').astype(str)
    
    # Flag data anomalies
    df['Is_Return_Or_Invalid_Units'] = df['Units_Sold'] < 0
    df['Is_Over_Discounted'] = df['Discount_Applied'] > 1.0
    
    return df

# Load data
try:
    df = load_and_clean_data("Nike_Sales_report.csv")
except FileNotFoundError:
    st.error("Please ensure 'Nike_Sales_report.csv' is in the same directory as this script.")
    st.stop()

# --- SIDEBAR FILTERS ---
st.sidebar.header("Filter Data")
selected_regions = st.sidebar.multiselect(
    "Select Region", options=sorted(df['Region_Clean'].unique()), default=sorted(df['Region_Clean'].unique())
)
selected_channels = st.sidebar.multiselect(
    "Select Sales Channel", options=df['Sales_Channel'].unique(), default=df['Sales_Channel'].unique()
)
selected_genders = st.sidebar.multiselect(
    "Select Gender Category", options=df['Gender_Category'].unique(), default=df['Gender_Category'].unique()
)
selected_lines = st.sidebar.multiselect(
    "Select Product Line", options=sorted(df['Product_Line'].unique()), default=sorted(df['Product_Line'].unique())
)

filtered_df = df[
    (df['Region_Clean'].isin(selected_regions)) &
    (df['Sales_Channel'].isin(selected_channels)) &
    (df['Gender_Category'].isin(selected_genders)) &
    (df['Product_Line'].isin(selected_lines))
]

# --- MAIN DASHBOARD ---
st.title("👟 Nike Sales Report — Exploratory Data Analysis")
st.markdown("Interactive exploration of product performance, regional profitability, and data quality.")

# KPI Metrics Row
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Orders", f"{len(filtered_df):,}")
col2.metric("Total Profit", f"₹{filtered_df['Profit'].sum():,.2f}")
col3.metric("Avg Profit / Order", f"₹{filtered_df['Profit'].mean():,.2f}")
col4.metric("Recorded Revenue", f"₹{filtered_df['Revenue'].sum():,.2f}")
col5.metric("Avg MRP", f"₹{filtered_df['MRP'].mean():,.2f}")

st.divider()

# Tabs for structured EDA
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Sales & Profit Breakdown", 
    "📈 Trends & Distributions", 
    "🧹 Data Quality & Anomalies", 
    "📋 Raw & Summary Data"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        prof_line = filtered_df.groupby('Product_Line', as_index=False)['Profit'].sum().sort_values('Profit', ascending=False)
        fig_line = px.bar(prof_line, x='Product_Line', y='Profit', color='Product_Line', title="Total Profit by Product Line")
        st.plotly_chart(fig_line, use_container_width=True)
        
    with c2:
        prof_reg = filtered_df.groupby(['Region_Clean', 'Sales_Channel'], as_index=False)['Profit'].sum()
        fig_reg = px.bar(prof_reg, x='Region_Clean', y='Profit', color='Sales_Channel', barmode='group', title="Profit by Region & Channel")
        st.plotly_chart(fig_reg, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        top_products = filtered_df.groupby('Product_Name', as_index=False)['Profit'].sum().sort_values('Profit', ascending=True).tail(10)
        fig_prod = px.bar(top_products, x='Profit', y='Product_Name', orientation='h', title="Top 10 Products by Profit")
        st.plotly_chart(fig_prod, use_container_width=True)
        
    with c4:
        prof_gender = filtered_df.groupby(['Gender_Category', 'Product_Line'], as_index=False)['Profit'].sum()
        fig_gen = px.sunburst(prof_gender, path=['Gender_Category', 'Product_Line'], values='Profit', title="Profit Hierarchy: Gender > Product Line")
        st.plotly_chart(fig_gen, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(filtered_df, x='Profit', nbins=40, marginal='box', title="Profit Distribution")
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with c2:
        valid_mrp = filtered_df.dropna(subset=['MRP', 'Discount_Applied'])
        fig_scat = px.scatter(
            valid_mrp, x='MRP', y='Profit', color='Product_Line', 
            size='Discount_Applied', hover_data=['Product_Name', 'Units_Sold'],
            title="MRP vs. Profit (Sized by Discount Applied)"
        )
        st.plotly_chart(fig_scat, use_container_width=True)
        
    # Monthly Trend
    trend_df = filtered_df[filtered_df['Year_Month'] != 'NaT'].groupby('Year_Month', as_index=False)['Profit'].sum().sort_values('Year_Month')
    fig_trend = px.line(trend_df, x='Year_Month', y='Profit', markers=True, title="Monthly Profit Trend (Valid Dates Only)")
    st.plotly_chart(fig_trend, use_container_width=True)

with tab3:
    st.subheader("Missing Values Overview")
    missing_df = pd.DataFrame({
        'Column': filtered_df.columns,
        'Missing Count': filtered_df.isnull().sum().values,
        'Missing %': (filtered_df.isnull().sum().values / len(filtered_df) * 100).round(2)
    }).query("`Missing Count` > 0").sort_values('Missing Count', ascending=False)
    
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(missing_df, hide_index=True, use_container_width=True)
    with c2:
        fig_miss = px.bar(missing_df, x='Missing %', y='Column', orientation='h', title="Percentage of Missing Values by Column")
        st.plotly_chart(fig_miss, use_container_width=True)
        
    st.subheader("Data Anomaly Counters")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Negative Units Sold (-1)", int((filtered_df['Units_Sold'] < 0).sum()))
    a2.metric("Discount > 100% (>1.0)", int((filtered_df['Discount_Applied'] > 1.0).sum()))
    a3.metric("Zero Revenue Rows", int((filtered_df['Revenue'] == 0).sum()))
    a4.metric("Negative Profit Rows", int((filtered_df['Profit'] < 0).sum()))

with tab4:
    st.subheader("Statistical Summary")
    st.dataframe(filtered_df.describe(include='all'), use_container_width=True)
    st.subheader("Filtered Dataset Preview")
    st.dataframe(filtered_df.head(100), use_container_width=True)
