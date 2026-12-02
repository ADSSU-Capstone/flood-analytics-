import streamlit as st
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, silhouette_score
)

st.set_page_config(
    page_title="Flood Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #334155;
    }
    
    .stApp {
        background-color: #f1f5f9;
    }

    .dashboard-title {
        text-align: center;
        color: #0f172a;
        font-size: 2.4rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }
    
    .dashboard-subtitle {
        text-align: center;
        color: #0d9488;
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 2rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }

    .stTabs [data-baseweb="tab-list"] { 
        gap: 10px; 
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #ffffff;
        border-radius: 8px 8px 0 0;
        padding: 12px 24px;
        border: 1px solid #e2e8f0;
        border-bottom: none;
        color: #64748b;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #f8fafc;
        color: #0f172a;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        color: #ffffff !important;
        border: 1px solid #0f172a;
        border-bottom: 3px solid #0d9488 !important;
    }
    
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    .metric-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border-top: 4px solid #0d9488;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    
    .metric-box h3 {
        color: #64748b;
        font-size: 0.8rem;
        margin: 0 0 8px 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }
    
    .metric-box h2 {
        color: #0f172a;
        font-size: 2rem;
        margin: 0;
        font-weight: 700;
    }
    
    .insight-text {
        background-color: #ffffff;
        border-left: 4px solid #0d9488;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="dashboard-title">Flood Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="dashboard-subtitle">Data Mining for Disaster Preparedness Planning</div>', unsafe_allow_html=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Inter', 'Arial'],
    'axes.edgecolor': '#cbd5e1',
    'axes.linewidth': 0.8,
    'axes.labelcolor': '#475569',
    'xtick.color': '#475569',
    'ytick.color': '#475569',
    'axes.titleweight': 'bold',
    'axes.titlesize': 12,
    'axes.titlecolor': '#0f172a'
})

def clean_text(value):
    if pd.isna(value):
        return np.nan
    s = str(value).replace('\xa0', ' ').replace('\u200b', '').replace('\t', ' ').replace('\n', ' ')
    s = ' '.join(s.split()).strip()
    if s.lower() in {'', 'nan', 'none', 'n/a', '-', '--', '?', 'undefined'}:
        return np.nan
    return s

def parse_currency(val):
    s = clean_text(val)
    if pd.isna(s):
        return np.nan
    s = str(s).replace(',', '').replace('PHP', '').replace('php', '').strip()
    try:
        return float(s)
    except Exception:
        return np.nan

def parse_wind(v):
    s = clean_text(v)
    if pd.isna(s):
        return np.nan
    nums = re.findall(r'\d+(?:\.\d+)?', s)
    if not nums:
        return np.nan
    nums = [float(n) for n in nums]
    return float(np.mean(nums)) if len(nums) > 1 else nums[0]

def parse_pressure(v):
    s = clean_text(v)
    if pd.isna(s):
        return np.nan
    nums = re.findall(r'\d{3,4}', s)
    if not nums:
        return np.nan
    val = float(nums[0])
    if val < 100:
        val += 1000
    return val if 900 <= val <= 1100 else np.nan

def parse_temperature(v):
    s = clean_text(v)
    if pd.isna(s):
        return np.nan
    nums = re.findall(r'\d+(?:\.\d+)?', s)
    if not nums:
        return np.nan
    nums = [float(n) for n in nums]
    return float(np.mean(nums)) if len(nums) > 1 else nums[0]

def preprocess_data(raw):
    df = raw.copy()
    df = df.dropna(axis=1, how='all')

    if any(str(val).strip().lower() in ['barangay', 'year', 'month'] for val in df.iloc[0]):
        df.columns = [clean_text(c) for c in df.iloc[0]]
        df = df.iloc[1:].reset_index(drop=True)

    df.columns = df.columns.astype(str).str.strip()

    cols = pd.Series(df.columns)
    for dup in cols[cols.duplicated()].unique():
        idxs = cols[cols == dup].index
        for n, i in enumerate(idxs):
            cols[i] = dup if n == 0 else f"{dup}_weather"
    df.columns = cols

    clean = pd.DataFrame()

    # The supplied workbook has sparse primary date fields and a more complete
    # second date set (Excel may expose these as Year.1 / Month.1 / Day.1).
    year_primary = pd.to_numeric(df.get('Year', pd.Series(index=df.index, dtype='object')), errors='coerce')
    year_secondary = pd.to_numeric(
        df.get('Year.1', df.get('Year_weather', pd.Series(index=df.index, dtype='object'))),
        errors='coerce'
    )
    clean['Year'] = year_primary.fillna(year_secondary)

    month_primary = df.get('Month', pd.Series(index=df.index, dtype='object')).apply(clean_text)
    month_secondary = df.get(
        'Month.1', df.get('Month_weather', pd.Series(index=df.index, dtype='object'))
    ).apply(clean_text)
    clean['Month'] = month_primary.fillna(month_secondary).astype('string').str.strip().str.title()
    month_aliases = {
        'Jan': 'January', 'Feb': 'February', 'Mar': 'March', 'Apr': 'April',
        'Jun': 'June', 'Jul': 'July', 'Aug': 'August', 'Sep': 'September',
        'Sept': 'September', 'Oct': 'October', 'Nov': 'November', 'Dec': 'December'
    }
    clean['Month'] = clean['Month'].replace(month_aliases)

    # Accept month names, abbreviations, and numeric month values (1-12).
    month_numeric_names = {
        str(i): name for i, name in enumerate(
            ['', 'January', 'February', 'March', 'April', 'May', 'June',
             'July', 'August', 'September', 'October', 'November', 'December']
        ) if i > 0
    }
    clean['Month'] = clean['Month'].replace(month_numeric_names)

    day_primary = pd.to_numeric(df.get('Day', pd.Series(index=df.index, dtype='object')), errors='coerce')
    day_secondary = pd.to_numeric(
        df.get('Day.1', df.get('Day_weather', pd.Series(index=df.index, dtype='object'))),
        errors='coerce'
    )
    clean['Day'] = day_primary.fillna(day_secondary)
    clean['Municipality'] = df.get('Municipality', pd.Series(index=df.index, dtype='object')).apply(clean_text).str.title()
    clean['Barangay'] = df.get('Barangay', pd.Series(index=df.index, dtype='object')).apply(clean_text).str.title()
    clean['Flood_Occurrence'] = pd.to_numeric(df.get('Flood Occurrence', np.nan), errors='coerce')
    clean['Flood_Cause'] = df.get('Flood Cause', pd.Series(index=df.index, dtype='object')).apply(clean_text)
    clean['Flood_Cause'] = clean['Flood_Cause'].replace({
        'Tropica Storm VINTA': 'Tropical Storm VINTA',
        'Low-Pressure Area (LPA)': 'Low Pressure Area (LPA)',
    })

    wl_raw = df.get('Water Level', pd.Series()).astype(str)
    clean['Water_Level_Ft'] = pd.to_numeric(
        wl_raw.str.extract(r'(\d+(?:\.\d+)?)')[0], errors='coerce')

    clean['Families_Affected'] = pd.to_numeric(
        df.get('No. of Families affected', pd.Series()).astype(str)
          .str.replace(',', '').str.extract(r'(\d+)')[0], errors='coerce')

    clean['Damage_Infrastructure'] = df.get('Damage Infrastructure', pd.Series()).apply(parse_currency)
    clean['Damage_Agriculture'] = df.get('Damage Agriculture', pd.Series()).apply(parse_currency)
    clean['Total_Damage'] = clean['Damage_Infrastructure'].fillna(0) + clean['Damage_Agriculture'].fillna(0)

    clean['Weather_Year'] = pd.to_numeric(df.get('Year_weather', np.nan), errors='coerce')
    clean['Weather_Month'] = df.get('Month_weather', pd.Series(index=df.index, dtype='object')).apply(clean_text).astype('string').str.strip().str.title()
    clean['Weather_Day'] = pd.to_numeric(df.get('Day_weather', np.nan), errors='coerce')
    clean['Weather'] = df.get('Weather', pd.Series()).apply(clean_text)
    clean['Temperature'] = df.get('Temperature(°C)', pd.Series()).apply(parse_temperature)

    clean['Rainfall_mm'] = pd.to_numeric(
        df.get('Rainfall (mm)', pd.Series()).astype(str)
          .str.extract(r'(\d+(?:\.\d+)?)')[0], errors='coerce')

    clean['Wind_kmh'] = df.get('Wind', pd.Series()).apply(parse_wind)
    clean['Pressure_mb'] = df.get('Pressure', pd.Series()).apply(parse_pressure)

    clean = clean.dropna(subset=['Barangay'])
    clean = clean[~clean['Barangay'].isin(['Nan', 'None', ''])]

    month_map = {'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
                 'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12}
    clean['Month_Num'] = pd.to_numeric(clean['Month'].map(month_map), errors='coerce')

    def assign_season(month_number):
        # Check missing values before membership tests; pandas nullable values
        # can otherwise raise an ambiguous-boolean TypeError.
        if pd.isna(month_number):
            return 'Unknown'
        month_number = int(month_number)
        if month_number in (12, 1, 2, 3, 4, 5):
            return 'Dry Season'
        return 'Wet Season'

    clean['Season'] = clean['Month_Num'].apply(assign_season)

    def severity_level(row):
        wl, fam, dmg = row['Water_Level_Ft'], row['Families_Affected'], row['Total_Damage']
        high_count = 0
        low_count = 0
        if pd.notna(wl):
            if wl > 4.0:
                high_count += 1
            if wl <= 2.0:
                low_count += 1
        if pd.notna(fam):
            if fam > 200:
                high_count += 1
            if fam < 50:
                low_count += 1
        if pd.notna(dmg):
            if dmg > 500000:
                high_count += 1
            if dmg < 100000:
                low_count += 1
        if high_count >= 2:
            return 'High'
        if low_count == 3:
            return 'Low'
        return 'Moderate'

    clean['Severity'] = clean.apply(severity_level, axis=1)
    return clean

def simple_apriori(transactions, min_support=0.05):
    n = len(transactions)
    if n == 0:
        return {}
    items = sorted(set(item for t in transactions for item in t))
    freq = {}
    for item in items:
        count = sum(1 for t in transactions if item in t)
        support = count / n
        if support >= min_support:
            freq[frozenset([item])] = support
    all_freq = dict(freq)
    k = 2
    while freq:
        freq_list = list(freq.keys())
        candidates = set()
        for i in range(len(freq_list)):
            for j in range(i + 1, len(freq_list)):
                union = freq_list[i] | freq_list[j]
                if len(union) == k:
                    candidates.add(union)
        new_freq = {}
        for cand in candidates:
            count = sum(1 for t in transactions if cand.issubset(t))
            support = count / n
            if support >= min_support:
                new_freq[cand] = support
        all_freq.update(new_freq)
        freq = new_freq
        k += 1
    return all_freq

def generate_rules(freq_itemsets, min_confidence=0.3):
    rules = []
    for itemset, support in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        for item in itemset:
            antecedent = frozenset([item])
            consequent = itemset - antecedent
            if not consequent:
                continue
            ant_support = freq_itemsets.get(antecedent, 0)
            if ant_support <= 0:
                continue
            confidence = support / ant_support
            if confidence < min_confidence:
                continue
            cons_support = freq_itemsets.get(consequent, 0)
            lift = confidence / cons_support if cons_support > 0 else 0
            rules.append({
                'antecedent': set(antecedent),
                'consequent': set(consequent),
                'support': support,
                'confidence': confidence,
                'lift': lift
            })
    seen = set()
    unique_rules = []
    for r in rules:
        key = (frozenset(r['antecedent']), frozenset(r['consequent']))
        if key in seen:
            continue
        seen.add(key)
        unique_rules.append(r)
    return unique_rules

with st.sidebar:
    st.markdown("<h2 style='color: #0f172a; font-size: 1.2rem;'>Data Source</h2>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])
    use_example = st.checkbox("Use example dataset (if no upload)")

raw_data = None

if uploaded_file is not None:
    if uploaded_file.name.endswith('.csv'):
        raw_data = pd.read_csv(uploaded_file)
    else:
        raw_data = pd.read_excel(uploaded_file)
elif use_example:
    try:
        raw_data = pd.read_excel("FloodData.xlsx")
    except Exception:
        try:
            raw_data = pd.read_csv("FloodData.csv")
        except Exception:
            pass

if raw_data is None:
    st.info("Awaiting dataset upload or example dataset activation.")
    st.stop()

df = preprocess_data(raw_data)

with st.sidebar:
    st.markdown("<hr style='margin: 20px 0; border-color: #e2e8f0;'>", unsafe_allow_html=True)
    st.markdown("<h2 style='color: #0f172a; font-size: 1.2rem;'>Filters</h2>", unsafe_allow_html=True)
    brgy_options = sorted(df['Barangay'].dropna().unique())
    barangay_filter = st.multiselect("Filter by Barangay:", options=brgy_options, default=brgy_options)

    year_min = int(df['Year'].dropna().min()) if df['Year'].notna().any() else 2014
    year_max = int(df['Year'].dropna().max()) if df['Year'].notna().any() else 2025
    year_range = st.slider("Year Range", year_min, year_max, (year_min, year_max))

df_f = df[(df['Barangay'].isin(barangay_filter)) & (df['Year'].between(year_range[0], year_range[1]))].copy()

tab_overview, tab_frequency, tab_clusters, tab_severity, tab_rules, tab_recommendations, tab_weather = st.tabs([
    "Overview",
    "Frequency & Seasonality",
    "High-Risk Clusters",
    "Severity Classification",
    "Association Rules",
    "Preparedness Recommendations",
    "Weather Context"
])

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="metric-box"><h3>Total Records</h3><h2>{len(df_f):,}</h2></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-box"><h3>Barangays</h3><h2>{df_f["Barangay"].nunique()}</h2></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-box"><h3>Families Affected</h3><h2>{int(df_f["Families_Affected"].sum()):,}</h2></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-box"><h3>Total Damage (PHP)</h3><h2>{int(df_f["Total_Damage"].sum()):,}</h2></div>', unsafe_allow_html=True)

    st.markdown(f"<div class='insight-text'>The dataset comprises {len(df_f)} records across {df_f['Barangay'].nunique()} barangays. A total of {int(df_f['Families_Affected'].sum()):,} families were affected with PHP {int(df_f['Total_Damage'].sum()):,} in damages.</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=df_f['Barangay'].value_counts().index, y=df_f['Barangay'].value_counts().values, palette="viridis", ax=ax)
        plt.xticks(rotation=45, ha='right')
        ax.set_title("Flood Records by Barangay")
        sns.despine()
        st.pyplot(fig)
    with col_b:
        fig, ax = plt.subplots(figsize=(8, 4))
        cause_counts = df_f['Flood_Cause'].dropna().value_counts()
        if not cause_counts.empty:
            # Use all recorded causes so pie-chart percentages share the same
            # denominator as the percentage reported in the Frequency tab.
            cause_counts.plot(
                kind='pie',
                autopct='%1.1f%%',
                colors=sns.color_palette("Set2", n_colors=len(cause_counts)),
                ax=ax,
                textprops={'fontsize': 8}
            )
            ax.set_title("Flood Cause Distribution (All Recorded Causes)")
        else:
            ax.text(0.5, 0.5, "No flood-cause data available", ha='center', va='center')
            ax.set_title("Flood Cause Distribution")
        ax.set_ylabel('')
        st.pyplot(fig)

with tab_frequency:
    st.markdown("### Frequency and Seasonal Occurrence")
    st.markdown("<div class='insight-text'>Identify the most affected barangays, the most common flood-causing weather systems, and the seasonal timing of flood events.</div>", unsafe_allow_html=True)
    
    cause_counts_all = df_f['Flood_Cause'].dropna().value_counts()
    if not cause_counts_all.empty:
        dominant_cause = cause_counts_all.index[0]
        dominant_cause_pct = cause_counts_all.iloc[0] / cause_counts_all.sum() * 100
        st.markdown(
            f"<div class='insight-text'>The most dominant flood-causing weather system is "
            f"<b>{dominant_cause}</b>, accounting for <b>{dominant_cause_pct:.1f}%</b> "
            f"of records with a recorded flood cause.</div>",
            unsafe_allow_html=True
        )
    else:
        st.info("No flood-cause values are available for the selected filters.")

    barangay_counts = df_f['Barangay'].value_counts()
    top_count = barangay_counts.max() if not barangay_counts.empty else 0
    top_barangays = barangay_counts[barangay_counts == top_count].index.tolist() if top_count else []
    top_barangay_text = ', '.join(top_barangays) if top_barangays else 'No available barangay records'
    st.markdown(
        f"<div class='insight-text'>The highest recorded flood frequency is "
        f"<b>{top_barangay_text}</b> ({top_count} records each).</div>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(y=df_f['Flood_Cause'].value_counts().head(10).index, x=df_f['Flood_Cause'].value_counts().head(10).values, palette="mako", ax=ax)
        ax.set_title("Flood-Causing Weather Systems")
        sns.despine()
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=df_f['Barangay'].value_counts().index, y=df_f['Barangay'].value_counts().values, palette="crest", ax=ax)
        plt.xticks(rotation=45, ha='right')
        ax.set_title("Most Affected Barangays")
        sns.despine()
        st.pyplot(fig)

    st.markdown("---")
    st.markdown("#### Annual Flood-Record Frequency")

    annual_data = df_f.dropna(subset=['Year']).copy()
    if not annual_data.empty:
        annual_counts = annual_data['Year'].astype(int).value_counts().sort_index()
        all_years = range(int(annual_counts.index.min()), int(annual_counts.index.max()) + 1)
        annual_counts = annual_counts.reindex(all_years, fill_value=0)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.barplot(x=annual_counts.index.astype(str), y=annual_counts.values,
                    color='#287f83', ax=ax)
        ax.set_title("Flood Records by Year")
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Records")
        plt.xticks(rotation=45, ha='right')
        sns.despine()
        plt.tight_layout()
        st.pyplot(fig)

        valid_year_records = int(annual_data.shape[0])
        mean_annual = annual_counts.sum() / len(annual_counts)
        st.markdown(
            f"<div class='insight-text'>Annual frequency is calculated from "
            f"<b>{valid_year_records:,}</b> records with a non-missing event Year. "
            f"The mean is <b>{mean_annual:.2f}</b> records per calendar year across "
            f"{len(annual_counts)} calendar years ({int(annual_counts.index.min())}-"
            f"{int(annual_counts.index.max())}) in the selected data. Years with no "
            f"record in that range are shown as zero.</div>",
            unsafe_allow_html=True
        )
    else:
        st.info("No valid event-year values are available for annual frequency analysis.")

    st.markdown("---")
    st.markdown("#### Seasonal Timing")
    
    col3, col4 = st.columns(2)
    with col3:
        m_order = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
        m_counts = df_f['Month'].dropna().value_counts().reindex(m_order).fillna(0)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=m_counts.index, y=m_counts.values, palette="Blues_d", ax=ax)
        plt.xticks(rotation=45)
        ax.set_title("Flood Occurrences by Month")
        sns.despine()
        st.pyplot(fig)
    with col4:
        known_season_df = df_f[df_f['Season'].isin(['Dry Season', 'Wet Season'])]
        s_counts = known_season_df['Season'].value_counts().reindex(['Dry Season', 'Wet Season']).fillna(0)
        unknown_season_count = int((df_f['Season'] == 'Unknown').sum())
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=s_counts.index, y=s_counts.values, palette="Set2", ax=ax)
        ax.set_title("Flood Occurrences by Season")
        sns.despine()
        st.pyplot(fig)
        st.caption(
            f"Season is assigned from the event month: December-May = Dry Season; "
            f"June-November = Wet Season. Records with missing or unrecognized months: "
            f"{unknown_season_count}."
        )

    pivot = df_f.pivot_table(index='Month', columns='Year', values='Water_Level_Ft', aggfunc='count', fill_value=0).reindex(m_order).fillna(0)
    if pivot.size > 0:
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlGnBu', linewidths=0.5, ax=ax, cbar_kws={'label': 'Frequency'})
        ax.set_title("Heatmap: Flood Occurrence by Year and Month")
        plt.tight_layout()
        st.pyplot(fig)

with tab_clusters:
    st.markdown("### K-Means Clustering of Individual Flood Records")
    st.markdown(
        "<div class='insight-text'>K-Means groups individual flood records using only "
        "Families Affected and Total Recorded Damage (Infrastructure Damage + "
        "Agricultural Damage). Barangay and Water Level are not clustering inputs; "
        "they remain available for descriptive analysis.</div>",
        unsafe_allow_html=True
    )

    # Each row represents one individual flood record.
    # Use only the two variables specified in the revised methodology.
    cluster_data = df_f.dropna(
        subset=['Families_Affected', 'Total_Damage']
    ).copy()

    feature_cols = ['Families_Affected', 'Total_Damage']
    if len(cluster_data) >= 3:
        X_cluster = cluster_data[feature_cols].astype(float)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)

        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        cluster_data['Cluster'] = kmeans.fit_predict(X_scaled)

        if cluster_data['Cluster'].nunique() > 1 and len(cluster_data) > cluster_data['Cluster'].nunique():
            sil = silhouette_score(X_scaled, cluster_data['Cluster'])
        else:
            sil = np.nan

        # Name clusters by the average standardized centroid position across
        # the two impact variables: lowest = Low, middle = Moderate, highest = High.
        centroid_scores = kmeans.cluster_centers_.mean(axis=1)
        ordered = np.argsort(centroid_scores)
        impact_map = {
            int(ordered[0]): 'Low Impact',
            int(ordered[1]): 'Moderate Impact',
            int(ordered[2]): 'High Impact'
        }
        cluster_data['Impact_Level'] = cluster_data['Cluster'].map(impact_map)

        # Summaries describe the individual records assigned to each cluster.
        cluster_summary = cluster_data.groupby('Impact_Level').agg(
            Number_of_Records=('Families_Affected', 'size'),
            Average_Families_Affected=('Families_Affected', 'mean'),
            Average_Total_Damage=('Total_Damage', 'mean'),
            Median_Families_Affected=('Families_Affected', 'median'),
            Median_Total_Damage=('Total_Damage', 'median')
        ).reindex(['Low Impact', 'Moderate Impact', 'High Impact'])

        st.markdown(
            f"<div class='insight-text'>The analysis grouped <b>{len(cluster_data):,}</b> "
            f"individual flood records into three impact clusters. "
            f"Silhouette Score: <b>{sil:.4f}</b>; "
            f"Within-Cluster Sum of Squares (WSS): <b>{kmeans.inertia_:,.4f}</b>.</div>",
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Flood Records Clustered", f"{len(cluster_data):,}")
        c2.metric("Silhouette Score", f"{sil:.4f}" if pd.notna(sil) else "N/A")
        c3.metric("Within-Cluster SS", f"{kmeans.inertia_:,.2f}")

        st.markdown("#### Distribution of Flood Records by Impact Level")
        col1, col2 = st.columns(2)
        with col1:
            counts = cluster_data['Impact_Level'].value_counts().reindex(
                ['Low Impact', 'Moderate Impact', 'High Impact']
            ).fillna(0)
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.barplot(x=counts.index, y=counts.values,
                        order=['Low Impact', 'Moderate Impact', 'High Impact'],
                        palette=['#10b981', '#f59e0b', '#dc2626'], ax=ax)
            ax.set_xlabel("Impact Level")
            ax.set_ylabel("Number of Individual Flood Records")
            ax.set_title("Flood Records per Impact Cluster")
            plt.xticks(rotation=15, ha='right')
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for level, color in [
                ('Low Impact', '#10b981'),
                ('Moderate Impact', '#f59e0b'),
                ('High Impact', '#dc2626')
            ]:
                subset = cluster_data[cluster_data['Impact_Level'] == level]
                ax.scatter(
                    subset['Families_Affected'], subset['Total_Damage'],
                    label=level, alpha=0.75, s=55, color=color,
                    edgecolors='white', linewidth=0.5
                )
            ax.set_xlabel("Families Affected")
            ax.set_ylabel("Total Recorded Damage (PHP)")
            ax.set_title("K-Means Clusters by the Two Input Variables")
            ax.ticklabel_format(style='plain', axis='y')
            ax.legend()
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("#### Cluster Profile")
        st.dataframe(cluster_summary.round(2), use_container_width=True)

        # Show record-level assignments; Barangay and dates are descriptive fields only.
        display_cols = [
            c for c in ['Barangay', 'Year', 'Month', 'Day',
                        'Families_Affected', 'Total_Damage',
                        'Cluster', 'Impact_Level']
            if c in cluster_data.columns
        ]
        st.markdown("#### Individual Flood-Record Cluster Assignments")
        st.dataframe(
            cluster_data[display_cols].sort_values(
                ['Impact_Level', 'Total_Damage'],
                ascending=[True, False]
            ).round(2),
            use_container_width=True,
            height=450
        )
        st.caption(
            "Barangay, Year, Month, and Day are shown only to identify or describe "
            "each record. They are not included in the K-Means feature matrix."
        )
    else:
        st.info("At least three complete individual flood records are required for K-Means clustering.")

with tab_severity:
    st.markdown("### Classifying Flood Severity")
    st.markdown(
        "<div class='insight-text'>Severity categories are assigned using the dashboard's stated "
        "water-level, affected-family, and total-damage rules. Because the categories are derived "
        "from these same variables, the tree below is a visualization of the rules, not an independently "
        "validated predictive model.</div>",
        unsafe_allow_html=True
    )

    mdf = df_f.dropna(subset=['Water_Level_Ft', 'Families_Affected', 'Total_Damage', 'Severity']).copy()
    if len(mdf) > 0 and mdf['Severity'].nunique() >= 2:
        severity_order = ['Low', 'Moderate', 'High']
        severity_counts = mdf['Severity'].value_counts().reindex(severity_order).fillna(0)

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.barplot(x=severity_counts.index, y=severity_counts.values,
                        order=severity_order, palette=['#10b981', '#f59e0b', '#dc2626'], ax=ax)
            ax.set_title("Flood Records by Severity")
            ax.set_xlabel("Severity")
            ax.set_ylabel("Number of Records")
            sns.despine()
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.pie(
                severity_counts.values,
                labels=severity_counts.index,
                autopct='%1.1f%%',
                colors=['#10b981', '#f59e0b', '#dc2626'],
                startangle=90,
                textprops={'fontsize': 9}
            )
            ax.set_title("Severity Distribution")
            st.pyplot(fig)

        # Show the threshold logic as a decision-tree-style visualization.
        # No predictive performance metrics are reported because the target is rule-derived.
        X_rule = mdf[['Water_Level_Ft', 'Families_Affected', 'Total_Damage']].values
        y_rule = mdf['Severity'].values
        le = LabelEncoder()
        y_enc = le.fit_transform(y_rule)
        rule_tree = DecisionTreeClassifier(max_depth=4, random_state=42, min_samples_leaf=2)
        rule_tree.fit(X_rule, y_enc)

        fig, ax = plt.subplots(figsize=(14, 7))
        plot_tree(
            rule_tree,
            feature_names=['Water_Level_Ft', 'Families_Affected', 'Total_Damage'],
            class_names=list(le.classes_),
            filled=True,
            rounded=True,
            ax=ax,
            fontsize=8,
            impurity=False
        )
        ax.set_title("Decision Tree Representation of Severity Rules")
        plt.tight_layout()
        st.pyplot(fig)

        st.caption(
            "Interpretation: this tree summarizes the rule-based severity labels in the current dataset. "
            "It should not be described as evidence of 100% predictive accuracy or generalization to future floods."
        )
    else:
        st.info("Insufficient records or severity variation to display the severity analysis.")

with tab_rules:
    st.markdown("### Discovering Associations via Apriori")
    st.markdown("<div class='insight-text'>Discover relationships between flood-causing weather systems, affected barangays, seasonal timing, and damage outcomes.</div>", unsafe_allow_html=True)
    
    txn_df = df_f.dropna(subset=['Barangay'])
    transactions = []
    for _, row in txn_df.iterrows():
        txn = [f"Barangay={row['Barangay']}", f"Cause={row['Flood_Cause']}", f"Severity={row['Severity']}"]
        if pd.notna(row['Season']) and row['Season'] != 'Unknown':
            txn.append(f"Season={row['Season']}")
        if pd.notna(row['Month']):
            txn.append(f"Month={row['Month']}")
        transactions.append(set(txn))

    if len(transactions) >= 5:
        freq = simple_apriori(transactions, min_support=0.05)
        rules = generate_rules(freq, min_confidence=0.3)

        st.markdown(f"<div class='insight-text'>The Apriori algorithm generated <b>{len(freq)}</b> frequent itemsets and <b>{len(rules)}</b> rules using a minimum support of 0.05 and minimum confidence of 0.3.</div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Frequent Itemsets", len(freq))
        c2.metric("Rules Mined", len(rules))
        c3.metric("Transactions", len(transactions))

        if rules:
            rules_df = pd.DataFrame([{
                'Antecedent': ', '.join(sorted(r['antecedent'])),
                'Consequent': ', '.join(sorted(r['consequent'])),
                'Support': round(r['support'], 4),
                'Confidence': round(r['confidence'], 4),
                'Lift': round(r['lift'], 4)
            } for r in rules]).sort_values(['Lift', 'Confidence'], ascending=False)
            st.dataframe(rules_df.head(30), use_container_width=True, height=400)

            fig, ax = plt.subplots(figsize=(9, 5))
            sc = ax.scatter(rules_df['Support'], rules_df['Confidence'], c=rules_df['Lift'], cmap='plasma', s=100, alpha=0.85, edgecolors='white', linewidth=1.5)
            plt.colorbar(sc, label='Lift')
            ax.set_xlabel("Support")
            ax.set_ylabel("Confidence")
            ax.set_title("Support vs Confidence Scatter")
            ax.grid(alpha=0.2, linestyle='--')
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("No rules met the current thresholds.")
    else:
        st.info("Not enough transactions for Association Rules.")

with tab_recommendations:
    st.markdown("### Data-Driven Preparedness Recommendations")
    st.markdown("<div class='insight-text'>These recommendations are generated based on the patterns and trends identified in the previous tabs.</div>", unsafe_allow_html=True)
    
    top_brgy = df_f['Barangay'].value_counts().idxmax() if not df_f.empty else 'N/A'
    top_cause = df_f['Flood_Cause'].value_counts().idxmax() if not df_f.empty else 'N/A'
    top_month = df_f['Month'].value_counts().idxmax() if df_f['Month'].notna().any() else 'N/A'
    high_sev_pct = (df_f['Severity'] == 'High').sum() / max(len(df_f), 1) * 100

    st.markdown(f"<div class='insight-text'><b>1. Concentration of Flood Risk:</b> A small group of barangays accounts for a disproportionate share of all recorded flood events and damage. The barangay with the highest frequency is <b>{top_brgy}</b>. The LGU should prioritize budget allocation and infrastructure projects in these areas.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>2. Seasonal Risk Calendar:</b> Flood occurrences are not uniformly distributed. The most frequently recorded flood month is <b>{top_month}</b>. Preparedness measures, resource prepositioning, and community awareness campaigns should be intensified leading up to this peak flood month.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>3. Weather System Advisories:</b> The most frequently recorded flood-causing weather system is <b>{top_cause}</b>. Specific advisories and automatic protocols for flood monitoring should be triggered when PAGASA reports this weather system.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>4. Barangay-Specific Risk Mitigation:</b> Priority for resource allocation and evacuation infrastructure should be given to the Tier 1 barangays identified by the clustering algorithm in the High-Risk tab.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>5. Rapid Severity Assessment:</b> The decision tree model provides a clear set of rules for the MDRRMO to quickly assess the potential severity of an incoming flood event based on initial damage and impact reports ({high_sev_pct:.1f}% of historical events are High severity).</div>", unsafe_allow_html=True)

with tab_weather:
    st.markdown("### Weather Context")
    st.markdown("<div class='insight-text'>Weather observations are recorded as a multi-day window per flood event block. The analysis below correlates those observations with flood severity and impact.</div>", unsafe_allow_html=True)

    wdf = df_f.dropna(subset=['Rainfall_mm', 'Water_Level_Ft'])

    if len(wdf) > 5:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-box"><h3>Avg Rainfall</h3><h2>{wdf["Rainfall_mm"].mean():.1f} mm</h2></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-box"><h3>Peak Rainfall</h3><h2>{wdf["Rainfall_mm"].max():.1f} mm</h2></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-box"><h3>Avg Wind</h3><h2>{wdf["Wind_kmh"].mean():.1f} km/h</h2></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-box"><h3>Avg Pressure</h3><h2>{wdf["Pressure_mb"].mean():.1f} mb</h2></div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 5))
            hue_order = [s for s in ['High', 'Moderate', 'Low'] if s in wdf['Severity'].unique()]
            sns.scatterplot(data=wdf, x='Rainfall_mm', y='Water_Level_Ft', hue='Severity', hue_order=hue_order, palette={'High': '#dc2626', 'Moderate': '#f59e0b', 'Low': '#10b981'}, ax=ax, s=80, alpha=0.8)
            ax.set_title("Rainfall vs. Flood Water Level")
            ax.set_xlabel("Rainfall (mm)")
            ax.set_ylabel("Water Level (ft)")
            sns.despine()
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(7, 5))
            corr_cols = ['Rainfall_mm', 'Wind_kmh', 'Pressure_mb', 'Temperature', 'Water_Level_Ft', 'Families_Affected']
            corr = wdf[corr_cols].apply(pd.to_numeric, errors='coerce')
            sns.heatmap(corr.corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'Pearson r'}, annot_kws={"size": 9})
            ax.set_title("Correlation: Weather vs. Flood Impact")
            plt.tight_layout()
            st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        wdf_sorted = wdf.sort_values('Rainfall_mm', ascending=False).head(20).copy()
        
        def make_label(row):
            b = row['Barangay']
            m = row['Weather_Month'] if pd.notna(row['Weather_Month']) else row['Month']
            y = row['Weather_Year'] if pd.notna(row['Weather_Year']) else row['Year']
            
            m_str = str(m)[:3] if pd.notna(m) else ""
            y_str = str(int(y)) if pd.notna(y) else ""
            
            date_part = f"{m_str} {y_str}".strip()
            return f"{b} ({date_part})" if date_part else b
            
        wdf_sorted['Event_Label'] = wdf_sorted.apply(make_label, axis=1)
        
        sns.barplot(data=wdf_sorted, x='Rainfall_mm', y='Event_Label', hue='Severity', 
                    palette={'High': '#dc2626', 'Moderate': '#f59e0b', 'Low': '#10b981'}, 
                    ax=ax, dodge=False)
        
        ax.set_title("Top 20 Highest Rainfall Events")
        ax.set_xlabel("Rainfall (mm)")
        ax.set_ylabel("Barangay (Event Date)")
        sns.despine()
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown(f"<div class='insight-text'>Average rainfall during flood events: <b>{wdf['Rainfall_mm'].mean():.1f} mm</b>. Peak rainfall observed: <b>{wdf['Rainfall_mm'].max():.1f} mm</b>. Average wind speed: <b>{wdf['Wind_kmh'].mean():.1f} km/h</b>.</div>", unsafe_allow_html=True)
    else:
        st.info("Insufficient weather data for correlation analysis.")
