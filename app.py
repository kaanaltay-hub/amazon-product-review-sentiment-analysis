"""
Product Review Sentiment Analysis System — Streamlit UI
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import ast
import os
import re
import io
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

# ─── Page Config ───
st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    .stApp { font-family: 'Inter', sans-serif; background: #0a0608; }
    .block-container { padding-top: 0.8rem !important; max-width: 1200px; }

    .main-header {
        background: linear-gradient(135deg, #1c0a0a 0%, #450a0a 50%, #7f1d1d 100%);
        border-radius: 16px; padding: 1.8rem 2.5rem;
        margin-bottom: 1.5rem; display: flex; align-items: center; gap: 1.2rem;
        box-shadow: 0 4px 24px rgba(239,68,68,0.2);
    }
    .main-header .logo { font-size: 2.8rem; line-height: 1; }
    .main-header h1 { font-size: 1.8rem; font-weight: 700; color: #fef2f2; margin: 0; letter-spacing: -0.5px; }
    .main-header p  { color: #fca5a5; font-size: 0.9rem; margin: 0.3rem 0 0 0; }

    .pos-badge { background:#10b981; color:white; padding:3px 12px; border-radius:99px; font-weight:700; font-size:0.8rem; }
    .neg-badge { background:#ef4444; color:white; padding:3px 12px; border-radius:99px; font-weight:700; font-size:0.8rem; }

    .kpi-card {
        background: #1c0a0a; border: 1px solid #7f1d1d;
        border-radius: 12px; padding: 1rem 1.2rem; text-align: center;
    }
    .kpi-card .kpi-v { font-size: 1.8rem; font-weight: 700; color: #f87171; font-family: 'JetBrains Mono', monospace; }
    .kpi-card .kpi-l { font-size: 0.72rem; color: #fca5a5; text-transform: uppercase; letter-spacing: 1px; }

    .kpi-pos .kpi-v { color: #4ade80; }
    .kpi-neg .kpi-v { color: #f87171; }

    section[data-testid="stSidebar"] { background: #0d0505; border-right: 1px solid #450a0a; }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color: #f87171 !important; }

    .stTabs [data-baseweb="tab"] { font-size: 0.92rem !important; font-weight: 600 !important; }
    hr { border-color: #450a0a !important; }
</style>
""", unsafe_allow_html=True)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Header ───
st.markdown("""
<div class="main-header">
    <div class="logo">🎭</div>
    <div>
        <h1>Product Review Sentiment Analysis</h1>
        <p>Analyze customer reviews using BERT — classify sentiment, detect root causes, extract key phrases</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ───
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("**📂 Data Source**")
    data_source = st.radio("Load data:", [
        "📁 Auto Load (Pre-computed Results)",
        "📤 Upload Raw Reviews (xlsx/csv)"
    ])

    st.markdown("---")
    st.markdown("**🔍 Filters**")
    sentiment_filter = st.multiselect("Sentiment:", ["positive", "negative"], default=["positive", "negative"])
    min_score = st.slider("Min confidence score:", 0.5, 1.0, 0.5, 0.05)

    st.markdown("---")
    st.markdown("""
**🤖 Models Used**
- 🎭 **Sentiment**: BERT Amazon Polarity
- 📋 **Reason**: Customer Reviews Classification
- 🔑 **Keywords**: KeyBERT (MiniLM)
- 🎯 **Aspect**: PyABSA Multilingual
    """)

    st.markdown(
        '<p style="color:#3b0808;font-size:0.72rem;text-align:center;margin-top:1rem;">'
        'Sentiment Engine · BERT · KeyBERT · PyABSA'
        '</p>',
        unsafe_allow_html=True,
    )


# ─── Model Loading (Lazy) ───
@st.cache_resource
def load_sentiment_models():
    import torch
    from transformers import pipeline, AutoConfig
    from keybert import KeyBERT

    SENTIMENT_MODEL = "fabriceyhc/bert-base-uncased-amazon_polarity"
    REASON_MODEL    = "dnzblgn/Customer-Reviews-Classification"

    sent_cfg   = AutoConfig.from_pretrained(SENTIMENT_MODEL)
    reason_cfg = AutoConfig.from_pretrained(REASON_MODEL)
    device_id  = 0 if torch.cuda.is_available() else -1

    sentiment_clf = pipeline(
        "text-classification", model=SENTIMENT_MODEL, tokenizer=SENTIMENT_MODEL,
        truncation=True, max_length=512, device=device_id
    )
    reason_clf = pipeline(
        "text-classification", model=REASON_MODEL, tokenizer=REASON_MODEL,
        truncation=True, max_length=512, device=device_id
    )
    kw_model = KeyBERT(model="all-MiniLM-L6-v2")

    return sentiment_clf, reason_clf, kw_model, sent_cfg, reason_cfg


def normalize_label(raw_label, cfg):
    if isinstance(raw_label, str) and raw_label.startswith("LABEL_"):
        try:
            idx = int(raw_label.split("_")[1])
            return cfg.id2label.get(idx, raw_label)
        except:
            return raw_label
    return raw_label


def extract_evidence_phrases(text, kw_model, top_n=5):
    try:
        kws = kw_model.extract_keywords(text, keyphrase_ngram_range=(1, 3),
                                         stop_words="english", top_n=top_n)
        return [k for k, score in kws]
    except:
        return []


def predict_review(text, sentiment_clf, reason_clf, kw_model, sent_cfg, reason_cfg):
    s          = sentiment_clf(text)[0]
    sent_label = normalize_label(s["label"], sent_cfg)
    out = {
        "review_text":      text,
        "sentiment":        sent_label,
        "sentiment_score":  float(s["score"]),
        "reason_category":  None,
        "reason_score":     None,
        "evidence_phrases": None,
    }
    if sent_label.upper() == "NEGATIVE":
        r = reason_clf(text)[0]
        out["reason_category"]  = normalize_label(r["label"], reason_cfg)
        out["reason_score"]     = float(r["score"])
        out["evidence_phrases"] = str(extract_evidence_phrases(text, kw_model))
    return out


# ─── File Reading ───
def read_file(path_or_file, is_excel=False):
    if hasattr(path_or_file, 'read'):
        raw = path_or_file.read()
        if is_excel:
            return pd.read_excel(io.BytesIO(raw))
        for enc in ['utf-8-sig', 'utf-8', 'latin-1', 'cp1252']:
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc)
                if len(df.columns) >= 1:
                    return df
            except:
                continue
        return pd.read_csv(io.BytesIO(raw), encoding='latin-1')
    else:
        if is_excel or str(path_or_file).endswith(('.xlsx', '.xls')):
            return pd.read_excel(path_or_file)
        for enc in ['utf-8-sig', 'utf-8', 'latin-1', 'cp1252']:
            try:
                df = pd.read_csv(path_or_file, encoding=enc)
                if len(df.columns) >= 1:
                    return df
            except:
                continue
        return pd.read_csv(path_or_file, encoding='latin-1')


def parse_list_col(df, col_name):
    if col_name in df.columns:
        def safe_parse(val):
            if pd.isna(val) or val == '[]' or val == '':
                return []
            try:
                parsed = ast.literal_eval(str(val))
                return list(parsed) if isinstance(parsed, (list, set, frozenset)) else []
            except:
                return []
        df[f'{col_name}_parsed'] = df[col_name].apply(safe_parse)
    return df


# ═══════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════
df = None

if data_source == "📁 Auto Load (Pre-computed Results)":
    csv_path = os.path.join(APP_DIR, "reviews_with_sentiment_reason_aspect.csv")
    if os.path.exists(csv_path):
        df = read_file(csv_path)
        df = parse_list_col(df, 'evidence_aspects')
        df = parse_list_col(df, 'evidence_phrases')
        st.success(f"✅ Pre-computed sentiment data loaded — {len(df):,} reviews")
    else:
        st.error("❌ `reviews_with_sentiment_reason_aspect.csv` not found.")
        st.stop()

elif data_source == "📤 Upload Raw Reviews (xlsx/csv)":
    st.info("📤 Upload a review file containing a `review_text` column")
    file = st.file_uploader("Upload review file", type=["xlsx", "xls", "csv"], key="raw")

    if file:
        is_excel = file.name.endswith(('.xlsx', '.xls'))
        raw_df   = read_file(file, is_excel=is_excel)

        review_col = None
        for candidate in ['review_text', 'Review', 'review', 'text', 'Text', 'comment', 'Comment', 'body']:
            if candidate in raw_df.columns:
                review_col = candidate
                break
        if review_col is None and len(raw_df.columns) == 1:
            review_col = raw_df.columns[0]

        if review_col is None:
            st.error(f"❌ Review column not found. Available columns: {raw_df.columns.tolist()}")
            st.stop()

        raw_df = raw_df.rename(columns={review_col: 'review_text'}).dropna(subset=['review_text'])
        st.success(f"✅ {len(raw_df):,} raw reviews loaded!")
        st.dataframe(raw_df[['review_text']].head(5), use_container_width=True, hide_index=True)

        if st.button("🚀 Run Sentiment Analysis", type="primary", use_container_width=True):
            with st.spinner("🤖 Loading models (first run may take 2–3 min)..."):
                try:
                    sentiment_clf, reason_clf, kw_model, sent_cfg, reason_cfg = load_sentiment_models()
                except ImportError as e:
                    st.error(f"""❌ Missing libraries: {e}

Run:
```
pip install transformers torch keybert sentence-transformers
```""")
                    st.stop()

            results  = []
            progress = st.progress(0)
            status   = st.empty()

            for i, text in enumerate(raw_df['review_text'].astype(str)):
                status.text(f"⏳ Analyzing... {i+1}/{len(raw_df)}")
                results.append(predict_review(text, sentiment_clf, reason_clf, kw_model, sent_cfg, reason_cfg))
                progress.progress((i + 1) / len(raw_df))

            status.text("✅ Analysis complete!")
            df = pd.DataFrame(results)
            df = parse_list_col(df, 'evidence_phrases')
            st.session_state['sentiment_df'] = df

            csv_out = df.to_csv(index=False, encoding='utf-8-sig')
            st.download_button("📥 Download Results as CSV", csv_out,
                               "reviews_with_sentiment.csv", "text/csv", use_container_width=True)

        elif 'sentiment_df' in st.session_state:
            df = st.session_state['sentiment_df']
        else:
            st.info("👆 Click the button above to start the analysis.")
            st.stop()
    else:
        st.stop()


# ─── Apply Filters ───
df_filtered = df[
    (df['sentiment'].isin(sentiment_filter)) &
    (df['sentiment_score'] >= min_score)
].copy()

# ─── Tabs ───
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "😊 Positive Analysis", "😡 Negative Analysis",
    "🔍 Review Search", "📋 Project Summary"
])

# ═══════════════════════════════════════════
# TAB 1 — Overview
# ═══════════════════════════════════════════
with tab1:
    st.markdown("#### Sentiment Overview Dashboard")

    pos_count = (df['sentiment'] == 'positive').sum()
    neg_count = (df['sentiment'] == 'negative').sum()
    total     = len(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-v">{total:,}</div><div class="kpi-l">Total Reviews</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card kpi-pos"><div class="kpi-v">{pos_count:,}</div><div class="kpi-l">Positive ({pos_count/total*100:.1f}%)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card kpi-neg"><div class="kpi-v">{neg_count:,}</div><div class="kpi-l">Negative ({neg_count/total*100:.1f}%)</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-v">{df["sentiment_score"].mean():.1%}</div><div class="kpi-l">Avg Confidence</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig_pie = go.Figure(data=[go.Pie(
            labels=['Positive', 'Negative'],
            values=[pos_count, neg_count],
            marker=dict(colors=['#10b981', '#ef4444']),
            hole=0.45, textinfo='label+percent+value', textfont_size=14,
        )])
        fig_pie.update_layout(title="Sentiment Distribution", height=420,
                              template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              legend=dict(orientation="h", yanchor="bottom", y=-0.1))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_score = go.Figure()
        fig_score.add_trace(go.Histogram(x=df[df['sentiment']=='positive']['sentiment_score'],
                                          name='Positive', marker_color='#10b981', opacity=0.7, nbinsx=30))
        fig_score.add_trace(go.Histogram(x=df[df['sentiment']=='negative']['sentiment_score'],
                                          name='Negative', marker_color='#ef4444', opacity=0.7, nbinsx=30))
        fig_score.update_layout(title="Confidence Score Distribution", barmode='overlay',
                                 xaxis_title="Confidence Score", yaxis_title="Review Count",
                                 template="plotly_dark", height=420,
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_score, use_container_width=True)

    if 'reason_category' in df.columns:
        neg_reasons = df[df['sentiment']=='negative']['reason_category'].dropna()
        if len(neg_reasons) > 0:
            reason_counts = neg_reasons.value_counts()
            reason_colors = {
                'other': '#94a3b8', 'shipping_and_delivery': '#f59e0b',
                'price_and_value': '#ef4444', 'quality_and_performance': '#8b5cf6'
            }
            fig_reason = go.Figure(go.Bar(
                x=reason_counts.values,
                y=[r.replace('_', ' ').title() for r in reason_counts.index],
                orientation='h',
                marker_color=[reason_colors.get(r, '#3b82f6') for r in reason_counts.index],
                text=reason_counts.values, textposition='inside',
            ))
            fig_reason.update_layout(title="Negative Review Reason Categories",
                                      template="plotly_dark", height=350,
                                      yaxis=dict(autorange="reversed"),
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_reason, use_container_width=True)

# ═══════════════════════════════════════════
# TAB 2 — Positive Analysis
# ═══════════════════════════════════════════
with tab2:
    st.markdown("#### Positive Review Analysis")
    pos_df = df_filtered[df_filtered['sentiment'] == 'positive'].copy()

    if len(pos_df) > 0:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="kpi-card kpi-pos"><div class="kpi-v">{len(pos_df):,}</div><div class="kpi-l">Positive Reviews</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-v">{pos_df["sentiment_score"].mean():.1%}</div><div class="kpi-l">Avg Confidence</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### ⭐ Top Positive Reviews by Confidence")
        top_pos = pos_df.nlargest(10, 'sentiment_score')
        for idx, (_, row) in enumerate(top_pos.iterrows()):
            col1, col2 = st.columns([4, 1])
            with col1:
                text = str(row['review_text'])
                st.markdown(f"**{idx+1}.** {text[:200]}{'...' if len(text) > 200 else ''}")
            with col2:
                st.markdown(f"<span class='pos-badge'>{row['sentiment_score']:.1%}</span>", unsafe_allow_html=True)
            st.markdown("---")

        all_text = ' '.join(pos_df['review_text'].astype(str).values)
        words    = re.findall(r'\b[a-zA-Z]{4,}\b', all_text.lower())
        stop     = {'this','that','with','from','have','been','were','they','them','their',
                    'what','when','which','will','would','could','should','about','more',
                    'some','very','just','also','than','into','only','other','these','there'}
        words     = [w for w in words if w not in stop]
        word_freq = Counter(words).most_common(20)

        if word_freq:
            fig_words = go.Figure(go.Bar(
                x=[c for _, c in word_freq], y=[w for w, _ in word_freq],
                orientation='h', marker_color='#10b981',
            ))
            fig_words.update_layout(title="Most Frequent Words in Positive Reviews",
                                     template="plotly_dark", height=500,
                                     yaxis=dict(autorange="reversed"),
                                     paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_words, use_container_width=True)
    else:
        st.info("No positive reviews match the current filters.")

# ═══════════════════════════════════════════
# TAB 3 — Negative Analysis
# ═══════════════════════════════════════════
with tab3:
    st.markdown("#### Negative Review Analysis")
    neg_df = df_filtered[df_filtered['sentiment'] == 'negative'].copy()

    if len(neg_df) > 0:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="kpi-card kpi-neg"><div class="kpi-v">{len(neg_df):,}</div><div class="kpi-l">Negative Reviews</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-v">{neg_df["sentiment_score"].mean():.1%}</div><div class="kpi-l">Avg Confidence</div></div>', unsafe_allow_html=True)
        with c3:
            if 'reason_category' in neg_df.columns:
                top_reason = neg_df['reason_category'].dropna().mode()
                if len(top_reason) > 0:
                    st.markdown(f'<div class="kpi-card"><div class="kpi-v" style="font-size:1rem">{top_reason.iloc[0].replace("_"," ").title()}</div><div class="kpi-l">Top Reason</div></div>', unsafe_allow_html=True)

        st.markdown("---")

        if 'reason_category' in neg_df.columns and neg_df['reason_category'].notna().any():
            col1, col2 = st.columns(2)
            with col1:
                reason_counts = neg_df['reason_category'].value_counts()
                fig_reasons   = go.Figure(data=[go.Pie(
                    labels=[r.replace('_',' ').title() for r in reason_counts.index],
                    values=reason_counts.values,
                    marker=dict(colors=['#ef4444','#f59e0b','#8b5cf6','#3b82f6']),
                    hole=0.4,
                )])
                fig_reasons.update_layout(title="Negative Reason Distribution",
                                           template="plotly_dark", height=400,
                                           paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_reasons, use_container_width=True)

            with col2:
                if neg_df['reason_score'].notna().any():
                    reason_scores = neg_df.groupby('reason_category')['reason_score'].mean().sort_values(ascending=False)
                    fig_rscore    = go.Figure(go.Bar(
                        x=reason_scores.values,
                        y=[r.replace('_',' ').title() for r in reason_scores.index],
                        orientation='h', marker_color='#ef4444',
                        text=[f"{v:.1%}" for v in reason_scores.values], textposition='inside',
                    ))
                    fig_rscore.update_layout(title="Avg Confidence by Reason",
                                              template="plotly_dark", height=400,
                                              yaxis=dict(autorange="reversed"),
                                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_rscore, use_container_width=True)

        if 'evidence_phrases_parsed' in neg_df.columns:
            all_phrases = []
            for phrases in neg_df['evidence_phrases_parsed']:
                if isinstance(phrases, list):
                    all_phrases.extend(phrases)
            if all_phrases:
                phrase_freq = Counter(all_phrases).most_common(15)
                fig_phrases = go.Figure(go.Bar(
                    x=[c for _, c in phrase_freq], y=[a for a, _ in phrase_freq],
                    orientation='h', marker_color='#f59e0b',
                ))
                fig_phrases.update_layout(title="Key Phrases in Negative Reviews",
                                           template="plotly_dark", height=450,
                                           yaxis=dict(autorange="reversed"),
                                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_phrases, use_container_width=True)

        st.markdown("### 🚨 Most Critical Negative Reviews")
        top_neg = neg_df.nlargest(10, 'sentiment_score')
        for idx, (_, row) in enumerate(top_neg.iterrows()):
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                text = str(row['review_text'])
                st.markdown(f"**{idx+1}.** {text[:200]}{'...' if len(text) > 200 else ''}")
            with col2:
                st.markdown(f"<span class='neg-badge'>{row['sentiment_score']:.1%}</span>", unsafe_allow_html=True)
            with col3:
                if pd.notna(row.get('reason_category')):
                    st.caption(row['reason_category'].replace('_', ' ').title())
            st.markdown("---")
    else:
        st.info("No negative reviews match the current filters.")

# ═══════════════════════════════════════════
# TAB 4 — Review Search
# ═══════════════════════════════════════════
with tab4:
    st.markdown("#### Search & Filter Reviews")

    search_text = st.text_input("🔍 Enter search term:")
    col1, col2  = st.columns(2)
    with col1:
        search_sentiment = st.selectbox("Sentiment:", ["All", "positive", "negative"])
    with col2:
        if 'reason_category' in df.columns:
            reasons       = ["All"] + df['reason_category'].dropna().unique().tolist()
            search_reason = st.selectbox("Reason category:", reasons)
        else:
            search_reason = "All"

    search_df = df.copy()
    if search_text:
        search_df = search_df[search_df['review_text'].str.contains(search_text, case=False, na=False)]
    if search_sentiment != "All":
        search_df = search_df[search_df['sentiment'] == search_sentiment]
    if search_reason != "All":
        search_df = search_df[search_df['reason_category'] == search_reason]

    st.markdown(f"**{len(search_df):,} results found**")

    for idx, (_, row) in enumerate(search_df.head(20).iterrows()):
        sent        = row['sentiment']
        badge_class = 'pos-badge' if sent == 'positive' else 'neg-badge'
        emoji       = '😊' if sent == 'positive' else '😡'
        col1, col2  = st.columns([4, 1])
        with col1:
            text = str(row['review_text'])
            st.markdown(f"{emoji} {text[:300]}{'...' if len(text) > 300 else ''}")
            if pd.notna(row.get('reason_category')):
                st.caption(f"📋 Reason: {row['reason_category'].replace('_', ' ').title()}")
        with col2:
            st.markdown(f"<span class='{badge_class}'>{sent.upper()}</span><br><small>{row['sentiment_score']:.1%}</small>",
                        unsafe_allow_html=True)
        st.markdown("---")

    if len(search_df) > 20:
        st.info(f"Showing first 20 of {len(search_df):,} results.")

    with st.expander("📋 Full Results Table"):
        display_cols = [c for c in ['review_text','sentiment','sentiment_score','reason_category','reason_score'] if c in search_df.columns]
        st.dataframe(search_df[display_cols], use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════
# TAB 5 — Project Summary
# ═══════════════════════════════════════════
with tab5:
    st.markdown("#### Project Overview & Business Value")

    pos_c = (df['sentiment'] == 'positive').sum()
    neg_c = (df['sentiment'] == 'negative').sum()
    tot   = len(df)

    st.markdown(f"""
    ### 🎯 Product Review Sentiment Analysis

    **Objective:** Analyze Amazon product reviews to measure customer satisfaction,
    identify root causes of negative feedback, and prioritize product improvements.

    ---

    #### 📌 Models Used

    | Model | Task | Source |
    |-------|------|--------|
    | **BERT Amazon Polarity** | Sentiment classification (Positive / Negative) | HuggingFace |
    | **Customer Reviews Classification** | Negative reason categorization | HuggingFace |
    | **KeyBERT (MiniLM)** | Key phrase extraction | sentence-transformers |
    | **PyABSA** | Aspect-based sentiment analysis | Multilingual |

    ---

    #### 📊 Results

    | Metric | Value |
    |--------|-------|
    | Total Reviews | {tot:,} |
    | Positive | {pos_c:,} ({pos_c/tot*100:.1f}%) |
    | Negative | {neg_c:,} ({neg_c/tot*100:.1f}%) |
    | Avg Confidence Score | {df['sentiment_score'].mean():.1%} |

    ---

    #### 📋 Negative Reason Breakdown
    """)

    if 'reason_category' in df.columns:
        neg_reasons = df[df['sentiment'] == 'negative']['reason_category'].value_counts()
        for reason, count in neg_reasons.items():
            if pd.notna(reason):
                pct = count / neg_reasons.sum() * 100
                st.markdown(f"- **{reason.replace('_', ' ').title()}**: {count} reviews ({pct:.1f}%)")

    st.markdown("""
    ---

    #### 💡 Business Actions
    | Category | Action |
    |----------|--------|
    | **Shipping & Delivery** | Improve logistics SLAs and tracking |
    | **Price & Value** | Strengthen price-to-value messaging |
    | **Quality & Performance** | Increase QC checkpoints pre-shipment |
    | **Aspect Analysis** | Prioritize product improvements by negative aspects |
    """)

    st.markdown("---")
    st.caption("🔧 Deployment: Streamlit  |  Models: BERT Amazon Polarity, KeyBERT, PyABSA")
