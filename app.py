import streamlit as st
import yfinance as yf
from prophet import Prophet
import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta
import plotly.graph_objects as go

# --- [1. v10.2 Masterpiece 시스템 설정] ---
st.set_page_config(page_title="v10.2 The Masterpiece", layout="wide")

st.markdown("""
    <style>
    .stApp { background: #ffffff; color: #000000; }
    .stMetric { border: 3px solid #000000; background: #ffffff !important; border-radius: 0px; box-shadow: 5px 5px 0px #000000; }
    h1 { color: #000000; font-weight: 900; font-size: 3.2rem; border-bottom: 8px solid #000000; padding-bottom: 10px; }
    .stButton>button { background: #000000; color: #ffffff; border-radius: 0; font-weight: 900; width: 100%; border: none; height: 3.5em; font-size: 1.2rem; }
    </style>
    """, unsafe_allow_html=True)

# --- [2. 초격차 엔진 (연결 강화형)] ---
@st.cache_data(ttl=300)
def get_masterpiece_v10_data(name):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    try:
        ticker = None
        search_url = f"https://query2.finance.yahoo.com/v1/finance/search?q={name}"
        res = requests.get(search_url, headers=headers, timeout=10).json()
        if 'quotes' in res and len(res['quotes']) > 0:
            ticker = next((q['symbol'] for q in res['quotes'] if q.get('symbol', '').endswith(('.KS', '.KQ'))), None)
        
        if not ticker: return None, None, 0

        end = datetime.now()
        start = end - timedelta(days=365*10)
        assets = [ticker, "USDKRW=X", "^IXIC", "^SOX", "^VIX", "^TNX", "GC=F", "CL=F"]
        
        data = yf.download(assets, start=start, end=end, progress=False, timeout=20)
        main_p = data['Close'][ticker].dropna()
        df = main_p.reset_index()
        df.columns = ['ds', 'y']
        df['ds'] = df['ds'].dt.tz_localize(None)
        
        m = df.set_index('ds')
        for col in assets[1:]:
            m[col] = data['Close'][col].reindex(m.index).interpolate().ffill().bfill()
        
        m['momentum'] = m['y'].pct_change(10)
        return m.reset_index(), ticker, float(main_p.iloc[-1])
    except:
        return None, None, 0

# --- [3. 메인 인터페이스] ---
st.title("🏆 AI 주식 도우미 v10.2: The Masterpiece")
user_input = st.text_input("💎 분석할 종목명을 입력하십시오", value="삼성전자")

if st.button("마스터피스 v10.2 엔진 가동"):
    df, ticker, last_p = get_masterpiece_v10_data(user_input)
    
    if df is not None:
        with st.spinner("v10.2 하이엔드 퀀트 시뮬레이션 중..."):
            m = Prophet(changepoint_prior_scale=0.6, seasonality_mode='multiplicative')
            for reg in ["USDKRW=X", "^IXIC", "^SOX", "^VIX", "^TNX", "GC=F", "CL=F", "momentum"]:
                m.add_regressor(reg)
            m.fit(df)
            future = m.make_future_dataframe(periods=365)
            for reg in ["USDKRW=X", "^IXIC", "^SOX", "^VIX", "^TNX", "GC=F", "CL=F", "momentum"]:
                future[reg] = df[reg].iloc[-1]
            forecast = m.predict(future)
            
            p1y = float(forecast.iloc[-1]['yhat'])
            rtn = ((p1y - last_p) / last_p) * 100
            
            st.markdown("### 🎯 핵심 예측 지표")
            c1, c2, c3 = st.columns(3)
            c1.metric("현재가", f"{int(last_p):,}원")
            c2.metric("1년 후 목표가", f"{int(p1y):,}원")
            c3.metric("기대 수익률", f"{rtn:+.2f}%")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['ds'], y=df['y'], name='과거 데이터', line=dict(color='#000000')))
            fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name='AI 미래 예측', line=dict(color='#ff0000', width=4)))
            fig.update_layout(template="plotly_white", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("데이터 엔진 연결 실패. 잠시 후 다시 실행해 주십시오.")