import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import numpy as np

# yfinance 모듈 확인 및 설치 안내
try:
    import yfinance as yf
except ImportError:
    st.error("""
    **yfinance 모듈이 설치되어 있지 않습니다.**
    
    다음 명령어를 터미널에서 실행하여 설치해주세요:
    
    ```
    pip install yfinance
    ```
    
    또는 requirements.txt의 모든 패키지를 설치하려면:
    
    ```
    pip install -r requirements.txt
    ```
    """)
    st.stop()

# FinanceDataReader 모듈 확인 (한국 주식용)
try:
    import FinanceDataReader as fdr
    FDR_AVAILABLE = True
except ImportError:
    FDR_AVAILABLE = False

# pykrx 모듈 확인 (한국 주식용 - 한국거래소 공식 데이터)
try:
    from pykrx import stock as pykrx_stock
    PYKRX_AVAILABLE = True
except ImportError:
    PYKRX_AVAILABLE = False

# 페이지 설정
st.set_page_config(
    page_title="주가 예측 투자 대시보드",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일링
st.markdown("""
    <style>
    .main-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 0.2rem 1rem 0.1rem 1rem;
        margin-top: -1.5rem;
        margin-bottom: 0;
        line-height: 1.2;
    }
    .probability-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 0.3rem 0 1rem 0;
    }
    .decision-card {
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.01); }
    }
    .buy-signal {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-color: #28a745;
        border-width: 8px;
    }
    .sell-signal {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-color: #dc3545;
        border-width: 8px;
    }
    .hold-signal {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border-color: #ffc107;
        border-width: 8px;
    }
    .decision-title {
        font-size: 2rem !important;
        font-weight: bold !important;
        margin-bottom: 1rem !important;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.1);
    }
    .probability-highlight {
        font-size: 1.8rem;
        font-weight: bold;
        padding: 0.3rem 0.8rem;
        border-radius: 8px;
        display: inline-block;
        margin: 0 0.3rem;
    }
    .prob-up {
        background-color: #dc3545;
        color: white;
    }
    .prob-down {
        background-color: #007bff;
        color: white;
    }
    
    /* 사이드바 스타일링 */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }
    
    /* 사이드바 헤더 스타일 */
    [data-testid="stSidebar"] [data-testid="stHeader"] {
        background-color: rgba(255, 255, 255, 0.1);
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        color: white;
        font-size: 1.3rem;
        font-weight: bold;
    }
    
    /* 필터 섹션 스타일 */
    .filter-section {
        background: rgba(255, 255, 255, 0.95);
        padding: 1.2rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #667eea;
    }
    
    /* 라벨 스타일 */
    label {
        color: #2d3748 !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }
    
    /* 버튼 스타일 */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* 컬럼 간격 조정 */
    [data-testid="column"] {
        padding: 0.2rem;
    }
    
    /* 현재 분석 정보 여백 조정 */
    [data-testid="stInfo"] {
        margin-top: 0.5rem !important;
        margin-bottom: 0.5rem !important;
        padding: 0.5rem 1rem !important;
    }
    </style>
""", unsafe_allow_html=True)

# 제목 (데이터 로드 후 업데이트됨)
title_placeholder = st.empty()
title_placeholder.markdown('<h1 class="main-header">📊 주가 예측 투자 의사결정 대시보드</h1>', unsafe_allow_html=True)
st.markdown("---")

# 데이터 로드 함수
@st.cache_data(ttl=300)  # 5분마다 캐시 갱신
def load_stock_data(ticker, start_date, end_date, interval='1d'):
    """주가 데이터를 가져오는 함수"""
    # 한국 주식 여부 확인
    is_korean_stock = '.KS' in ticker
    
    # 한국 주식인 경우 pykrx 또는 FinanceDataReader 우선 사용
    if is_korean_stock:
        ticker_code = ticker.replace('.KS', '')
        
        # 일봉 데이터인 경우 pykrx 우선 사용
        if interval == '1d':
            # pykrx 사용 시도
            if PYKRX_AVAILABLE:
                try:
                    from datetime import date
                    start_str = start_date.strftime('%Y%m%d')
                    end_str = end_date.strftime('%Y%m%d')
                    df = pykrx_stock.get_market_ohlcv_by_date(start_str, end_str, ticker_code)
                    if df is not None and not df.empty:
                        # 컬럼명을 yfinance 형식으로 변환
                        df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                        return df
                except Exception as e:
                    pass  # 실패 시 FinanceDataReader로 폴백
            
            # FinanceDataReader 사용 시도
            if FDR_AVAILABLE:
                try:
                    df = fdr.DataReader(ticker_code, start_date, end_date)
                    if df is not None and not df.empty:
                        # 컬럼명을 yfinance 형식으로 변환
                        if 'Close' in df.columns:
                            return df
                except Exception as e:
                    pass  # 실패 시 yfinance로 폴백
        
        # 분봉 데이터인 경우 - 한국 주식 분봉 데이터는 매우 제한적
        # pykrx는 분봉 데이터를 제공하지 않으므로 yfinance 사용
        # 하지만 더 적극적으로 시도
    
    stock = yf.Ticker(ticker)
    
    # 분봉 데이터의 경우 기간 제한 확인 및 조정
    if interval in ['1m', '3m', '5m', '15m', '60m', '240m']:
        # 한국 주식의 경우 더 긴 기간 시도 (최대 60일)
        if is_korean_stock:
            # 한국 주식: 최대 60일까지 시도
            max_days_ago = datetime.now() - timedelta(days=60)
            if start_date < max_days_ago:
                start_date = max_days_ago
        else:
            # 미국 주식: 최근 60일 이내만 가능
            max_days_ago = datetime.now() - timedelta(days=60)
            if start_date < max_days_ago:
                start_date = max_days_ago
    
    try:
        # 240분봉의 경우 1분봉 또는 5분봉 데이터를 가져와서 리샘플링
        if interval == '240m':
            # 한국 주식의 경우 더 짧은 기간으로 시도
            if is_korean_stock:
                extended_start = start_date - timedelta(days=1)  # 한국 주식은 1일만
            else:
                extended_start = start_date - timedelta(days=7)  # 리샘플링을 위해 약간 더 앞으로
            
            # 먼저 1분봉 시도
            try:
                df = stock.history(start=extended_start, end=end_date, interval='1m')
                if df is not None and not df.empty:
                    # 240분(4시간)으로 리샘플링
                    df_resampled = df.resample('240T', label='right', closed='right').agg({
                        'Open': 'first',
                        'High': 'max',
                        'Low': 'min',
                        'Close': 'last',
                        'Volume': 'sum'
                    }).dropna()
                    
                    # 시작일 이후 데이터만 필터링
                    df_resampled = df_resampled[df_resampled.index >= start_date]
                    
                    if not df_resampled.empty:
                        return df_resampled
            except Exception as e1:
                pass
            
            # 1분봉 실패 시 5분봉으로 시도
            try:
                df = stock.history(start=extended_start, end=end_date, interval='5m')
                if df is not None and not df.empty:
                    # 240분(48개 5분봉)으로 리샘플링
                    df_resampled = df.resample('240T', label='right', closed='right').agg({
                        'Open': 'first',
                        'High': 'max',
                        'Low': 'min',
                        'Close': 'last',
                        'Volume': 'sum'
                    }).dropna()
                    
                    df_resampled = df_resampled[df_resampled.index >= start_date]
                    
                    if not df_resampled.empty:
                        return df_resampled
            except Exception as e2:
                pass
            
            # 모두 실패 시 None 반환
            return None
        else:
            # 일반적인 경우
            try:
                # 한국 주식의 경우 분봉 데이터를 가져올 때 더 적극적으로 시도
                if is_korean_stock and interval in ['1m', '3m', '5m', '15m', '60m']:
                    # 한국 주식: 여러 방법으로 시도
                    # 1. 먼저 짧은 기간으로 직접 시도 (가장 성공 가능성 높음)
                    for days in [1, 3, 7, 15, 30]:
                        try:
                            test_start = datetime.now() - timedelta(days=days)
                            if test_start <= start_date:
                                test_start = start_date
                            test_df = stock.history(start=test_start, end=end_date, interval=interval)
                            if test_df is not None and not test_df.empty:
                                return test_df
                        except:
                            continue
                    
                    # 2. 여러 기간으로 나누어 요청하여 더 많은 데이터 수집 시도
                    df_list = []
                    current_start = start_date
                    chunk_days = 1  # 1일씩 나누어 요청 (더 세밀하게)
                    
                    # 최대 7일까지 시도
                    max_try_days = min(7, (end_date - start_date).days + 1)
                    for i in range(max_try_days):
                        chunk_start = datetime.now() - timedelta(days=max_try_days - i)
                        chunk_end = min(chunk_start + timedelta(days=1), end_date)
                        if chunk_start < end_date:
                            try:
                                chunk_df = stock.history(start=chunk_start, end=chunk_end, interval=interval)
                                if chunk_df is not None and not chunk_df.empty:
                                    df_list.append(chunk_df)
                            except:
                                pass
                    
                    if df_list:
                        df = pd.concat(df_list).sort_index()
                        df = df[~df.index.duplicated(keep='first')]  # 중복 제거
                        if not df.empty:
                            return df
                
                # 미국 주식의 경우 분봉 데이터를 더 적극적으로 시도
                if not is_korean_stock and interval in ['1m', '3m', '5m', '15m', '60m']:
                    # 미국 주식: 여러 기간으로 시도
                    for days in [60, 30, 15, 7, 3, 1]:
                        try:
                            test_start = datetime.now() - timedelta(days=days)
                            if test_start <= start_date:
                                test_start = start_date
                            test_df = stock.history(start=test_start, end=end_date, interval=interval)
                            if test_df is not None and not test_df.empty:
                                return test_df
                        except Exception as e:
                            continue
                    
                    # 여러 기간으로 나누어 요청하여 더 많은 데이터 수집 시도
                    df_list = []
                    max_try_days = min(60, (end_date - start_date).days + 1)
                    chunk_days = 7  # 7일씩 나누어 요청
                    
                    current_start = max(start_date, datetime.now() - timedelta(days=max_try_days))
                    while current_start < end_date:
                        chunk_end = min(current_start + timedelta(days=chunk_days), end_date)
                        try:
                            chunk_df = stock.history(start=current_start, end=chunk_end, interval=interval)
                            if chunk_df is not None and not chunk_df.empty:
                                df_list.append(chunk_df)
                        except:
                            pass
                        current_start = chunk_end
                    
                    if df_list:
                        df = pd.concat(df_list).sort_index()
                        df = df[~df.index.duplicated(keep='first')]  # 중복 제거
                        if not df.empty:
                            return df
                
                # 일반적인 방법으로 시도
                try:
                    df = stock.history(start=start_date, end=end_date, interval=interval)
                    if df is not None and not df.empty:
                        return df
                except Exception as e:
                    pass
                
                # 데이터가 비어있는 경우, 기간을 조정해서 재시도
                if interval in ['1m', '3m', '5m', '15m', '60m']:
                    # 한국 주식의 경우 더 짧은 기간으로 재시도
                    if is_korean_stock:
                        # 한국 주식: 최근 7일, 3일, 1일 순으로 시도
                        for days in [7, 3, 1]:
                            new_start = datetime.now() - timedelta(days=days)
                            if new_start >= start_date:
                                try:
                                    df = stock.history(start=new_start, end=end_date, interval=interval)
                                    if df is not None and not df.empty:
                                        return df
                                except:
                                    continue
                    else:
                        # 미국 주식: 최근 60일, 30일, 15일, 7일, 3일, 1일 순으로 재시도
                        for days in [60, 30, 15, 7, 3, 1]:
                            new_start = datetime.now() - timedelta(days=days)
                            if new_start >= start_date:
                                try:
                                    df = stock.history(start=new_start, end=end_date, interval=interval)
                                    if df is not None and not df.empty:
                                        return df
                                except:
                                    continue
                return None
            except Exception as e:
                # 에러 발생 시 None 반환 (에러 메시지는 호출부에서 처리)
                return None
    except Exception as e:
        # 최종 에러 발생 시 None 반환
        return None

# 기술적 지표 계산 함수들
def calculate_rsi(prices, period=14):
    """RSI (Relative Strength Index) 계산"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """MACD (Moving Average Convergence Divergence) 계산"""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_stochastic(high, low, close, k_period=14, d_period=3):
    """스토캐스틱 오실레이터 계산"""
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
    d_percent = k_percent.rolling(window=d_period).mean()
    return k_percent, d_percent

def calculate_bollinger_bands(prices, period=20, std_dev=2):
    """볼린저 밴드 계산"""
    middle = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = middle + (std * std_dev)
    lower = middle - (std * std_dev)
    return upper, middle, lower

def calculate_obv(close, volume):
    """OBV (On-Balance Volume) 계산"""
    obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
    return obv

def calculate_volume_ratio(volume, period=20):
    """거래량 비율 계산 (현재 거래량 / 평균 거래량)"""
    avg_volume = volume.rolling(window=period).mean()
    volume_ratio = volume / avg_volume
    return volume_ratio

# 상승/하락 확률 계산 함수 (거래량 가중평균 적용)
def calculate_weighted_probability(df, lookback_period=20):
    """
    기술적 지표와 거래량을 반영한 가중평균으로 상승/하락 확률 계산
    
    Args:
        df: 주가 데이터프레임
        lookback_period: 분석 기간 (일)
    
    Returns:
        up_probability: 상승 확률 (0-100)
        down_probability: 하락 확률 (0-100)
        indicator_scores: 각 지표별 점수
        weighted_details: 가중평균 상세 정보
    """
    if len(df) < lookback_period:
        lookback_period = len(df)
    
    # 최근 N일 데이터만 사용
    recent_df = df.tail(lookback_period).copy()
    
    # 각 지표별 상승 신호 점수 계산 (0-100)
    indicator_scores = {}
    
    # 1. RSI 신호 (0-100 점수, 높을수록 상승 신호)
    latest_rsi = recent_df['RSI'].iloc[-1]
    if pd.notna(latest_rsi):
        if latest_rsi < 30:
            indicator_scores['RSI'] = 85  # 강한 상승 신호 (과매도)
        elif latest_rsi < 40:
            indicator_scores['RSI'] = 70  # 상승 신호
        elif latest_rsi < 50:
            indicator_scores['RSI'] = 55  # 약한 상승 신호
        elif latest_rsi < 60:
            indicator_scores['RSI'] = 45  # 약한 하락 신호
        elif latest_rsi < 70:
            indicator_scores['RSI'] = 30  # 하락 신호
        else:
            indicator_scores['RSI'] = 15  # 강한 하락 신호 (과매수)
    else:
        indicator_scores['RSI'] = 50  # 중립
    
    # 2. MACD 신호
    latest_macd = recent_df['MACD'].iloc[-1]
    latest_signal = recent_df['MACD_Signal'].iloc[-1]
    latest_hist = recent_df['MACD_Hist'].iloc[-1]
    prev_hist = recent_df['MACD_Hist'].iloc[-2] if len(recent_df) > 1 else latest_hist
    
    if pd.notna(latest_macd) and pd.notna(latest_signal):
        # MACD가 시그널선 위에 있고 히스토그램이 증가하면 강한 상승
        if latest_macd > latest_signal and latest_hist > prev_hist and latest_hist > 0:
            indicator_scores['MACD'] = 85
        elif latest_macd > latest_signal:
            indicator_scores['MACD'] = 65
        elif latest_macd < latest_signal and latest_hist < prev_hist and latest_hist < 0:
            indicator_scores['MACD'] = 15
        elif latest_macd < latest_signal:
            indicator_scores['MACD'] = 35
        else:
            indicator_scores['MACD'] = 50
    else:
        indicator_scores['MACD'] = 50
    
    # 3. 스토캐스틱 신호
    latest_stoch_k = recent_df['Stoch_K'].iloc[-1]
    latest_stoch_d = recent_df['Stoch_D'].iloc[-1]
    if pd.notna(latest_stoch_k) and pd.notna(latest_stoch_d):
        if latest_stoch_k < 20 and latest_stoch_k > latest_stoch_d:
            indicator_scores['Stochastic'] = 80  # 강한 상승 신호
        elif latest_stoch_k < 30:
            indicator_scores['Stochastic'] = 65
        elif latest_stoch_k > 80 and latest_stoch_k < latest_stoch_d:
            indicator_scores['Stochastic'] = 20  # 강한 하락 신호
        elif latest_stoch_k > 70:
            indicator_scores['Stochastic'] = 35
        else:
            indicator_scores['Stochastic'] = 50
    else:
        indicator_scores['Stochastic'] = 50
    
    # 4. 이동평균선 신호
    latest_price = recent_df['Close'].iloc[-1]
    ma5 = recent_df['MA_5'].iloc[-1] if 'MA_5' in recent_df.columns and pd.notna(recent_df['MA_5'].iloc[-1]) else None
    ma20 = recent_df['MA_20'].iloc[-1] if 'MA_20' in recent_df.columns and pd.notna(recent_df['MA_20'].iloc[-1]) else None
    ma60 = recent_df['MA_60'].iloc[-1] if 'MA_60' in recent_df.columns and pd.notna(recent_df['MA_60'].iloc[-1]) else None
    ma120 = recent_df['MA_120'].iloc[-1] if 'MA_120' in recent_df.columns and pd.notna(recent_df['MA_120'].iloc[-1]) else None
    
    ma_score = 50
    if ma5 is not None and ma20 is not None:
        if latest_price > ma5 > ma20:
            ma_score = 75  # 강한 상승 추세
        elif latest_price > ma5:
            ma_score = 60
        elif latest_price < ma5 < ma20:
            ma_score = 25  # 강한 하락 추세
        elif latest_price < ma5:
            ma_score = 40
        else:
            ma_score = 50
    
    indicator_scores['MA'] = ma_score
    
    # 5. 볼린저 밴드 신호
    if 'BB_Upper' in recent_df.columns and 'BB_Lower' in recent_df.columns:
        latest_upper = recent_df['BB_Upper'].iloc[-1]
        latest_lower = recent_df['BB_Lower'].iloc[-1]
        latest_middle = recent_df['BB_Middle'].iloc[-1]
        
        if pd.notna(latest_upper) and pd.notna(latest_lower):
            bb_position = (latest_price - latest_lower) / (latest_upper - latest_lower) if (latest_upper - latest_lower) > 0 else 0.5
            
            if bb_position < 0.2:
                indicator_scores['Bollinger'] = 75  # 하단 근처, 상승 가능성
            elif bb_position < 0.4:
                indicator_scores['Bollinger'] = 60
            elif bb_position > 0.8:
                indicator_scores['Bollinger'] = 25  # 상단 근처, 하락 가능성
            elif bb_position > 0.6:
                indicator_scores['Bollinger'] = 40
            else:
                indicator_scores['Bollinger'] = 50
        else:
            indicator_scores['Bollinger'] = 50
    else:
        indicator_scores['Bollinger'] = 50
    
    # 6. OBV 신호 (거래량 추세)
    if len(recent_df) > 5:
        obv_trend = recent_df['OBV'].iloc[-1] - recent_df['OBV'].iloc[-min(5, len(recent_df)-1)]
        price_trend = recent_df['Close'].iloc[-1] - recent_df['Close'].iloc[-min(5, len(recent_df)-1)]
        
        if obv_trend > 0 and price_trend > 0:
            indicator_scores['OBV'] = 70  # 상승 확인 (거래량과 가격 모두 상승)
        elif obv_trend < 0 and price_trend < 0:
            indicator_scores['OBV'] = 30  # 하락 확인
        elif obv_trend > 0 and price_trend < 0:
            indicator_scores['OBV'] = 45  # 약한 하락 (거래량은 증가하나 가격 하락)
        elif obv_trend < 0 and price_trend > 0:
            indicator_scores['OBV'] = 55  # 약한 상승 (거래량 감소하나 가격 상승)
        else:
            indicator_scores['OBV'] = 50
    else:
        indicator_scores['OBV'] = 50
    
    # 거래량 가중치 계산
    # 최근 거래량이 평균보다 높을수록 해당 기간의 신호에 더 높은 가중치 부여
    recent_volumes = recent_df['Volume'].tail(10)  # 최근 10일
    avg_volume = recent_df['Volume'].mean()
    
    # 각 날짜별 거래량 가중치 (0.5 ~ 2.0 범위로 제한)
    volume_weights = (recent_volumes / avg_volume).fillna(1.0).clip(0.5, 2.0).values
    avg_volume_weight = np.mean(volume_weights) if len(volume_weights) > 0 else 1.0
    
    # 각 지표별 기본 가중치
    base_weights = {
        'RSI': 0.20,
        'MACD': 0.25,
        'Stochastic': 0.10,
        'MA': 0.20,
        'Bollinger': 0.10,
        'OBV': 0.15
    }
    
    # 지표별 거래량 민감도 (거래량과의 관련성에 따라 차등 적용)
    # 거래량과 직접 관련된 지표일수록 거래량 가중치를 더 강하게 적용
    volume_sensitivity = {
        'RSI': 0.3,          # 거래량과 약한 관련성
        'MACD': 0.5,         # 거래량과 중간 관련성
        'Stochastic': 0.3,   # 거래량과 약한 관련성
        'MA': 0.4,           # 거래량과 중간 관련성
        'Bollinger': 0.2,    # 거래량과 낮은 관련성
        'OBV': 1.0           # 거래량과 직접 관련 (가장 강하게 적용)
    }
    
    # 거래량 가중 평균 계산
    weighted_scores = []
    total_weight = 0
    weighted_details = {}
    
    for indicator, base_weight in base_weights.items():
        if indicator in indicator_scores:
            # 지표별 거래량 민감도에 따라 거래량 가중치 차등 적용
            sensitivity = volume_sensitivity.get(indicator, 0.5)
            # 거래량 가중치를 민감도에 따라 조정
            # 민감도가 높을수록 거래량 가중치의 영향을 더 받음
            adjusted_volume_weight = 1.0 + (avg_volume_weight - 1.0) * sensitivity
            
            # 조정된 거래량 가중치를 기본 가중치에 적용
            adjusted_weight = base_weight * adjusted_volume_weight
            
            weighted_score = indicator_scores[indicator] * adjusted_weight
            weighted_scores.append(weighted_score)
            total_weight += adjusted_weight
            
            weighted_details[indicator] = {
                'score': indicator_scores[indicator],
                'base_weight': base_weight,
                'volume_weight': avg_volume_weight,
                'volume_sensitivity': sensitivity,
                'adjusted_volume_weight': adjusted_volume_weight,
                'adjusted_weight': adjusted_weight,
                'weighted_score': weighted_score
            }
    
    # 최종 확률 계산
    if total_weight > 0:
        final_score = sum(weighted_scores) / total_weight
    else:
        final_score = 50
    
    # 확률로 변환 (0-100% 범위로 정규화)
    up_probability = max(0, min(100, final_score))
    down_probability = 100 - up_probability
    
    return up_probability, down_probability, indicator_scores, weighted_details

# 사이드바 설정
st.sidebar.markdown("""
    <div style='background: rgba(255, 255, 255, 0.15); padding: 1rem; border-radius: 10px; margin-bottom: 1.5rem;'>
        <h2 style='color: white; text-align: center; margin: 0; font-size: 1.4rem;'>⚙️ 설정</h2>
    </div>
""", unsafe_allow_html=True)

# 종목 선택
st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 0.8rem; border-radius: 10px; margin: 1rem 0;'>
        <p style='color: white; font-weight: bold; margin: 0; font-size: 1rem;'>🏢 종목 선택</p>
    </div>
""", unsafe_allow_html=True)

# 한국 주식 예시
korean_stocks = {
    "005490.KS": "포스코 홀딩스",
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "035420.KS": "NAVER",
    "051910.KS": "LG화학"
}

# 미국 주식 예시
us_stocks = {
    "AAPL": "애플",
    "TSLA": "테슬라",
    "MSFT": "마이크로소프트",
    "NVDA": "엔비디아",
    "GOOGL": "구글"
}

all_stocks = {**korean_stocks, **us_stocks}

ticker = st.sidebar.selectbox(
    "종목 선택",
    options=list(all_stocks.keys()),
    format_func=lambda x: f"{x} - {all_stocks[x]}",
    index=0
)

st.sidebar.info(f"**종목 코드:** {ticker}\n\n**회사명:** {all_stocks[ticker]}")

# 시간봉 선택
st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); 
                padding: 0.8rem; border-radius: 10px; margin: 1rem 0;'>
        <p style='color: white; font-weight: bold; margin: 0; font-size: 1rem;'>⏰ 시간봉 선택</p>
    </div>
""", unsafe_allow_html=True)

interval_options = {
    "일봉": "1d",
    "240분봉": "240m",
    "60분봉": "60m",
    "15분봉": "15m",
    "5분봉": "5m",
    "3분봉": "3m",
    "1분봉": "1m"
}

selected_interval_name = st.sidebar.selectbox(
    "시간봉 선택",
    options=list(interval_options.keys()),
    index=0,  # 기본값: 일봉
    help="분봉 데이터는 최근 60일 이내 데이터만 제공됩니다."
)

selected_interval = interval_options[selected_interval_name]

# 분봉 데이터 제한 안내 (정보성 메시지만)
if selected_interval in ['1m', '3m', '5m', '15m', '60m', '240m']:
    if '.KS' in ticker:
        st.sidebar.info("ℹ️ 한국 주식 분봉 데이터는 제한적일 수 있습니다. 자동으로 일봉으로 전환될 수 있습니다.")
    else:
        st.sidebar.info("ℹ️ 분봉 데이터는 최근 60일 이내 데이터만 제공됩니다.")

# 기간 선택
st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                padding: 0.8rem; border-radius: 10px; margin: 1rem 0;'>
        <p style='color: white; font-weight: bold; margin: 0; font-size: 1rem;'>📅 기간 선택</p>
    </div>
""", unsafe_allow_html=True)

# 분봉의 경우 기간 제한
if selected_interval in ['1m', '3m', '5m', '15m', '60m', '240m']:
    period_options = {
        "1일": 1,
        "3일": 3,
        "7일": 7,
        "15일": 15,
        "30일": 30,
        "60일": 60
    }
    default_index = 4  # 30일
else:
    period_options = {
        "3개월": 90,
        "6개월": 180,
        "1년": 365,
        "2년": 730,
        "5년": 1825
    }
    default_index = 1  # 6개월

selected_period = st.sidebar.selectbox(
    "기간 선택",
    options=list(period_options.keys()),
    index=default_index
)

end_date = datetime.now()
start_date = end_date - timedelta(days=period_options[selected_period])

# 분석 기간 설정
st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                padding: 0.8rem; border-radius: 10px; margin: 1rem 0;'>
        <p style='color: white; font-weight: bold; margin: 0; font-size: 1rem;'>📊 분석 설정</p>
    </div>
""", unsafe_allow_html=True)

# 시간봉에 따라 lookback_period 단위 조정
if selected_interval == '1m':
    # 1분봉: 1년 = 약 52만개 (너무 많으므로 제한)
    lookback_label = "확률 계산 기간 (봉)"
    lookback_min = 20
    lookback_max = 10000  # 약 7일치
    lookback_default = 1440  # 1일치
    lookback_step = 100
    lookback_help = "최근 N개의 봉 데이터를 기반으로 확률을 계산합니다. (1년 = 약 525,600봉)"
elif selected_interval == '3m':
    # 3분봉: 1년 = 약 17만개
    lookback_label = "확률 계산 기간 (봉)"
    lookback_min = 20
    lookback_max = 35040  # 1년치
    lookback_default = 480  # 1일치
    lookback_step = 100
    lookback_help = "최근 N개의 봉 데이터를 기반으로 확률을 계산합니다. (1년 = 약 175,200봉)"
elif selected_interval == '5m':
    # 5분봉: 1년 = 약 10만개
    lookback_label = "확률 계산 기간 (봉)"
    lookback_min = 20
    lookback_max = 105120  # 1년치
    lookback_default = 288  # 1일치
    lookback_step = 100
    lookback_help = "최근 N개의 봉 데이터를 기반으로 확률을 계산합니다. (1년 = 약 105,120봉)"
elif selected_interval == '15m':
    # 15분봉: 1년 = 약 3.5만개
    lookback_label = "확률 계산 기간 (봉)"
    lookback_min = 20
    lookback_max = 35040  # 1년치
    lookback_default = 96  # 1일치
    lookback_step = 50
    lookback_help = "최근 N개의 봉 데이터를 기반으로 확률을 계산합니다. (1년 = 약 35,040봉)"
elif selected_interval == '60m':
    # 60분봉: 1년 = 약 8,760개
    lookback_label = "확률 계산 기간 (봉)"
    lookback_min = 20
    lookback_max = 8760  # 1년치
    lookback_default = 240  # 약 10일치
    lookback_step = 50
    lookback_help = "최근 N개의 봉 데이터를 기반으로 확률을 계산합니다. (1년 = 8,760봉)"
elif selected_interval == '240m':
    # 240분봉: 1년 = 약 2,190개
    lookback_label = "확률 계산 기간 (봉)"
    lookback_min = 20
    lookback_max = 2190  # 1년치
    lookback_default = 60  # 약 10일치
    lookback_step = 10
    lookback_help = "최근 N개의 봉 데이터를 기반으로 확률을 계산합니다. (1년 = 2,190봉)"
else:
    # 일봉: 1년 = 365일
    lookback_label = "확률 계산 기간 (일)"
    lookback_min = 10
    lookback_max = 365  # 1년치
    lookback_default = 60  # 약 2개월
    lookback_step = 5
    lookback_help = "최근 N일의 데이터를 기반으로 확률을 계산합니다. (1년 = 365일)"

lookback_period = st.sidebar.slider(
    lookback_label,
    min_value=lookback_min,
    max_value=lookback_max,
    value=lookback_default,
    step=lookback_step,
    help=lookback_help
)

# 데이터 로드 후 통합 분석 정보 표시

# 데이터 로드
df = None
auto_fallback_to_daily = False

with st.spinner(f"{selected_interval_name} 데이터를 불러오는 중..."):
    df = load_stock_data(ticker, start_date, end_date, interval=selected_interval)
    
    # 한국 주식이고 분봉 데이터가 없으면 자동으로 일봉으로 폴백
    if (df is None or df.empty) and '.KS' in ticker and selected_interval in ['1m', '3m', '5m', '15m', '60m', '240m']:
        with st.spinner("분봉 데이터를 사용할 수 없어 일봉 데이터로 자동 전환 중..."):
            df = load_stock_data(ticker, start_date, end_date, interval='1d')
            if df is not None and not df.empty:
                auto_fallback_to_daily = True
                selected_interval = '1d'
                selected_interval_name = '일봉'

if df is None or df.empty:
    # 더 자세한 에러 메시지와 해결 방법 제시
    error_msg = "### ❌ 데이터를 불러올 수 없습니다\n\n"
    
    is_korean = '.KS' in ticker
    
    if selected_interval in ['1m', '3m', '5m', '15m', '60m', '240m']:
        error_msg += "**분봉 데이터 제한사항:**\n"
        if is_korean:
            error_msg += "- 한국 주식(.KS)의 경우 분봉 데이터가 매우 제한적입니다.\n"
            error_msg += "- Yahoo Finance는 한국 주식 분봉 데이터를 거의 제공하지 않습니다.\n"
            error_msg += "- 일봉 데이터 사용을 강력히 권장합니다.\n\n"
            error_msg += "**해결 방법:**\n"
            error_msg += "1. 일봉으로 변경하여 분석해보세요 (사이드바에서).\n"
            error_msg += "2. 기간을 조정해보세요.\n"
        else:
            error_msg += "- 분봉 데이터는 최근 60일 이내 데이터만 제공됩니다.\n"
            error_msg += "- 미국 주식의 경우 분봉 데이터가 제공되지만, API 제한이 있을 수 있습니다.\n\n"
            error_msg += "**해결 방법:**\n"
            error_msg += "1. 기간을 60일 이내로 조정해주세요 (사이드바에서).\n"
            error_msg += "2. 잠시 후 다시 시도해주세요 (새로고침).\n"
            error_msg += "3. 다른 분봉(15분봉, 60분봉 등)으로 시도해보세요.\n"
            error_msg += "4. 일봉으로 변경하여 분석해보세요.\n"
    else:
        error_msg += "**가능한 원인:**\n"
        error_msg += "- 인터넷 연결 문제\n"
        error_msg += "- Yahoo Finance API 일시적 오류\n"
        error_msg += "- 해당 종목의 데이터 제공 제한\n\n"
        error_msg += "**해결 방법:**\n"
        error_msg += "1. 인터넷 연결을 확인해주세요.\n"
        error_msg += "2. 잠시 후 다시 시도해주세요 (새로고침).\n"
        error_msg += "3. 다른 종목으로 시도해보세요.\n"
        error_msg += "4. 기간을 조정해보세요.\n"
    
    st.markdown(error_msg)
    st.stop()

# 자동 폴백 알림 (조건부 - 실제로 폴백했을 때만 표시)
if auto_fallback_to_daily:
    st.info("ℹ️ 분봉 데이터를 사용할 수 없어 일봉 데이터로 자동 전환되었습니다.")

# 데이터 전처리
df = df.sort_index()

# 시간봉에 따라 이동평균선 기간 조정
if selected_interval in ['1m', '3m', '5m']:
    # 단기 분봉의 경우 더 짧은 이동평균선 사용
    ma_periods = [5, 10, 20, 50]
elif selected_interval in ['15m', '60m', '240m']:
    # 중기 분봉
    ma_periods = [5, 20, 50, 100]
else:
    # 일봉
    ma_periods = [5, 20, 60, 120]

df['MA_5'] = df['Close'].rolling(window=ma_periods[0]).mean()
df['MA_20'] = df['Close'].rolling(window=ma_periods[1]).mean()
df['MA_60'] = df['Close'].rolling(window=ma_periods[2]).mean()
if len(df) >= ma_periods[3]:
    df['MA_120'] = df['Close'].rolling(window=ma_periods[3]).mean()

# 기술적 지표 계산
df['RSI'] = calculate_rsi(df['Close'], period=14)
df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df['Close'])
df['Stoch_K'], df['Stoch_D'] = calculate_stochastic(df['High'], df['Low'], df['Close'])
df['BB_Upper'], df['BB_Middle'], df['BB_Lower'] = calculate_bollinger_bands(df['Close'])
df['OBV'] = calculate_obv(df['Close'], df['Volume'])
df['Volume_Ratio'] = calculate_volume_ratio(df['Volume'])

# 통합 분석 정보 표시 (데이터 로드 후)
data_start_date = df.index[0] if len(df) > 0 else None
data_end_date = df.index[-1] if len(df) > 0 else None
data_count = len(df)
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 통합 분석 정보 카드
if data_start_date and data_end_date:
    # 날짜 형식 처리
    if isinstance(data_start_date, pd.Timestamp):
        start_str = data_start_date.strftime("%Y년 %m월 %d일 %H:%M")
    else:
        start_str = str(data_start_date)
    
    if isinstance(data_end_date, pd.Timestamp):
        end_str = data_end_date.strftime("%Y년 %m월 %d일 %H:%M")
    else:
        end_str = str(data_end_date)
    
    # 제목 업데이트 (종목명 포함)
    title_placeholder.markdown(f"""
    <h1 class="main-header" style="margin-bottom: 0; padding: 0.2rem 1rem 0.1rem 1rem;">
        {all_stocks[ticker]} 주가 예측을 통한 투자 의사결정
    </h1>
    """, unsafe_allow_html=True)

# 상승/하락 확률 계산
up_prob, down_prob, indicator_scores, weighted_details = calculate_weighted_probability(df, lookback_period=lookback_period)

# 과거 확률 계산 (1일 전, 1주 전, 1달 전)
def calculate_past_probability(df, days_ago, lookback_period):
    """과거 특정 시점의 확률 계산"""
    try:
        # 현재 인덱스가 datetime인지 확인
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        
        # 과거 시점 계산
        current_date = df.index[-1]
        target_date = current_date - pd.Timedelta(days=days_ago)
        
        # 해당 시점까지의 데이터만 추출
        past_df = df[df.index <= target_date]
        
        if len(past_df) < lookback_period:
            return None
        
        # 과거 시점의 확률 계산
        past_up_prob, _, _, _ = calculate_weighted_probability(past_df, lookback_period=lookback_period)
        return past_up_prob
    except:
        return None

# 과거 확률 계산
prob_1day_ago = calculate_past_probability(df, 1, lookback_period)
prob_1week_ago = calculate_past_probability(df, 7, lookback_period)
prob_1month_ago = calculate_past_probability(df, 30, lookback_period)

# 현재가 및 주요 지표
latest_price = df['Close'].iloc[-1]
previous_price = df['Close'].iloc[-2] if len(df) > 1 else latest_price
price_change = latest_price - previous_price
price_change_pct = (price_change / previous_price * 100) if previous_price != 0 else 0

# 데이터 시점 정보 계산
data_end_timestamp = df.index[-1] if len(df) > 0 else None
current_timestamp = datetime.now()
analysis_time = current_timestamp.strftime("%Y년 %m월 %d일 %H:%M:%S")

if data_end_timestamp:
    if isinstance(data_end_timestamp, pd.Timestamp):
        data_time_str = data_end_timestamp.strftime("%Y년 %m월 %d일 %H:%M:%S")
        # 데이터 지연 시간 계산
        if data_end_timestamp.tzinfo is None:
            # 타임존 정보가 없으면 현재 시간과 비교
            time_diff = current_timestamp - data_end_timestamp.replace(tzinfo=None)
        else:
            time_diff = current_timestamp.replace(tzinfo=None) - data_end_timestamp.replace(tzinfo=None)
        
        hours_diff = time_diff.total_seconds() / 3600
        days_diff = time_diff.days
        
        if days_diff > 1:
            data_delay = f"{days_diff}일 {int(hours_diff % 24)}시간 전"
            is_realtime = False
        elif hours_diff > 1:
            data_delay = f"{int(hours_diff)}시간 {int((time_diff.total_seconds() % 3600) / 60)}분 전"
            is_realtime = False
        elif time_diff.total_seconds() > 300:  # 5분 이상
            data_delay = f"{int(time_diff.total_seconds() / 60)}분 전"
            is_realtime = False
        else:
            data_delay = "실시간"
            is_realtime = True
    else:
        data_time_str = str(data_end_timestamp)
        data_delay = "확인 불가"
        is_realtime = False
else:
    data_time_str = "확인 불가"
    data_delay = "확인 불가"
    is_realtime = False

# 투자 의사결정
if up_prob >= 60:
    decision = "매수 추천"
    decision_class = "buy-signal"
    decision_icon = "🟢"
elif up_prob <= 40:
    decision = "매도 추천"
    decision_class = "sell-signal"
    decision_icon = "🔴"
else:
    decision = "관망 추천"
    decision_class = "hold-signal"
    decision_icon = "🟡"

# 메인 대시보드
# 투자 의사결정 카드 (강조) - 게이지 차트 포함
# 먼저 배경 카드를 생성
st.markdown(f"""
<div class="decision-card {decision_class}" style="position: relative; overflow: visible;">
""", unsafe_allow_html=True)

# 내부 컬럼 구조
decision_col1, decision_col2 = st.columns([1.8, 1])

with decision_col1:
    st.markdown(f"""
    <div style="text-align: center;">
        <h1 class="decision-title" style="margin: 0 0 1rem 0; display: flex; align-items: center; justify-content: center; gap: 15px;">
            <span style="font-size: 3rem;">{decision_icon}</span>
            <span>투자 의사결정: <span style="font-size: 2.5rem; text-decoration: underline;">{decision}</span></span>
        </h1>
        <div style="font-size: 1.4rem; margin: 1.5rem 0; line-height: 2;">
            <div style="margin-bottom: 1rem;">
                현재 주가 기준으로 예측된 확률:
            </div>
            <div style="display: flex; justify-content: center; align-items: center; gap: 2rem; flex-wrap: wrap;">
                <div>
                    <span class="probability-highlight prob-up">{up_prob:.1f}%</span>
                    <span style="font-size: 1.2rem; font-weight: bold;">상승 확률</span>
                </div>
                <div style="font-size: 2rem; font-weight: bold;">VS</div>
                <div>
                    <span class="probability-highlight prob-down">{down_prob:.1f}%</span>
                    <span style="font-size: 1.2rem; font-weight: bold;">하락 확률</span>
                </div>
            </div>
        </div>
        <div style="margin-top: 1.5rem; padding: 1rem; background: rgba(255, 255, 255, 0.3); border-radius: 10px; font-size: 1.1rem;">
            💡 <strong>분석 결과:</strong> {up_prob:.1f}%의 상승 확률과 {down_prob:.1f}%의 하락 확률로 인해 <strong>{decision}</strong>을 권장합니다.
        </div>
        <div style="margin-top: 1rem; padding: 1rem; background: rgba(255, 255, 255, 0.2); border-radius: 8px; font-size: 0.95rem; border: 1px solid rgba(255, 255, 255, 0.3);">
            <div style="font-weight: bold; margin-bottom: 0.8rem; font-size: 1rem;">📋 판단 기준:</div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; text-align: center;">
                <div style="padding: 0.8rem; background: rgba(40, 167, 69, 0.3); border-radius: 6px; border: 2px solid rgba(40, 167, 69, 0.6);">
                    <div style="font-weight: bold; font-size: 1.1rem; margin-bottom: 0.3rem;">🟢 매수 추천</div>
                    <div style="font-size: 0.9rem;">상승 확률 ≥ 60%</div>
                </div>
                <div style="padding: 0.8rem; background: rgba(255, 193, 7, 0.3); border-radius: 6px; border: 2px solid rgba(255, 193, 7, 0.6);">
                    <div style="font-weight: bold; font-size: 1.1rem; margin-bottom: 0.3rem;">🟡 관망 추천</div>
                    <div style="font-size: 0.9rem;">40% &lt; 상승 확률 &lt; 60%</div>
                </div>
                <div style="padding: 0.8rem; background: rgba(220, 53, 69, 0.3); border-radius: 6px; border: 2px solid rgba(220, 53, 69, 0.6);">
                    <div style="font-weight: bold; font-size: 1.1rem; margin-bottom: 0.3rem;">🔴 매도 추천</div>
                    <div style="font-size: 0.9rem;">상승 확률 ≤ 40%</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 데이터 정보 섹션을 별도로 분리 (각 항목을 개별 HTML로 분리)
    delay_bg_color = 'rgba(40, 167, 69, 0.1)' if is_realtime else 'rgba(255, 193, 7, 0.1)'
    delay_border_color = '#28a745' if is_realtime else '#ffc107'
    delay_text_color = '#28a745' if is_realtime else '#ffc107'
    delay_status = '실시간 데이터' if is_realtime else '지연 데이터'
    
    st.markdown('<div style="margin-top: 1rem; padding: 15px; background: rgba(255, 255, 255, 0.3); border-radius: 10px; border: 1px solid rgba(255, 255, 255, 0.4);"><div style="font-weight: bold; margin-bottom: 15px; font-size: 1rem; text-align: center; color: #333;">📋 데이터 정보</div>', unsafe_allow_html=True)
    
    # 데이터 기준 시점
    st.markdown(f'<div style="display: flex; align-items: center; padding: 8px 12px; margin-bottom: 8px; background: rgba(108, 117, 125, 0.1); border-radius: 8px; border-left: 4px solid #6c757d; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);"><div style="display: flex; align-items: center; gap: 10px; flex: 1;"><div style="width: 35px; height: 35px; border-radius: 50%; background: linear-gradient(135deg, #6c757d 0%, #6c757d 100%); display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 1rem;">📅</div><div><div style="font-size: 0.85rem; color: #666; margin-bottom: 2px; font-weight: 600;">데이터 기준 시점</div><div style="font-size: 1.1rem; font-weight: bold; color: #333;">{data_time_str}</div></div></div></div>', unsafe_allow_html=True)
    
    # 분석 수행 시점
    st.markdown(f'<div style="display: flex; align-items: center; padding: 8px 12px; margin-bottom: 8px; background: rgba(108, 117, 125, 0.1); border-radius: 8px; border-left: 4px solid #6c757d; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);"><div style="display: flex; align-items: center; gap: 10px; flex: 1;"><div style="width: 35px; height: 35px; border-radius: 50%; background: linear-gradient(135deg, #6c757d 0%, #6c757d 100%); display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 1rem;">⏰</div><div><div style="font-size: 0.85rem; color: #666; margin-bottom: 2px; font-weight: 600;">분석 수행 시점</div><div style="font-size: 1.1rem; font-weight: bold; color: #333;">{analysis_time}</div></div></div></div>', unsafe_allow_html=True)
    
    # 데이터 지연
    st.markdown(f'<div style="display: flex; align-items: center; padding: 8px 12px; margin-bottom: 8px; background: {delay_bg_color}; border-radius: 8px; border-left: 4px solid {delay_border_color}; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);"><div style="display: flex; align-items: center; gap: 10px; flex: 1;"><div style="width: 35px; height: 35px; border-radius: 50%; background: linear-gradient(135deg, {delay_border_color} 0%, {delay_border_color} 100%); display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 1rem;">🔄</div><div><div style="font-size: 0.85rem; color: #666; margin-bottom: 2px; font-weight: 600;">데이터 지연</div><div style="font-size: 1.1rem; font-weight: bold; color: {delay_text_color};">{data_delay}</div></div></div></div>', unsafe_allow_html=True)
    
    # 데이터 유효성
    st.markdown(f'<div style="display: flex; align-items: center; padding: 8px 12px; margin-bottom: 0; background: {delay_bg_color}; border-radius: 8px; border-left: 4px solid {delay_border_color}; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);"><div style="display: flex; align-items: center; gap: 10px; flex: 1;"><div style="width: 35px; height: 35px; border-radius: 50%; background: linear-gradient(135deg, {delay_border_color} 0%, {delay_border_color} 100%); display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 1rem;">📊</div><div><div style="font-size: 0.85rem; color: #666; margin-bottom: 2px; font-weight: 600;">데이터 유효성</div><div style="font-size: 1.1rem; font-weight: bold; color: {delay_text_color};">{delay_status}</div></div></div></div></div>', unsafe_allow_html=True)

with decision_col2:
    # 게이지 차트를 상자 배경 안에 배치
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.4) 0%, rgba(255, 255, 255, 0.2) 100%);
        border: 3px solid rgba(255, 255, 255, 0.5);
        border-radius: 15px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-top: 1rem;
    ">
    """, unsafe_allow_html=True)
    
    # 확률 게이지 차트 (delta 제거)
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = up_prob,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "상승 확률", 'font': {'size': 18}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#dc3545" if up_prob >= 60 else "#007bff" if up_prob <= 40 else "#ffc107"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': "rgba(0, 123, 255, 0.2)"},
                {'range': [40, 60], 'color': "lightgray"},
                {'range': [60, 100], 'color': "rgba(220, 53, 69, 0.2)"}
            ]
        }
    ))
    
    fig_gauge.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    
    st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
    
    # 과거 확률 표시 (행 구분, 시각화 개선)
    # 게이지 차트 높이를 고려하여 "데이터 정보" 제목과 같은 높이로 맞춤
    st.markdown("""
    <div style="
        margin-top: 1rem;
        padding: 15px;
        background: rgba(255, 255, 255, 0.3);
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.4);
    ">
        <div style="font-weight: bold; margin-bottom: 15px; font-size: 1rem; text-align: center; color: #333;">📊 과거 확률 비교</div>
    """, unsafe_allow_html=True)
    
    # 1일 전 확률
    if prob_1day_ago is not None:
        change_1day = up_prob - prob_1day_ago
        change_color_1day = "#dc3545" if change_1day > 0 else "#007bff" if change_1day < 0 else "#666"
        change_symbol_1day = "▲" if change_1day > 0 else "▼" if change_1day < 0 else "─"
        prob_bg_color_1day = "rgba(220, 53, 69, 0.15)" if prob_1day_ago >= 60 else "rgba(0, 123, 255, 0.15)" if prob_1day_ago <= 40 else "rgba(255, 193, 7, 0.15)"
        st.markdown(f"""
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 15px;
            margin-bottom: 10px;
            background: {prob_bg_color_1day};
            border-radius: 8px;
            border-left: 4px solid {change_color_1day};
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        ">
            <div style="display: flex; align-items: center; gap: 12px; flex: 1;">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: linear-gradient(135deg, {change_color_1day} 0%, {change_color_1day}dd 100%);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: white;
                    font-weight: bold;
                    font-size: 1.2rem;
                ">📅</div>
                <div>
                    <div style="font-size: 0.9rem; color: #666; margin-bottom: 3px; font-weight: 600;">1일 전</div>
                    <div style="font-size: 1.3rem; font-weight: bold; color: #333;">{prob_1day_ago:.1f}%</div>
                </div>
            </div>
            <div style="
                display: flex;
                align-items: center;
                gap: 8px;
                padding: 6px 12px;
                background: {change_color_1day}22;
                border-radius: 6px;
                border: 1px solid {change_color_1day}66;
            ">
                <span style="font-size: 1rem; color: {change_color_1day}; font-weight: bold;">{change_symbol_1day}</span>
                <span style="font-size: 0.95rem; color: {change_color_1day}; font-weight: bold;">{abs(change_1day):.1f}%p</span>
            </div>
            <div style="
                width: 120px;
                height: 8px;
                background: rgba(0, 0, 0, 0.1);
                border-radius: 4px;
                margin-left: 15px;
                overflow: hidden;
            ">
                <div style="
                    width: {prob_1day_ago}%;
                    height: 100%;
                    background: linear-gradient(90deg, {change_color_1day} 0%, {change_color_1day}dd 100%);
                    border-radius: 4px;
                    transition: width 0.3s ease;
                "></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="
            display: flex;
            align-items: center;
            padding: 12px 15px;
            margin-bottom: 10px;
            background: rgba(200, 200, 200, 0.1);
            border-radius: 8px;
            border-left: 4px solid #999;
        ">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: #ddd;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: #999;
                    font-size: 1.2rem;
                ">📅</div>
                <div>
                    <div style="font-size: 0.9rem; color: #666; margin-bottom: 3px; font-weight: 600;">1일 전</div>
                    <div style="font-size: 0.9rem; color: #999;">데이터 없음</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # 1주 전 확률
    if prob_1week_ago is not None:
        change_1week = up_prob - prob_1week_ago
        change_color_1week = "#dc3545" if change_1week > 0 else "#007bff" if change_1week < 0 else "#666"
        change_symbol_1week = "▲" if change_1week > 0 else "▼" if change_1week < 0 else "─"
        prob_bg_color_1week = "rgba(220, 53, 69, 0.15)" if prob_1week_ago >= 60 else "rgba(0, 123, 255, 0.15)" if prob_1week_ago <= 40 else "rgba(255, 193, 7, 0.15)"
        st.markdown(f"""
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 15px;
            margin-bottom: 10px;
            background: {prob_bg_color_1week};
            border-radius: 8px;
            border-left: 4px solid {change_color_1week};
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        ">
            <div style="display: flex; align-items: center; gap: 12px; flex: 1;">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: linear-gradient(135deg, {change_color_1week} 0%, {change_color_1week}dd 100%);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: white;
                    font-weight: bold;
                    font-size: 1.2rem;
                ">📆</div>
                <div>
                    <div style="font-size: 0.9rem; color: #666; margin-bottom: 3px; font-weight: 600;">1주 전</div>
                    <div style="font-size: 1.3rem; font-weight: bold; color: #333;">{prob_1week_ago:.1f}%</div>
                </div>
            </div>
            <div style="
                display: flex;
                align-items: center;
                gap: 8px;
                padding: 6px 12px;
                background: {change_color_1week}22;
                border-radius: 6px;
                border: 1px solid {change_color_1week}66;
            ">
                <span style="font-size: 1rem; color: {change_color_1week}; font-weight: bold;">{change_symbol_1week}</span>
                <span style="font-size: 0.95rem; color: {change_color_1week}; font-weight: bold;">{abs(change_1week):.1f}%p</span>
            </div>
            <div style="
                width: 120px;
                height: 8px;
                background: rgba(0, 0, 0, 0.1);
                border-radius: 4px;
                margin-left: 15px;
                overflow: hidden;
            ">
                <div style="
                    width: {prob_1week_ago}%;
                    height: 100%;
                    background: linear-gradient(90deg, {change_color_1week} 0%, {change_color_1week}dd 100%);
                    border-radius: 4px;
                    transition: width 0.3s ease;
                "></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="
            display: flex;
            align-items: center;
            padding: 12px 15px;
            margin-bottom: 10px;
            background: rgba(200, 200, 200, 0.1);
            border-radius: 8px;
            border-left: 4px solid #999;
        ">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: #ddd;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: #999;
                    font-size: 1.2rem;
                ">📆</div>
                <div>
                    <div style="font-size: 0.9rem; color: #666; margin-bottom: 3px; font-weight: 600;">1주 전</div>
                    <div style="font-size: 0.9rem; color: #999;">데이터 없음</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # 1달 전 확률
    if prob_1month_ago is not None:
        change_1month = up_prob - prob_1month_ago
        change_color_1month = "#dc3545" if change_1month > 0 else "#007bff" if change_1month < 0 else "#666"
        change_symbol_1month = "▲" if change_1month > 0 else "▼" if change_1month < 0 else "─"
        prob_bg_color_1month = "rgba(220, 53, 69, 0.15)" if prob_1month_ago >= 60 else "rgba(0, 123, 255, 0.15)" if prob_1month_ago <= 40 else "rgba(255, 193, 7, 0.15)"
        st.markdown(f"""
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 15px;
            margin-bottom: 0;
            background: {prob_bg_color_1month};
            border-radius: 8px;
            border-left: 4px solid {change_color_1month};
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        ">
            <div style="display: flex; align-items: center; gap: 12px; flex: 1;">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: linear-gradient(135deg, {change_color_1month} 0%, {change_color_1month}dd 100%);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: white;
                    font-weight: bold;
                    font-size: 1.2rem;
                ">📅</div>
                <div>
                    <div style="font-size: 0.9rem; color: #666; margin-bottom: 3px; font-weight: 600;">1달 전</div>
                    <div style="font-size: 1.3rem; font-weight: bold; color: #333;">{prob_1month_ago:.1f}%</div>
                </div>
            </div>
            <div style="
                display: flex;
                align-items: center;
                gap: 8px;
                padding: 6px 12px;
                background: {change_color_1month}22;
                border-radius: 6px;
                border: 1px solid {change_color_1month}66;
            ">
                <span style="font-size: 1rem; color: {change_color_1month}; font-weight: bold;">{change_symbol_1month}</span>
                <span style="font-size: 0.95rem; color: {change_color_1month}; font-weight: bold;">{abs(change_1month):.1f}%p</span>
            </div>
            <div style="
                width: 120px;
                height: 8px;
                background: rgba(0, 0, 0, 0.1);
                border-radius: 4px;
                margin-left: 15px;
                overflow: hidden;
            ">
                <div style="
                    width: {prob_1month_ago}%;
                    height: 100%;
                    background: linear-gradient(90deg, {change_color_1month} 0%, {change_color_1month}dd 100%);
                    border-radius: 4px;
                    transition: width 0.3s ease;
                "></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="
            display: flex;
            align-items: center;
            padding: 12px 15px;
            margin-bottom: 0;
            background: rgba(200, 200, 200, 0.1);
            border-radius: 8px;
            border-left: 4px solid #999;
        ">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    background: #ddd;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: #999;
                    font-size: 1.2rem;
                ">📅</div>
                <div>
                    <div style="font-size: 0.9rem; color: #666; margin-bottom: 3px; font-weight: 600;">1달 전</div>
                    <div style="font-size: 0.9rem; color: #999;">데이터 없음</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# 카드 닫기
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")

# 주요 지표
st.subheader("📊 주요 지표")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    change_color = "normal" if price_change >= 0 else "inverse"
    st.metric(
        "현재가",
        f"{latest_price:,.0f}" + ("원" if ".KS" in ticker else "$"),
        f"{price_change:+,.0f}" + ("원" if ".KS" in ticker else "$") + f" ({price_change_pct:+.2f}%)"
    )
    st.caption("💡 현재 주식의 거래 가격")

with col2:
    latest_rsi = df['RSI'].iloc[-1]
    rsi_status = "과매도" if latest_rsi < 30 else "과매수" if latest_rsi > 70 else "정상"
    st.metric("RSI", f"{latest_rsi:.1f}", rsi_status)
    st.caption("💡 상대강도지수: 30 이하 과매도, 70 이상 과매수")

with col3:
    latest_macd = df['MACD'].iloc[-1]
    macd_signal = df['MACD_Signal'].iloc[-1]
    macd_status = "상승" if latest_macd > macd_signal else "하락"
    st.metric("MACD", f"{latest_macd:.2f}", macd_status)
    st.caption("💡 이동평균수렴확산: 추세 전환 신호 지표")

with col4:
    latest_volume_ratio = df['Volume_Ratio'].iloc[-1]
    volume_status = "높음" if latest_volume_ratio > 1.5 else "낮음" if latest_volume_ratio < 0.5 else "보통"
    st.metric("거래량 비율", f"{latest_volume_ratio:.2f}x", volume_status)
    st.caption("💡 현재 거래량 / 평균 거래량 비율")

with col5:
    latest_price_ma20 = df['MA_20'].iloc[-1]
    ma_status = "상승" if latest_price > latest_price_ma20 else "하락"
    ma_label_map = {
        '1m': '20봉', '3m': '20봉', '5m': '20봉',
        '15m': '20봉', '60m': '20봉', '240m': '20봉',
        '1d': '20일'
    }
    ma_label = ma_label_map.get(selected_interval, '20일')
    st.metric(f"{ma_label} 이동평균", f"{latest_price_ma20:,.0f}" + ("원" if ".KS" in ticker else "$"), ma_status)
    st.caption("💡 최근 N기간의 평균 가격으로 추세 파악")

st.markdown("---")

# 지표별 점수 및 가중치 상세
st.subheader("📈 지표별 상세 분석")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 지표별 점수 (0-100)")
    
    # 지표별 설명
    indicator_descriptions = {
        'RSI': '상대강도지수: 가격 상승/하락의 상대적 강도 (30 이하 과매도, 70 이상 과매수)',
        'MACD': '이동평균수렴확산: 단기/장기 이동평균선 차이로 추세 전환 파악',
        'Stochastic': '스토캐스틱: 최근 가격 범위 내 현재 가격 위치 (20 이하 과매도, 80 이상 과매수)',
        'MA': '이동평균선: 최근 N기간 평균 가격으로 추세 방향 파악',
        'Bollinger': '볼린저 밴드: 가격 변동성과 과매수/과매도 구간 표시',
        'OBV': '거래량 균형: 거래량 추세로 가격 움직임 확인'
    }
    
    indicator_df = pd.DataFrame({
        '지표': list(indicator_scores.keys()),
        '점수': [indicator_scores[k] for k in indicator_scores.keys()],
        '설명': [indicator_descriptions.get(k, '기술적 지표') for k in indicator_scores.keys()],
        '의미': [
            '높을수록 상승 신호' if indicator_scores[k] > 50 else '낮을수록 하락 신호' if indicator_scores[k] < 50 else '중립'
            for k in indicator_scores.keys()
        ]
    })
    
    # 점수에 따라 색상 적용
    def color_score(val):
        if val >= 70:
            return 'background-color: #d4edda'  # 초록
        elif val >= 60:
            return 'background-color: #c3e6cb'  # 연한 초록
        elif val <= 30:
            return 'background-color: #f8d7da'  # 빨강
        elif val <= 40:
            return 'background-color: #f5c6cb'  # 연한 빨강
        else:
            return 'background-color: #fff3cd'  # 노랑
    
    styled_df = indicator_df.style.applymap(color_score, subset=['점수'])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

with col2:
    st.markdown("#### 가중평균 상세 (거래량 반영)")
    weighted_df = pd.DataFrame({
        '지표': [k for k in weighted_details.keys()],
        '기본 점수': [weighted_details[k]['score'] for k in weighted_details.keys()],
        '기본 가중치': [f"{weighted_details[k]['base_weight']*100:.1f}%" for k in weighted_details.keys()],
        '거래량 가중치': [f"{weighted_details[k]['volume_weight']:.2f}x" for k in weighted_details.keys()],
        '거래량 민감도': [f"{weighted_details[k].get('volume_sensitivity', 0.5):.1f}" for k in weighted_details.keys()],
        '조정 가중치': [f"{weighted_details[k]['adjusted_weight']*100:.1f}%" for k in weighted_details.keys()],
        '가중 점수': [f"{weighted_details[k]['weighted_score']:.1f}" for k in weighted_details.keys()]
    })
    st.dataframe(weighted_df, use_container_width=True, hide_index=True)
    st.caption("💡 거래량 민감도: 거래량과의 관련성 (1.0=직접 관련, 0.0=무관) - OBV는 거래량과 직접 관련되어 가장 높은 민감도 적용")

# 확률 시각화 섹션 제거 (게이지 차트는 투자 의사결정 섹션으로 이동됨)

# 주가 차트 및 기술적 지표
st.markdown("---")
st.subheader("📈 주가 차트 및 기술적 지표")

# 캔들스틱 차트
fig = make_subplots(
    rows=4, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=('주가 (캔들스틱)', 'RSI', 'MACD', '거래량'),
    row_heights=[0.4, 0.2, 0.2, 0.2]
)

# 캔들스틱
fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name="주가"
    ),
    row=1, col=1
)

# 이동평균선
ma_labels = {
    '1m': {5: '5봉', 10: '10봉', 20: '20봉', 50: '50봉'},
    '3m': {5: '5봉', 10: '10봉', 20: '20봉', 50: '50봉'},
    '5m': {5: '5봉', 10: '10봉', 20: '20봉', 50: '50봉'},
    '15m': {5: '5봉', 20: '20봉', 50: '50봉', 100: '100봉'},
    '60m': {5: '5봉', 20: '20봉', 50: '50봉', 100: '100봉'},
    '240m': {5: '5봉', 20: '20봉', 50: '50봉', 100: '100봉'},
    '1d': {5: '5일', 20: '20일', 60: '60일', 120: '120일'}
}

label_map = ma_labels.get(selected_interval, ma_labels['1d'])

fig.add_trace(
    go.Scatter(x=df.index, y=df['MA_20'], name=f"{label_map.get(ma_periods[1], '20')} 이동평균", line=dict(color='blue', width=1)),
    row=1, col=1
)
fig.add_trace(
    go.Scatter(x=df.index, y=df['MA_60'], name=f"{label_map.get(ma_periods[2], '60')} 이동평균", line=dict(color='orange', width=1)),
    row=1, col=1
)
if 'MA_120' in df.columns:
    fig.add_trace(
        go.Scatter(x=df.index, y=df['MA_120'], name=f"{label_map.get(ma_periods[3], '120')} 이동평균", line=dict(color='green', width=1)),
        row=1, col=1
    )

# 볼린저 밴드
fig.add_trace(
    go.Scatter(x=df.index, y=df['BB_Upper'], name="볼린저 상단", line=dict(color='rgba(255,0,0,0.3)', width=1), showlegend=False),
    row=1, col=1
)
fig.add_trace(
    go.Scatter(x=df.index, y=df['BB_Lower'], name="볼린저 하단", line=dict(color='rgba(255,0,0,0.3)', width=1), 
               fill='tonexty', fillcolor='rgba(255,0,0,0.1)', showlegend=False),
    row=1, col=1
)

# RSI
fig.add_trace(
    go.Scatter(x=df.index, y=df['RSI'], name="RSI", line=dict(color='purple', width=2)),
    row=2, col=1
)
fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

# MACD
fig.add_trace(
    go.Scatter(x=df.index, y=df['MACD'], name="MACD", line=dict(color='blue', width=2)),
    row=3, col=1
)
fig.add_trace(
    go.Scatter(x=df.index, y=df['MACD_Signal'], name="Signal", line=dict(color='red', width=2)),
    row=3, col=1
)
fig.add_trace(
    go.Bar(x=df.index, y=df['MACD_Hist'], name="Histogram", marker_color='gray'),
    row=3, col=1
)

# 거래량
colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' for i in range(len(df))]
fig.add_trace(
    go.Bar(x=df.index, y=df['Volume'], name="거래량", marker_color=colors, opacity=0.6),
    row=4, col=1
)

fig.update_layout(
    height=1000,
    xaxis_rangeslider_visible=False,
    hovermode='x unified',
    template='plotly_white'
)

fig.update_xaxes(title_text="날짜", row=4, col=1)
fig.update_yaxes(title_text="가격", row=1, col=1)
fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100])
fig.update_yaxes(title_text="MACD", row=3, col=1)
fig.update_yaxes(title_text="거래량", row=4, col=1)

st.plotly_chart(fig, use_container_width=True)

# 지표별 점수 차트
st.markdown("---")
st.subheader("📊 지표별 점수 비교")

fig_scores = go.Figure()

indicators = list(indicator_scores.keys())
scores = [indicator_scores[k] for k in indicators]

colors_map = ['#28a745' if s >= 60 else '#dc3545' if s <= 40 else '#ffc107' for s in scores]

fig_scores.add_trace(go.Bar(
    x=indicators,
    y=scores,
    marker_color=colors_map,
    text=[f'{s:.1f}' for s in scores],
    textposition='auto',
))

fig_scores.add_hline(y=50, line_dash="dash", line_color="gray", annotation_text="중립선 (50)")

fig_scores.update_layout(
    title="지표별 상승 신호 점수",
    xaxis_title="지표",
    yaxis_title="점수 (0-100)",
    yaxis_range=[0, 100],
    height=400,
    template='plotly_white'
)

st.plotly_chart(fig_scores, use_container_width=True)

# 푸터
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; padding: 1rem;'>"
    "주가 예측 투자 의사결정 대시보드 | Streamlit & yfinance로 제작 | 데이터는 Yahoo Finance에서 제공됩니다.<br>"
    "⚠️ 본 대시보드는 참고용이며, 실제 투자 결정에 대한 책임은 투자자 본인에게 있습니다."
    "</div>",
    unsafe_allow_html=True
)


