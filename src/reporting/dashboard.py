"""Streamlit 대시보드 — 스크리닝 결과를 시각적으로 분석한다.

실행: streamlit run src/reporting/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import datetime
import json
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import yaml

# 프로젝트 루트
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


@st.cache_data
def load_korean_names() -> dict[str, str]:
    """config/korean_names.yaml에서 한글 기업명 매핑을 로드한다."""
    path = ROOT / "config" / "korean_names.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def get_korean_name(ticker: str, english_name: str = "") -> str:
    """티커에 대한 한글 기업명을 반환한다. 매핑이 없으면 영문명을 반환."""
    return _korean_names.get(ticker, english_name)

# =========================================================================
# 데이터 로딩
# =========================================================================
@st.cache_data(ttl=300)  # 5분마다 자동 리로드 (자동 갱신 대응)
def load_data(market: str = "US") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output = ROOT / "output"
    # 새 형식(시장 접미사) 먼저 시도, 없으면 기존 형식 fallback (US만)
    csvs = sorted(output.glob(f"screening_{market}_*.csv"))
    if not csvs and market == "US":
        # 기존 형식 fallback — screening_KR_*.csv 등 다른 시장 파일 제외
        csvs = sorted(
            p for p in output.glob("screening_*.csv")
            if not any(f"_{m}_" in p.stem for m in ("KR", "JP", "CN", "EU"))
        )
    if not csvs:
        st.error(f"output/ 디렉토리에 {market} 스크리닝 결과가 없습니다. 파이프라인을 먼저 실행하세요.")
        st.stop()

    # 파일명에서 날짜 추출: screening_US_20260219.csv → 20260219
    stem = csvs[-1].stem
    parts = stem.split("_")
    latest = parts[-1]  # 항상 마지막이 날짜
    prefix = "_".join(parts[1:-1])  # 시장 코드 (있으면)

    if prefix:
        tag = f"{prefix}_{latest}"
    else:
        tag = latest

    screening = pd.read_csv(output / f"screening_{tag}.csv", index_col=0)
    factors = pd.read_csv(output / f"factors_{tag}.csv", index_col=0)
    portfolio = pd.read_csv(output / f"portfolio_{tag}.csv", index_col=0)

    return screening, factors, portfolio


@st.cache_data(ttl=300)
def load_meta(market: str = "US") -> dict:
    """파이프라인 메타 정보를 로드한다."""
    output = ROOT / "output"
    meta_path = output / f"meta_{market}.json"
    if not meta_path.exists() and market == "US":
        meta_path = output / "meta.json"  # 기존 형식 fallback
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_my_holdings(_file_mtime: float = 0, market: str = "US") -> list[dict]:
    """config/my_holdings.yaml에서 보유 종목을 로드한다.

    _file_mtime 파라미터로 파일 수정 시각을 전달받아,
    파일이 변경되면 캐시가 자동으로 무효화된다.
    market: "US"이면 holdings 키, "KR"이면 holdings_kr 키 로드.
    """
    path = ROOT / "config" / "my_holdings.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        key = "holdings_kr" if market == "KR" else "holdings"
        return data.get(key, [])
    return []


def get_my_holdings(market: str = "US") -> list[dict]:
    """보유 종목 로드 (파일 변경 시 캐시 자동 갱신)."""
    path = ROOT / "config" / "my_holdings.yaml"
    mtime = path.stat().st_mtime if path.exists() else 0
    return load_my_holdings(_file_mtime=mtime, market=market)


@st.cache_data(ttl=60)  # 1분마다 가격 갱신
def load_prices_and_fx(tickers: tuple[str, ...], market: str = "US") -> tuple[pd.DataFrame, float]:
    """종목들의 최근 3개월 가격과 환율을 가져온다.

    Note: tickers는 tuple로 받아야 st.cache_data가 정상 작동한다.
    """
    import yfinance as yf

    # 한국 시장: 환율 불필요 (원화 직접 표시)
    if market == "KR":
        fx_rate = 1.0
    else:
        fx_rate = 1450.0  # USD/KRW 기본값
        try:
            fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
            if len(fx_data) > 0:
                fx_rate = float(fx_data.iloc[-1])
        except Exception:
            pass

    # 주가 데이터 (3개월) — timeout 설정
    prices = pd.DataFrame()
    try:
        prices = yf.download(
            list(tickers), period="3mo", auto_adjust=True,
            progress=False, timeout=15, threads=True,
        )["Close"]
    except Exception:
        pass

    return prices, fx_rate


@st.cache_data(ttl=60)
def load_holding_fundamentals(tickers: tuple[str, ...]) -> dict[str, dict]:
    """보유 종목 펀더멘탈을 yfinance에서 직접 로드한다.

    TOP 30 스크리닝과 독립적으로 각 종목의 재무 데이터를 수집.
    """
    import yfinance as yf

    result: dict[str, dict] = {}
    for tk in tickers:
        try:
            result[tk] = yf.Ticker(tk).info
        except Exception:
            result[tk] = {}
    return result


@st.cache_data(ttl=60)  # 1분마다 가격 갱신
def load_dividend_etfs() -> pd.DataFrame:
    """배당 ETF 데이터를 수집하여 안정성 + 배당 수익률 기준으로 순위를 매긴다."""
    import yfinance as yf

    # 주요 배당 ETF 목록
    etf_list = {
        "SCHD": "슈왑 미국 배당 ETF",
        "VYM": "뱅가드 고배당 ETF",
        "HDV": "iShares 고배당 ETF",
        "DVY": "iShares 셀렉트 배당 ETF",
        "SPYD": "SPDR 고배당 ETF",
        "VIG": "뱅가드 배당 성장 ETF",
        "DGRO": "iShares 배당 성장 ETF",
        "NOBL": "ProShares 배당 귀족 ETF",
        "SDY": "SPDR 배당 귀족 ETF",
        "DIVO": "Amplify CWP 배당 인컴 ETF",
        "JEPI": "JP모건 프리미엄 인컴 ETF",
        "JEPQ": "JP모건 나스닥 프리미엄 인컴 ETF",
        "QYLD": "Global X 나스닥 커버드콜 ETF",
        "XYLD": "Global X S&P500 커버드콜 ETF",
        "DGRW": "WisdomTree 배당 성장 ETF",
        "FDL": "First Trust 고배당 ETF",
        "SPHD": "Invesco 고배당 저변동 ETF",
        "LVHD": "Legg Mason 저변동 고배당 ETF",
        "CDC": "VictoryShares 배당 가속 ETF",
        "RDVY": "First Trust 배당 상승 ETF",
    }

    tickers = list(etf_list.keys())

    # 3개월 가격 데이터
    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False)["Close"]
    except Exception:
        return pd.DataFrame()

    # 환율
    fx_rate = 1450.0
    try:
        fx_data = yf.download("KRW=X", period="5d", progress=False)["Close"]
        if len(fx_data) > 0:
            fx_rate = float(fx_data.iloc[-1])
    except Exception:
        pass

    rows = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        try:
            info = yf.Ticker(tk).info
        except Exception:
            continue

        div_yield = info.get("yield") or info.get("dividendYield") or 0
        beta = info.get("beta3Year") or info.get("beta") or 0

        current = float(ts.iloc[-1])
        current_krw = int(round(current * fx_rate))

        # 변동성 (3개월 일간 수익률 기준 연율화)
        daily_ret = ts.pct_change().dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0

        # 3개월 수익률
        ret_3m = (current / float(ts.iloc[0]) - 1) * 100

        # RSI (14일)
        delta = ts.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss_s = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        _gv = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
        _lv = float(loss_s.iloc[-1]) if pd.notna(loss_s.iloc[-1]) else 0.0
        rs = _gv / _lv if _lv != 0 else 100
        rsi = 100 - (100 / (1 + rs))

        # 20일 이평선
        _ma20_raw = ts.rolling(20).mean().iloc[-1]
        ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current

        # 매수 타이밍
        timing_score = 0
        if rsi <= 35:
            timing_score += 2
        elif rsi <= 45:
            timing_score += 1
        elif rsi >= 70:
            timing_score -= 2
        elif rsi >= 60:
            timing_score -= 1
        if current < ma20 * 0.97:
            timing_score += 1
        elif current > ma20 * 1.05:
            timing_score -= 1

        # 매수 목표가 계산
        target_price = None
        if timing_score >= 2:
            timing = "지금 매수"
        elif timing_score >= 1:
            timing = "매수 괜찮음"
        elif timing_score == 0:
            timing = "중립"
            target_price = int(round(ma20 * fx_rate))
        elif timing_score >= -1:
            timing = "조금 대기"
            target_price = int(round(ma20 * 0.98 * fx_rate))
        else:
            timing = "대기 권장"
            target_price = int(round(ma20 * 0.95 * fx_rate))

        # 종합 점수: 배당 높고 + 변동성 낮고 + 수익률 양호
        score = 0
        score += min(div_yield * 100 * 5, 30)  # 배당 수익률 (최대 30점)
        score += max(0, 30 - vol * 100)         # 저변동성 (최대 30점)
        score += min(max(ret_3m, 0) * 2, 20)    # 3개월 수익률 (최대 20점)
        if beta and beta < 1.0:
            score += 10                          # 저베타 가산
        if beta and beta > 1.3:
            score -= 10                          # 고베타 감점

        # 1주/1개월 평균
        avg_1w = int(round(ts.iloc[-5:].mean() * fx_rate)) if len(ts) >= 5 else None
        avg_1m = int(round(ts.iloc[-21:].mean() * fx_rate)) if len(ts) >= 21 else None
        avg_3m_val = int(round(ts.mean() * fx_rate))

        # 추천 수량: ETF 종합 점수 + 기술적 타이밍
        qty_score = 0
        if score >= 50:
            qty_score += 3
        elif score >= 40:
            qty_score += 2
        elif score >= 30:
            qty_score += 1
        qty_score += timing_score  # -2 ~ +2
        if qty_score >= 5:
            rec_qty = "5주"
        elif qty_score >= 4:
            rec_qty = "3주"
        elif qty_score >= 3:
            rec_qty = "2주"
        elif qty_score >= 2:
            rec_qty = "1주"
        else:
            rec_qty = "-"

        rows.append({
            "ticker": tk,
            "기업명": etf_list[tk],
            "배당수익률": f"{div_yield * 100:.1f}%",
            "매수 타이밍": timing,
            "추천 수량": rec_qty,
            "매수 목표가(원)": f"₩{target_price:,}" if target_price else "-",
            "현재가(원)": f"₩{current_krw:,}",
            "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
            "1개월 평균(원)": f"₩{avg_1m:,}" if avg_1m else "-",
            "3개월 평균(원)": f"₩{avg_3m_val:,}",
            "_score": score,
            "_fx": fx_rate,
            "_timing_order": {2: 0, 1: 1, 0: 2, -1: 3}.get(timing_score, 4),
            "_div_yield_raw": div_yield,
        })

    if not rows:
        return pd.DataFrame()

    # 매수 타이밍 좋은 순 → 배당수익률 높은 순
    df = pd.DataFrame(rows).sort_values(
        ["_timing_order", "_div_yield_raw"], ascending=[True, False]
    )
    fx_val = df["_fx"].iloc[0]
    result = df.set_index("ticker").drop(columns=["_score", "_fx", "_timing_order", "_div_yield_raw"])
    result.attrs["fx_rate"] = fx_val
    return result


@st.cache_data(ttl=60)
def load_korean_dividend_etfs() -> pd.DataFrame:
    """한국 배당 ETF 데이터를 수집하여 순위를 매긴다."""
    import yfinance as yf

    etf_path = ROOT / "config" / "korean_etfs.yaml"
    if not etf_path.exists():
        return pd.DataFrame()

    with open(etf_path, encoding="utf-8") as f:
        etf_cfg = yaml.safe_load(f)

    etf_list = {e["ticker"]: e["name"] for e in etf_cfg.get("etfs", [])}
    tickers = list(etf_list.keys())

    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False)["Close"]
    except Exception:
        return pd.DataFrame()

    # 배당금 이력 + 베타 수집
    div_yield_map: dict[str, float] = {}
    beta_map: dict[str, float] = {}
    for tk in tickers:
        try:
            tk_obj = yf.Ticker(tk)
            divs = tk_obj.dividends
            if len(divs) > 0:
                one_year_ago = pd.Timestamp.now(tz="Asia/Seoul") - pd.Timedelta(days=365)
                recent = divs[divs.index >= one_year_ago]
                total_div = recent.sum()
                price_now = prices[tk].dropna().iloc[-1] if tk in prices.columns else 0
                if price_now > 0:
                    div_yield_map[tk] = total_div / float(price_now)
            # 베타 조회
            beta_val = tk_obj.info.get("beta")
            if beta_val and beta_val > 0:
                beta_map[tk] = float(beta_val)
        except Exception:
            pass

    rows = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        div_yield = div_yield_map.get(tk, 0)
        beta = beta_map.get(tk, None)

        current = float(ts.iloc[-1])
        current_krw = int(round(current))  # 원화 직접

        daily_ret = ts.pct_change().dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0
        ret_3m = (current / float(ts.iloc[0]) - 1) * 100

        delta = ts.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss_s = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        _gv = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
        _lv = float(loss_s.iloc[-1]) if pd.notna(loss_s.iloc[-1]) else 0.0
        rs = _gv / _lv if _lv != 0 else 100
        rsi = 100 - (100 / (1 + rs))
        _ma20_raw = ts.rolling(20).mean().iloc[-1]
        ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current

        timing_score = 0
        if rsi <= 35:
            timing_score += 2
        elif rsi <= 45:
            timing_score += 1
        elif rsi >= 70:
            timing_score -= 2
        elif rsi >= 60:
            timing_score -= 1
        if current < ma20 * 0.97:
            timing_score += 1
        elif current > ma20 * 1.05:
            timing_score -= 1

        target_price = None
        if timing_score >= 2:
            timing = "지금 매수"
        elif timing_score >= 1:
            timing = "매수 괜찮음"
        elif timing_score == 0:
            timing = "중립"
            target_price = int(round(ma20))
        elif timing_score >= -1:
            timing = "조금 대기"
            target_price = int(round(ma20 * 0.98))
        else:
            timing = "대기 권장"
            target_price = int(round(ma20 * 0.95))

        score = 0
        score += min(div_yield * 100 * 5, 30)  # 배당수익률 (최대 30점)
        score += max(0, 30 - vol * 100)         # 저변동성 (최대 30점)
        score += min(max(ret_3m, 0) * 2, 20)    # 3개월 수익률 (최대 20점)
        if beta is not None:
            score += max(0, 20 - abs(beta) * 15)  # 저베타 보너스 (최대 20점)

        avg_1w = int(round(ts.iloc[-5:].mean())) if len(ts) >= 5 else None
        avg_1m = int(round(ts.iloc[-21:].mean())) if len(ts) >= 21 else None
        avg_3m_val = int(round(ts.mean()))

        qty_score = 0
        if score >= 50:
            qty_score += 3
        elif score >= 40:
            qty_score += 2
        elif score >= 30:
            qty_score += 1
        qty_score += timing_score
        if qty_score >= 5:
            rec_qty = "5주"
        elif qty_score >= 4:
            rec_qty = "3주"
        elif qty_score >= 3:
            rec_qty = "2주"
        elif qty_score >= 2:
            rec_qty = "1주"
        else:
            rec_qty = "-"

        rows.append({
            "ticker": tk,
            "기업명": etf_list[tk],
            "배당수익률": f"{div_yield * 100:.1f}%",
            "베타": f"{beta:.2f}" if beta is not None else "-",
            "매수 타이밍": timing,
            "추천 수량": rec_qty,
            "매수 목표가(원)": f"₩{target_price:,}" if target_price else "-",
            "현재가(원)": f"₩{current_krw:,}",
            "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
            "1개월 평균(원)": f"₩{avg_1m:,}" if avg_1m else "-",
            "3개월 평균(원)": f"₩{avg_3m_val:,}",
            "_score": score,
            "_timing_order": {2: 0, 1: 1, 0: 2, -1: 3}.get(timing_score, 4),
            "_div_yield_raw": div_yield,
        })

    if not rows:
        return pd.DataFrame()

    # 종합 점수 높은 순 → 매수 타이밍 좋은 순
    df = pd.DataFrame(rows).sort_values(
        ["_score", "_timing_order"], ascending=[False, True]
    )
    result = df.set_index("ticker").drop(columns=["_score", "_timing_order", "_div_yield_raw"])
    return result


# =========================================================================
# 페이지 설정
# =========================================================================
st.set_page_config(
    page_title="Quant Screener Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 상단 여백 줄이기 + Deploy/Stop 버튼 숨기기
st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    header[data-testid="stHeader"] { display: none; }
</style>
""", unsafe_allow_html=True)

# 시장별 자동 새로고침 (해당 거래소 운영 시간에만)
def _is_market_open(calendar_name: str) -> bool:
    import exchange_calendars as ecals
    cal = ecals.get_calendar(calendar_name)
    now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    return cal.is_open_on_minute(now_utc)

# =========================================================================
# Overview (단일 페이지)
# =========================================================================
st.title("Quant Screener")

# 시장 선택 (URL 파라미터 연동: ?market=KR)
_qp = st.query_params
_default_market = "한국" if _qp.get("market", "US").upper() == "KR" else "미국"
_market_selection = st.radio(
    "", ["미국", "한국"],
    index=["미국", "한국"].index(_default_market),
    horizontal=True, label_visibility="collapsed",
)
_market_code = "US" if _market_selection == "미국" else "KR"
st.query_params["market"] = _market_code
_calendar = "XNYS" if _market_code == "US" else "XKRX"

if _is_market_open(_calendar):
    st_autorefresh(interval=60_000, key=f"{_market_code}_refresh")

screening, factors, portfolio = load_data(_market_code)
_korean_names = load_korean_names()
_meta = load_meta(_market_code)

# 섹터, 기업명 매핑
sector_map = factors["sector"] if "sector" in factors.columns else pd.Series("", index=factors.index)
_eng_name_map = factors["company_name"] if "company_name" in factors.columns else pd.Series("", index=factors.index)
if _market_code == "KR":
    # 한국 시장: company_name이 이미 한글명
    name_map = _eng_name_map
else:
    name_map = pd.Series(
        {t: get_korean_name(t, _eng_name_map.get(t, "")) for t in factors.index},
        index=factors.index,
    )

# ── TOP 30 종목 테이블 ──
updated_at = _meta.get("last_updated", "")
_market_open = _is_market_open(_calendar)
if _market_code == "US":
    _market_status = "미국 장 운영 중 (실시간 반영)" if _market_open else "미국 장 마감"
else:
    _market_status = "한국 장 운영 중 (실시간 반영)" if _market_open else "한국 장 마감"
st.subheader("TOP 30")
if updated_at:
    st.caption(f"{updated_at} 기준 | {_market_status}")
else:
    st.caption(_market_status)

top30 = screening.head(30).copy()
top30_tickers = top30.index.tolist()

# 가격/환율 데이터 로드
prices_3m, fx_rate = load_prices_and_fx(tuple(top30_tickers), _market_code)


# 상승 가능성 계산 (종합점수 기반: 0~100 → 등급)
def _upside_label(score):
    if score >= 65:
        return "매우 높음"
    elif score >= 60:
        return "높음"
    elif score >= 55:
        return "보통"
    elif score >= 50:
        return "낮음"
    else:
        return "매우 낮음"


def _buy_timing(ts, ticker, fx):
    """현재 매수 타이밍 판단 + 매수 목표가 계산.

    Returns: (타이밍 문자열, 매수 목표가 원화 or None)
    """
    if len(ts) < 20:
        return "판단 불가", None

    current = float(ts.iloc[-1])

    # 1) RSI 계산 (14일)
    delta = ts.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    _gain_val = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
    _loss_val = float(loss.iloc[-1]) if pd.notna(loss.iloc[-1]) else 0.0
    rs = _gain_val / _loss_val if _loss_val != 0 else 100
    rsi = 100 - (100 / (1 + rs))

    # 2) 20일 이동평균 대비
    _ma20_raw = ts.rolling(20).mean().iloc[-1]
    ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current
    pct_from_ma20 = (current / ma20 - 1) * 100

    # 3) 최근 5일 추세
    recent_trend = (current / float(ts.iloc[-min(5, len(ts))]) - 1) * 100

    # 4) 1주 평균 대비 현재가
    avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
    pct_from_1w = (current / avg_1w - 1) * 100

    # 종합 점수
    score = 0

    if rsi <= 30:
        score += 2
    elif rsi <= 45:
        score += 1
    elif rsi >= 70:
        score -= 2
    elif rsi >= 60:
        score -= 1

    if pct_from_ma20 < -3:
        score += 1
    elif pct_from_ma20 > 5:
        score -= 1

    if -5 < recent_trend < -1:
        score += 1
    elif recent_trend < -5:
        score -= 1

    if pct_from_1w < -2:
        score += 1

    # 매수 목표가 계산
    # 지지선: 20일 이평선, 최근 저점, 볼린저 밴드 하단 등 참고
    target_price = None
    if score >= 2:
        timing = "지금 매수"
        # 이미 매수 적기 → 목표가 = 현재가
    elif score >= 1:
        timing = "매수 괜찮음"
    elif score == 0:
        timing = "중립"
        # 20일 이평선 부근까지 기다리기
        target_price = int(round(ma20 * fx))
    elif score >= -1:
        timing = "조금 대기"
        # 20일 이평선의 98% (약간의 눌림목)
        target_price = int(round(ma20 * 0.98 * fx))
    else:
        timing = "대기 권장"
        # 20일 이평선의 95% (더 큰 조정 기다리기)
        target_price = int(round(ma20 * 0.95 * fx))

    return timing, target_price


def _recommend_qty(ts, ticker):
    """데이터 분석 기반 매수 추천 수량.

    펀더멘탈(composite_score) + 기술적 타이밍을 종합하여 추천 수량 산출.
    """
    score = 0

    # 1) 펀더멘탈 — composite_score
    if ticker in screening.index:
        comp = screening.loc[ticker, "composite_score"]
        if comp >= 65:
            score += 3
        elif comp >= 60:
            score += 2
        elif comp >= 55:
            score += 1

    # 2) 기술적 타이밍 — _buy_timing()과 동일한 지표
    if len(ts) >= 20:
        current = float(ts.iloc[-1])
        delta = ts.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss_s = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        _gv = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
        _lv = float(loss_s.iloc[-1]) if pd.notna(loss_s.iloc[-1]) else 0.0
        rs = _gv / _lv if _lv != 0 else 100
        rsi = 100 - (100 / (1 + rs))
        _ma20_raw = ts.rolling(20).mean().iloc[-1]
        ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current
        pct_from_ma20 = (current / ma20 - 1) * 100 if ma20 > 1e-10 else 0
        _base_5d = float(ts.iloc[-5]) if len(ts) >= 5 and pd.notna(ts.iloc[-5]) and abs(float(ts.iloc[-5])) > 1e-10 else current
        recent_trend = (current / _base_5d - 1) * 100
        avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
        pct_from_1w = (current / avg_1w - 1) * 100 if avg_1w > 1e-10 else 0

        if rsi <= 30:
            score += 2
        elif rsi <= 45:
            score += 1
        elif rsi >= 70:
            score -= 2
        elif rsi >= 60:
            score -= 1

        if pct_from_ma20 < -3:
            score += 1
        elif pct_from_ma20 > 5:
            score -= 1

        if -5 < recent_trend < -1:
            score += 1
        elif recent_trend < -5:
            score -= 1

        if pct_from_1w < -2:
            score += 1

    if score >= 5:
        return "5주"
    elif score >= 4:
        return "3주"
    elif score >= 3:
        return "2주"
    elif score >= 2:
        return "1주"
    else:
        return "-"


rows = []
for ticker in top30_tickers:
    row_s = top30.loc[ticker]
    name_kr = name_map.get(ticker, "")
    sector_kr = sector_map.get(ticker, "")
    upside = _upside_label(row_s["composite_score"])
    rank_val = int(row_s["rank"]) if "rank" in row_s else 0

    # 가격 계산 (원화 환산)
    current_krw = avg_1w = avg_1m = avg_3m = None
    buy_timing = "판단 불가"
    target_krw = None
    rec_qty = "-"
    if not prices_3m.empty and ticker in prices_3m.columns:
        ts = prices_3m[ticker].dropna()
        if len(ts) > 0:
            current_krw = int(round(ts.iloc[-1] * fx_rate))
        if len(ts) >= 5:
            avg_1w = int(round(ts.iloc[-5:].mean() * fx_rate))
        if len(ts) >= 21:
            avg_1m = int(round(ts.iloc[-21:].mean() * fx_rate))
        if len(ts) >= 1:
            avg_3m = int(round(ts.mean() * fx_rate))
        buy_timing, target_krw = _buy_timing(ts, ticker, fx_rate)
        rec_qty = _recommend_qty(ts, ticker)

    row_dict = {
        "기업명": name_kr,
        "상승 가능성": upside,
        "매수 타이밍": buy_timing,
        "추천 수량": rec_qty,
        "매수 목표가(원)": f"₩{target_krw:,}" if target_krw else "-",
        "현재가(원)": f"₩{current_krw:,}" if current_krw else "-",
        "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
        "1개월 평균(원)": f"₩{avg_1m:,}" if avg_1m else "-",
        "3개월 평균(원)": f"₩{avg_3m:,}" if avg_3m else "-",
    }
    row_dict["분야"] = sector_kr
    # 분야를 맨 앞에 배치
    row_dict = {"분야": row_dict.pop("분야"), **row_dict}
    rows.append(row_dict)

display_df = pd.DataFrame(rows, index=top30_tickers)

# 상승 가능성 높은 순 → 매수 타이밍 좋은 순 정렬
_upside_order = {"매우 높음": 0, "높음": 1, "보통": 2, "낮음": 3, "매우 낮음": 4}
_timing_order = {"지금 매수": 0, "매수 괜찮음": 1, "중립": 2, "조금 대기": 3, "대기 권장": 4, "판단 불가": 5}
display_df["_s1"] = display_df["상승 가능성"].map(_upside_order).fillna(9)
display_df["_s2"] = display_df["매수 타이밍"].map(_timing_order).fillna(9)
display_df = display_df.sort_values(["_s1", "_s2"]).drop(columns=["_s1", "_s2"])

st.dataframe(display_df, use_container_width=True, height=700)
st.markdown(
    """<small>
<b>상승 가능성</b> — 장기 전망 (팩터 점수 + 추세 품질 + 시장 전망 종합). 향후 수개월~1년 관점의 상승 여력.<br>
<b>매수 타이밍</b> — 단기 기술적 진입 시점 (RSI·이동평균·최근 추세 기반). '대기'는 단기 과열이니 며칠~몇 주 눌림목을 기다리라는 의미.
<br><b>매수 목표가(원)</b> — 타이밍이 '중립/대기'인 경우, 20일 이동평균선 기반 추천 매수가 (중립: 20MA, 조금 대기: 20MA×0.98, 대기 권장: 20MA×0.95).
<br>예) 상승 가능성 '높음' + 매수 타이밍 '조금 대기' = <i>"좋은 주식이지만 단기 과열이니 살짝 빠질 때 사면 더 유리"</i>
</small>""",
    unsafe_allow_html=True,
)

st.markdown("---")

# ── 배당 ETF ──
st.subheader("배당 ETF")

div_etf_df = load_korean_dividend_etfs() if _market_code == "KR" else load_dividend_etfs()
if not div_etf_df.empty:
    st.dataframe(div_etf_df, use_container_width=True, height=550)
    st.markdown(
        """<small>
<b>배당수익률</b> — 최근 12개월 기준 연간 배당금 / 현재가. 높을수록 배당 수입이 큼.<br>
<b>매수 타이밍</b> — RSI·이동평균 기반 단기 진입 시점. 개별 주식과 동일한 기준.<br>
<b>순위 기준</b> — 배당수익률 높고, 변동성 낮고, 3개월 수익률 양호하며, 베타가 낮은 ETF가 상위.
</small>""",
        unsafe_allow_html=True,
    )
else:
    st.warning("배당 ETF 데이터를 불러오지 못했습니다.")

st.markdown("---")

# ── 현재 보유 종목 ──
my_holdings = get_my_holdings(market=_market_code)

if my_holdings:
    st.subheader("현재 보유 종목")

    holding_tickers = [h["ticker"] for h in my_holdings]
    hold_prices, hold_fx = load_prices_and_fx(tuple(holding_tickers), market=_market_code)
    fund_data = load_holding_fundamentals(tuple(holding_tickers))

    # ── 산업/섹터 벤치마크 (MSCI 방식 섹터 상대 평가용) ──
    # 1차: 산업(industry) 수준, 2차: 섹터(sector) 수준, 3차: 시장 전체
    # 출처: Damodaran NYU Stern 2025, CSIMarket, SimplyWallSt 산업별 통계
    _INDUSTRY_BENCH = {
        # Industrials 하위
        "Aerospace & Defense":              {"pe": 45, "roe": 0.12, "margin": 0.09, "de": 75, "rev_g": 0.05, "earn_g": 0.07},
        # Technology 하위
        "Semiconductors":                   {"pe": 38, "roe": 0.15, "margin": 0.18, "de": 30, "rev_g": 0.12, "earn_g": 0.15},
        "Consumer Electronics":             {"pe": 30, "roe": 0.25, "margin": 0.20, "de": 60, "rev_g": 0.08, "earn_g": 0.10},
        "Software - Application":           {"pe": 45, "roe": 0.15, "margin": 0.18, "de": 35, "rev_g": 0.15, "earn_g": 0.15},
        "Software - Infrastructure":        {"pe": 50, "roe": 0.12, "margin": 0.15, "de": 40, "rev_g": 0.18, "earn_g": 0.18},
        # Healthcare 하위
        "Drug Manufacturers - General":     {"pe": 22, "roe": 0.18, "margin": 0.20, "de": 60, "rev_g": 0.07, "earn_g": 0.08},
        "Biotechnology":                    {"pe": 30, "roe": 0.10, "margin": 0.10, "de": 50, "rev_g": 0.10, "earn_g": 0.12},
        "Drug Manufacturers - Specialty & Generic": {"pe": 15, "roe": 0.12, "margin": 0.12, "de": 55, "rev_g": 0.05, "earn_g": 0.06},
        # Financial Services 하위
        "Insurance - Property & Casualty":  {"pe": 13, "roe": 0.12, "margin": 0.09, "de": 30, "rev_g": 0.06, "earn_g": 0.08},
        "Insurance - Diversified":          {"pe": 14, "roe": 0.15, "margin": 0.12, "de": 50, "rev_g": 0.06, "earn_g": 0.08},
        "Asset Management":                 {"pe": 16, "roe": 0.14, "margin": 0.22, "de": 40, "rev_g": 0.06, "earn_g": 0.08},
        "Credit Services":                  {"pe": 14, "roe": 0.18, "margin": 0.20, "de": 60, "rev_g": 0.08, "earn_g": 0.10},
        # Consumer 하위
        "Discount Stores":                  {"pe": 30, "roe": 0.25, "margin": 0.03, "de": 70, "rev_g": 0.07, "earn_g": 0.08},
        "Entertainment":                    {"pe": 30, "roe": 0.15, "margin": 0.12, "de": 65, "rev_g": 0.08, "earn_g": 0.10},
        "Specialty Retail":                 {"pe": 18, "roe": 0.20, "margin": 0.06, "de": 50, "rev_g": 0.05, "earn_g": 0.06},
        "Furnishings, Fixtures & Appliances": {"pe": 15, "roe": 0.15, "margin": 0.07, "de": 50, "rev_g": 0.05, "earn_g": 0.06},
    }

    _SECTOR_BENCH = {
        "Technology":             {"pe": 35, "roe": 0.18, "margin": 0.19, "de": 45,  "rev_g": 0.10, "earn_g": 0.12},
        "Healthcare":             {"pe": 25, "roe": 0.14, "margin": 0.14, "de": 55,  "rev_g": 0.08, "earn_g": 0.10},
        "Financial Services":     {"pe": 15, "roe": 0.11, "margin": 0.18, "de": 90,  "rev_g": 0.06, "earn_g": 0.08},
        "Industrials":            {"pe": 25, "roe": 0.13, "margin": 0.08, "de": 80,  "rev_g": 0.06, "earn_g": 0.08},
        "Consumer Cyclical":      {"pe": 25, "roe": 0.14, "margin": 0.08, "de": 75,  "rev_g": 0.07, "earn_g": 0.09},
        "Consumer Defensive":     {"pe": 22, "roe": 0.16, "margin": 0.08, "de": 80,  "rev_g": 0.05, "earn_g": 0.06},
        "Energy":                 {"pe": 12, "roe": 0.14, "margin": 0.09, "de": 45,  "rev_g": 0.04, "earn_g": 0.05},
        "Utilities":              {"pe": 18, "roe": 0.09, "margin": 0.12, "de": 130, "rev_g": 0.04, "earn_g": 0.05},
        "Real Estate":            {"pe": 35, "roe": 0.07, "margin": 0.18, "de": 85,  "rev_g": 0.05, "earn_g": 0.05},
        "Communication Services": {"pe": 20, "roe": 0.13, "margin": 0.14, "de": 65,  "rev_g": 0.06, "earn_g": 0.08},
        "Basic Materials":        {"pe": 16, "roe": 0.11, "margin": 0.08, "de": 50,  "rev_g": 0.05, "earn_g": 0.05},
    }
    _MARKET_BENCH = {"pe": 22, "roe": 0.14, "margin": 0.12, "de": 70, "rev_g": 0.07, "earn_g": 0.08}

    def _holding_assess(ts, pnl_pct, fund_info):
        """통합 종목 평가 — 섹터 상대 펀더멘탈 + 기술적 + 수익률을 독립 계산.

        펀더멘탈은 yfinance info에서 직접 가져와 해당 섹터 중앙값 대비 상대 평가.
        MSCI 방식의 섹터 상대 스코어링 적용.

        Args:
            ts: 3개월 가격 시계열
            pnl_pct: 현재 수익률 (%)
            fund_info: yfinance Ticker.info dict

        Returns: (추가 매수 추천, 손절 판단, 추천 수량)
        """
        score = 0

        # 1) 섹터 상대 펀더멘탈 — 산업/섹터 중앙값 대비 비교 (산업→섹터→시장 순)
        industry = fund_info.get("industry", "")
        sector = fund_info.get("sector", "")
        bench = _INDUSTRY_BENCH.get(industry) or _SECTOR_BENCH.get(sector) or _MARKET_BENCH

        # PE (낮을수록 좋음): 섹터 중앙값 대비 비율
        pe = fund_info.get("forwardPE") or fund_info.get("forwardPe") or fund_info.get("trailingPE") or fund_info.get("trailingPe")
        if pe and pe > 0 and bench["pe"] > 0:
            ratio = pe / bench["pe"]
            if ratio < 0.65:       # 섹터 대비 35%+ 저평가
                score += 2
            elif ratio < 1.0:      # 섹터 평균보다 저렴
                score += 1
            elif ratio > 1.5:      # 섹터 대비 50%+ 고평가
                score -= 1

        # ROE (높을수록 좋음): 섹터 중앙값 대비
        roe = fund_info.get("returnOnEquity")
        if roe is not None and bench["roe"] > 0:
            if roe < 0:
                score -= 1
            else:
                ratio = roe / bench["roe"]
                if ratio > 1.5:    # 섹터 대비 50%+ 우수
                    score += 2
                elif ratio > 1.0:  # 섹터 평균 이상
                    score += 1
                elif ratio < 0.5:  # 섹터 대비 50%+ 열등
                    score -= 1

        # 순이익률 (높을수록 좋음): 섹터 중앙값 대비
        margins = fund_info.get("profitMargins")
        if margins is not None and bench["margin"] > 0:
            if margins < 0:
                score -= 1
            else:
                ratio = margins / bench["margin"]
                if ratio > 1.5:
                    score += 1
                elif ratio < 0.5:
                    score -= 1

        # D/E (낮을수록 좋음): 섹터 중앙값 대비
        dte = fund_info.get("debtToEquity")
        if dte is not None and bench["de"] > 0:
            ratio = dte / bench["de"]
            if ratio < 0.6:        # 섹터 대비 건전
                score += 1
            elif ratio > 1.8:      # 섹터 대비 과다 부채
                score -= 1

        # 매출 성장률: 섹터 중앙값 대비 절대 차이
        rev_g = fund_info.get("revenueGrowth")
        if rev_g is not None:
            diff = rev_g - bench["rev_g"]
            if diff > 0.10:        # 섹터보다 10%p+ 높은 성장
                score += 1
            elif diff < -0.10:     # 섹터보다 10%p+ 낮은 성장
                score -= 1

        # 이익 성장률: 섹터 중앙값 대비 절대 차이
        earn_g = fund_info.get("earningsGrowth")
        if earn_g is not None:
            diff = earn_g - bench["earn_g"]
            if diff > 0.10:
                score += 1
            elif diff < -0.15:     # 이익은 변동성 크므로 여유 있게
                score -= 1

        # 2) 기술적 타이밍 — 가격 데이터에서 독립 계산
        if len(ts) >= 20:
            current = float(ts.iloc[-1])

            delta = ts.diff()
            gain = delta.where(delta > 0, 0.0).rolling(14).mean()
            loss_s = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
            _gv = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
            _lv = float(loss_s.iloc[-1]) if pd.notna(loss_s.iloc[-1]) else 0.0
            rs = _gv / _lv if _lv != 0 else 100
            rsi = 100 - (100 / (1 + rs))

            _ma20_raw = ts.rolling(20).mean().iloc[-1]
            ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current
            pct_from_ma20 = (current / ma20 - 1) * 100 if ma20 > 1e-10 else 0
            _base_5d = float(ts.iloc[-5]) if len(ts) >= 5 and pd.notna(ts.iloc[-5]) and abs(float(ts.iloc[-5])) > 1e-10 else current
            recent_trend = (current / _base_5d - 1) * 100
            avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
            pct_from_1w = (current / avg_1w - 1) * 100 if avg_1w > 1e-10 else 0

            if rsi <= 30:
                score += 2
            elif rsi <= 45:
                score += 1
            elif rsi >= 70:
                score -= 2
            elif rsi >= 60:
                score -= 1

            if pct_from_ma20 < -3:
                score += 1
            elif pct_from_ma20 > 5:
                score -= 1

            if -5 < recent_trend < -1:
                score += 1
            elif recent_trend < -5:
                score -= 1

            if pct_from_1w < -2:
                score += 1

            high_3m = float(ts.max())
            from_high = (current / high_3m - 1) * 100 if abs(high_3m) > 1e-10 else 0.0
            if from_high < -25:
                score -= 2
            elif from_high < -15:
                score -= 1

        # 3) 수익률 보정
        if -5 <= pnl_pct < 0:
            score += 1
        elif pnl_pct < -25:
            score -= 2
        elif pnl_pct < -15:
            score -= 1
        elif pnl_pct > 10:
            score += 1

        # 추천 수량
        if score >= 7:
            qty = "5주"
        elif score >= 5:
            qty = "3주"
        elif score >= 3:
            qty = "2주"
        elif score >= 1:
            qty = "1주"
        else:
            qty = "-"

        # 통합 판정
        if score >= 5:
            return "적극 추가 매수", "존버 (유망)", qty
        elif score >= 3:
            return "추가 매수 괜찮음", "존버 (보유)", qty
        elif score >= 1:
            return "중립", "관망", qty
        elif score >= -1:
            return "추가 매수 보류", "관망", qty
        elif score >= -3:
            return "추가 매수 비추", "손절 검토", qty
        else:
            return "추가 매수 비추", "손절 권장", qty

    hold_rows = []
    total_cost = 0
    total_value = 0

    for h in my_holdings:
        tk = h["ticker"]
        nm = h["name"]
        shares = h["shares"]
        cost = h["cost_krw"]
        total_cost += cost

        current_krw = avg_1w = None
        current_val = 0
        stop_loss = "판단 불가"
        add_buy = "판단 불가"
        rec_qty = "-"

        if not hold_prices.empty and tk in hold_prices.columns:
            ts = hold_prices[tk].dropna()
            if len(ts) > 0:
                current_krw = int(round(ts.iloc[-1] * hold_fx))
                current_val = int(round(ts.iloc[-1] * hold_fx * shares))
            if len(ts) >= 5:
                avg_1w = int(round(ts.iloc[-5:].mean() * hold_fx))

            pnl_pct_raw = ((current_val - cost) / cost * 100) if cost > 0 else 0
            add_buy, stop_loss, rec_qty = _holding_assess(ts, pnl_pct_raw, fund_data.get(tk, {}))

        total_value += current_val
        pnl = current_val - cost
        pnl_pct = (pnl / cost * 100) if cost > 0 else 0

        hold_rows.append({
            "기업명": nm,
            "추가 매수 추천": add_buy,
            "추천 수량": rec_qty,
            "손절 판단": stop_loss,
            "보유수량": f"{shares:.2f}" if shares != int(shares) else str(int(shares)),
            "투자원금(원)": f"₩{cost:,}",
            "현재가치(원)": f"₩{current_val:,}" if current_val else "-",
            "수익률": f"{pnl_pct:+.1f}%",
            "현재가(원)": f"₩{current_krw:,}" if current_krw else "-",
            "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
        })

    hold_df = pd.DataFrame(hold_rows, index=holding_tickers)

    # 추가 매수 추천 기준 정렬
    _buy_order = {
        "적극 추가 매수": 0,
        "추가 매수 괜찮음": 1,
        "중립": 2,
        "추가 매수 보류": 3,
        "추가 매수 비추": 4,
        "판단 불가": 5,
    }
    hold_df["_sort"] = hold_df["추가 매수 추천"].map(_buy_order).fillna(9)
    hold_df = hold_df.sort_values("_sort").drop(columns=["_sort"])

    # 요약 메트릭
    total_pnl = total_value - total_cost
    total_pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0

    col_h1, col_h2, col_h3, col_h4 = st.columns(4)
    with col_h1:
        st.metric("총 투자원금", f"₩{total_cost:,}")
    with col_h2:
        st.metric("현재 평가금액", f"₩{total_value:,}")
    with col_h3:
        st.metric("총 수익/손실", f"₩{total_pnl:,}", f"{total_pnl_pct:+.1f}%")
    with col_h4:
        st.metric("보유 종목 수", f"{len(my_holdings)}종목")

    st.dataframe(hold_df, use_container_width=True, height=500)

st.markdown("---")

# ── 적중률 ──
st.subheader("적중률")

_accuracy_path = ROOT / "output" / "feedback" / f"accuracy_report_{_market_code}.csv"
_weights_path = ROOT / "output" / "feedback" / f"weight_adjustments_{_market_code}.json"
_history_path = ROOT / "output" / "feedback" / f"recommendation_history_{_market_code}.csv"
# 기존 파일(접미사 없는) fallback (US만)
if _market_code == "US":
    if not _accuracy_path.exists():
        _alt = ROOT / "output" / "feedback" / "accuracy_report.csv"
        if _alt.exists():
            _accuracy_path = _alt
    if not _weights_path.exists():
        _alt = ROOT / "output" / "feedback" / "weight_adjustments.json"
        if _alt.exists():
            _weights_path = _alt
    if not _history_path.exists():
        _alt = ROOT / "output" / "feedback" / "recommendation_history.csv"
        if _alt.exists():
            _history_path = _alt

if _accuracy_path.exists():
    _acc_df = pd.read_csv(_accuracy_path)
    if not _acc_df.empty:
        # 적중률 요약
        _acc_top30 = _acc_df[_acc_df["source"] == "top30"]

        _has_data = False
        _horizon_cards = []
        for h in [1, 3, 5, 7, 14, 30]:
            hdata = _acc_top30[_acc_top30["horizon_days"] == h]
            if hdata.empty:
                continue
            _has_data = True
            _pos_rate = hdata["was_positive"].mean() * 100
            _avg_ret = hdata["return_pct"].mean()
            _avg_up = hdata.loc[hdata["return_pct"] > 0, "return_pct"].mean() if (hdata["return_pct"] > 0).any() else 0
            _avg_down = hdata.loc[hdata["return_pct"] <= 0, "return_pct"].mean() if (hdata["return_pct"] <= 0).any() else 0
            _horizon_cards.append((h, _pos_rate, _avg_ret, _avg_up, _avg_down, len(hdata)))

        if _has_data:
            # 카드형 레이아웃
            _cols = st.columns(len(_horizon_cards))
            for _col, (h, pos, avg, avg_up, avg_down, cnt) in zip(_cols, _horizon_cards):
                _emoji = "🟢" if pos >= 60 else "🟡" if pos >= 45 else "🔴"
                _ret_color = "green" if avg >= 0 else "red"
                _col.markdown(
                    f"<div style='text-align:center; padding:12px; "
                    f"border-radius:12px; border:1px solid #333; background:#1a1a2e;'>"
                    f"<div style='font-size:13px; color:#888;'>{h}일 후</div>"
                    f"<div style='font-size:32px; font-weight:bold; margin:4px 0;'>{_emoji} {pos:.0f}%</div>"
                    f"<div style='font-size:12px; color:#888;'>적중률 ({cnt}건)</div>"
                    f"<div style='margin-top:8px; font-size:14px; color:{_ret_color};'>"
                    f"평균 {avg:+.2f}%</div>"
                    f"<div style='font-size:11px; color:#666; margin-top:4px;'>"
                    f"상승 평균 <span style=\"color:#4caf50\">{avg_up:+.2f}%</span>"
                    f" · 하락 평균 <span style=\"color:#f44336\">{avg_down:+.2f}%</span></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("적중률 데이터 축적 중...")
    else:
        st.info("적중률 데이터 축적 중...")
elif _history_path.exists():
    _hist_df = pd.read_csv(_history_path)
    _days = _hist_df["date"].nunique() if not _hist_df.empty else 0
    st.info(f"데이터 축적 중 ({_days}일 / 최소 1일 후 첫 적중률 표시)")
else:
    st.info("다음 스크리너 실행부터 추천 이력이 기록됩니다.")

# 가중치 조정 이력
if _weights_path.exists():
    with open(_weights_path, encoding="utf-8") as _wf:
        _w_data = json.load(_wf)
    _current = _w_data.get("current_weights", {})
    _baseline = _w_data.get("baseline_weights", {})
    if _current.get("category_weights"):
        st.caption(f"현재 최적화 가중치 (적용일: {_current.get('effective_date', '-')})")
        _w_rows = []
        _cat_kr = {"risk": "리스크", "quality": "퀄리티", "value": "밸류",
                    "momentum": "모멘텀", "growth": "성장"}
        _base_cat = _baseline.get("category_weights", {})
        for k, v in _current["category_weights"].items():
            _w_rows.append({
                "카테고리": _cat_kr.get(k, k),
                "Baseline": f"{_base_cat.get(k, 0):.0%}",
                "현재": f"{v:.0%}",
                "변동": f"{(v - _base_cat.get(k, 0)) * 100:+.1f}%p",
            })
        st.dataframe(
            pd.DataFrame(_w_rows).set_index("카테고리"),
            use_container_width=True,
        )

