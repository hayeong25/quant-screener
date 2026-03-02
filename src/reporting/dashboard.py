"""Streamlit 대시보드 — 스크리닝 결과를 시각적으로 분석한다.

실행: streamlit run src/reporting/dashboard.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import datetime
import json
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import yaml

logger = logging.getLogger(__name__)

# 타이밍 점수 → 정렬 우선순위 (낮을수록 먼저)
_TIMING_SORT_ORDER = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}

# 프로젝트 루트
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.scoring.timing import compute_timing_score, compute_target_price, classify_buy_style
from src.scoring.holdings import (
    upside_label as _upside_label_fn,
    recommend_qty as _recommend_qty_fn,
    assess_holding,
)
from src.scoring.etf_scoring import compute_etf_score, compute_etf_qty, compute_kr_etf_div_beta


@st.cache_data(ttl=3600)
def load_korean_names() -> dict[str, str]:
    """config/korean_names.yaml에서 한글 기업명 매핑을 로드한다."""
    path = ROOT / "config" / "korean_names.yaml"
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("korean_names.yaml 파싱 실패: %s", e)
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

    try:
        screening = pd.read_csv(output / f"screening_{tag}.csv", index_col=0, encoding="utf-8-sig")
        factors = pd.read_csv(output / f"factors_{tag}.csv", index_col=0, encoding="utf-8-sig")
        portfolio = pd.read_csv(output / f"portfolio_{tag}.csv", index_col=0, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        st.error(f"스크리닝 결과 로드 실패: {e}. 파이프라인을 다시 실행하세요.")
        st.stop()

    return screening, factors, portfolio


@st.cache_data(ttl=300)
def load_meta(market: str = "US") -> dict:
    """파이프라인 메타 정보를 로드한다."""
    output = ROOT / "output"
    meta_path = output / f"meta_{market}.json"
    if not meta_path.exists() and market == "US":
        meta_path = output / "meta.json"  # 기존 형식 fallback
    if meta_path.exists():
        try:
            with open(meta_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("메타 파일 손상: %s", e)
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
        try:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            key = "holdings_kr" if market == "KR" else "holdings"
            return data.get(key, [])
        except Exception as e:
            logger.warning("my_holdings.yaml 파싱 오류: %s", e)
    return []


def get_my_holdings(market: str = "US") -> list[dict]:
    """보유 종목 로드 (파일 변경 시 캐시 자동 갱신)."""
    path = ROOT / "config" / "my_holdings.yaml"
    mtime = path.stat().st_mtime if path.exists() else 0
    return load_my_holdings(_file_mtime=mtime, market=market)


def _load_fx_config() -> dict:
    """my_holdings.yaml에서 환율/시세 설정을 로드한다."""
    path = ROOT / "config" / "my_holdings.yaml"
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return {k: data[k] for k in ("fx_source", "fx_manual", "price_source") if k in data}
        except Exception:
            pass
    return {}


def _fetch_naver_fx() -> float | None:
    """네이버 금융에서 USD/KRW 매매기준율을 스크래핑한다.

    Returns:
        매매기준율 (float) 또는 실패 시 None.
    """
    import ssl
    import urllib.request
    import re

    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        url = "https://finance.naver.com/marketindex/"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=8, context=ctx)
        html = resp.read().decode("euc-kr", errors="replace")
        values = re.findall(r'<span class="value">([0-9,]+\.[0-9]+)</span>', html)
        if values:
            return float(values[0].replace(",", ""))  # 첫 번째 = USD/KRW
    except Exception as e:
        logger.debug("네이버 매매기준율 조회 실패: %s", e)
    return None


def _naver_reuters_code(ticker: str) -> str:
    """yfinance 티커를 네이버 증권 reutersCode로 변환한다.

    NASDAQ 종목은 .O, NYSE는 접미사 없음, AMEX는 .A.
    자동 탐색: 접미사 없이 먼저 시도, 실패 시 .O → .A 순서.
    """
    return ticker  # 기본값; _fetch_naver_stock_prices에서 자동 탐색


@st.cache_data(ttl=60)
def _fetch_naver_stock_prices(tickers: tuple[str, ...]) -> dict[str, float]:
    """네이버 증권 해외주식 API에서 최신 시세를 조회한다.

    토스증권과 동일한 데이터 벤더(연합인포맥스)를 사용하므로
    한국 증권사 가격과 가장 근접한 시세를 제공한다.

    Returns:
        {ticker: 최신가(USD)} dict.
    """
    import ssl
    import urllib.request
    import json as _json

    result: dict[str, float] = {}
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    headers = {
        "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36",
        "Referer": "https://m.stock.naver.com/",
    }

    for tk in tickers:
        # reutersCode 자동 탐색: 접미사 없음(NYSE) → .O(NASDAQ) → .A(AMEX)
        for suffix in ("", ".O", ".A"):
            code = tk + suffix
            url = f"https://api.stock.naver.com/stock/{code}/basic"
            try:
                req = urllib.request.Request(url, headers=headers)
                resp = urllib.request.urlopen(req, timeout=5, context=ctx)
                data = _json.loads(resp.read().decode("utf-8"))
                price_str = data.get("closePrice")
                if price_str is not None:
                    # 네이버 API는 천단위 콤마 포함 문자열 반환 가능
                    price = float(str(price_str).replace(",", ""))
                    if price > 0:
                        result[tk] = price
                        break
            except Exception:
                continue

    if result:
        logger.info("네이버 시세 조회 완료: %d/%d종목", len(result), len(tickers))
    else:
        logger.warning("네이버 시세 조회 실패: 0/%d종목", len(tickers))
    return result


@st.cache_data(ttl=3600)  # 매수가는 변하지 않으므로 1시간 캐시
def _load_buy_prices(tickers: tuple[str, ...], holdings: list[dict]) -> dict[str, float]:
    """종목별 USD 평균매수단가를 결정한다.

    우선순위:
      1. buy_usd (YAML에 직접 입력한 증권사 평균매수가)
      2. cost_krw / (shares × 매수일_환율) (매수일 환율 역산)
      3. yfinance 매수일 종가 (폴백)

    Returns:
        {ticker: USD 평균매수단가} dict.
    """
    import yfinance as yf
    from datetime import datetime, timedelta

    result: dict[str, float] = {}

    # 매수일 환율 일괄 조회
    _buy_dates = {h.get("buy_date") for h in holdings if h.get("buy_date")}
    _buy_fx: dict[str, float] = {}
    for bd in _buy_dates:
        if not bd:
            continue
        try:
            d = datetime.strptime(bd, "%Y-%m-%d")
            s = (d - timedelta(days=5)).strftime("%Y-%m-%d")
            e = (d + timedelta(days=5)).strftime("%Y-%m-%d")
            fxh = yf.download("KRW=X", start=s, end=e, progress=False, timeout=10)["Close"]
            if len(fxh) > 0:
                # 매수일 이전 가장 가까운 환율
                for i in range(len(fxh) - 1, -1, -1):
                    if fxh.index[i].strftime("%Y-%m-%d") <= bd:
                        _buy_fx[bd] = float(fxh.values.flat[i])
                        break
                if bd not in _buy_fx:
                    _buy_fx[bd] = float(fxh.values.flat[0])
        except Exception:
            pass

    for h in holdings:
        tk = h.get("ticker", "")
        if not tk:
            continue

        # 1순위: buy_usd (증권사 평균매수가 직접 입력)
        buy_usd = h.get("buy_usd")
        if buy_usd is not None:
            result[tk] = float(buy_usd)
            continue

        # 2순위: cost_krw / (shares × 매수일 환율) — 역산
        buy_date = h.get("buy_date")
        shares = h.get("shares", 0)
        cost = h.get("cost_krw", 0)
        if buy_date and buy_date in _buy_fx and shares > 0 and cost > 0:
            result[tk] = cost / (shares * _buy_fx[buy_date])
            continue

        # 3순위: yfinance 매수일 종가 (폴백)
        if buy_date:
            try:
                bd = datetime.strptime(buy_date, "%Y-%m-%d")
                ed = bd + timedelta(days=7)
                hist = yf.download(
                    tk, start=buy_date, end=ed.strftime("%Y-%m-%d"),
                    progress=False, timeout=10,
                )["Close"]
                if len(hist) > 0:
                    result[tk] = float(hist.values.flat[0])
            except Exception:
                pass
    return result


@st.cache_data(ttl=60)  # 1분마다 가격 갱신
def load_prices_and_fx(tickers: tuple[str, ...], market: str = "US") -> tuple[pd.DataFrame, float, dict]:
    """종목들의 최근 3개월 가격과 환율, 최신 시세를 가져온다.

    Note: tickers는 tuple로 받아야 st.cache_data가 정상 작동한다.

    Returns:
        (3개월 일봉 DataFrame, 환율, {ticker: 최신가} dict)
    """
    import yfinance as yf

    # 한국 시장: 환율 불필요 (원화 직접 표시)
    if market == "KR":
        fx_rate = 1.0
    else:
        fx_rate = 1450.0  # USD/KRW 기본값
        _fx_cfg = _load_fx_config()
        _fx_src = _fx_cfg.get("fx_source", "naver")
        if _fx_src == "manual":
            _manual = _fx_cfg.get("fx_manual")
            if _manual is not None:
                fx_rate = float(_manual)
            else:
                logger.warning("fx_source=manual이지만 fx_manual 미설정, naver 폴백")
                _fx_src = "naver"  # fallback
        if _fx_src == "naver":
            # 1순위: 네이버 금융 매매기준율 (증권사 동일 소스)
            _naver = _fetch_naver_fx()
            if _naver is not None:
                fx_rate = _naver
            else:
                # 2순위: yfinance 전일종가 (매매기준율 근사)
                try:
                    fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
                    if len(fx_data) >= 2:
                        fx_rate = float(fx_data.values.flat[-2])
                    elif len(fx_data) > 0:
                        fx_rate = float(fx_data.values.flat[-1])
                except Exception as e:
                    logger.warning("환율 조회 모두 실패, 기본값 1450 사용: %s", e)
        elif _fx_src == "spot":
            try:
                fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
                if len(fx_data) > 0:
                    fx_rate = float(fx_data.values.flat[-1])
            except Exception as e:
                logger.warning("환율(KRW=X) 조회 실패, 기본값 1450 사용: %s", e)
        elif _fx_src == "prev_close":
            try:
                fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
                if len(fx_data) >= 2:
                    fx_rate = float(fx_data.values.flat[-2])
                elif len(fx_data) > 0:
                    fx_rate = float(fx_data.values.flat[-1])
            except Exception as e:
                logger.warning("환율(KRW=X) 조회 실패, 기본값 1450 사용: %s", e)

    # 주가 데이터 (3개월) — timeout 설정
    prices = pd.DataFrame()
    try:
        prices = yf.download(
            list(tickers), period="3mo", auto_adjust=True,
            progress=False, timeout=15, threads=True,
        )["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=list(tickers)[0])
    except Exception as e:
        logger.warning("3개월 주가 다운로드 실패: %s", e)

    # 시세 데이터 소스 설정
    _price_src = _load_fx_config().get("price_source", "yfinance") if market == "US" else "yfinance"

    # 최신 시세
    latest_prices: dict[str, float] = {}

    if _price_src in ("naver", "naver_yf") and market == "US":
        # 네이버 증권 API (한국 증권사와 동일 데이터 벤더)
        latest_prices = _fetch_naver_stock_prices(tickers)

    if _price_src == "naver" and not latest_prices:
        # naver 전용 모드에서 실패 시 yfinance 폴백
        _price_src = "yfinance"

    # yfinance 또는 네이버 미조회 종목 보충
    _yf_missing = [tk for tk in tickers if tk not in latest_prices]
    if _price_src in ("yfinance", "naver_yf") and _yf_missing:
        # yf.Ticker().info에서 프리마켓/애프터아워 가격 시도
        try:
            for tk in _yf_missing:
                t = yf.Ticker(tk)
                info = t.info or {}
                pre = info.get("preMarketPrice")
                post = info.get("postMarketPrice")
                regular = info.get("regularMarketPrice")
                if pre is not None:
                    latest_prices[tk] = float(pre)
                elif post is not None:
                    latest_prices[tk] = float(post)
                elif regular is not None:
                    latest_prices[tk] = float(regular)
        except Exception as e:
            logger.debug("Ticker.info 시세 조회 실패: %s", e)

        # 여전히 누락된 종목은 1분봉으로 보충
        _still_missing = [tk for tk in tickers if tk not in latest_prices]
        if _still_missing:
            try:
                intraday = yf.download(
                    _still_missing if len(_still_missing) > 1 else _still_missing,
                    period="1d", interval="1m",
                    auto_adjust=True, progress=False, timeout=15, threads=True,
                )["Close"]
                if isinstance(intraday, pd.Series):
                    intraday = intraday.to_frame(_still_missing[0])
                if not intraday.empty:
                    for tk in _still_missing:
                        if tk in intraday.columns:
                            ts = intraday[tk].dropna()
                            if len(ts) > 0:
                                latest_prices[tk] = float(ts.iloc[-1])
            except Exception as e:
                logger.debug("장중 시세 조회 실패 (비장중 시간대일 수 있음): %s", e)

    return prices, fx_rate, latest_prices


@st.cache_data(ttl=60)
def load_holding_fundamentals(tickers: tuple[str, ...]) -> dict[str, dict]:
    """보유 종목 펀더멘탈을 yfinance에서 직접 로드한다.

    TOP 30 스크리닝과 독립적으로 각 종목의 재무 데이터를 수집.
    """
    import yfinance as yf

    result: dict[str, dict] = {}
    for tk in tickers:
        try:
            result[tk] = yf.Ticker(tk).info or {}
        except Exception as e:
            logger.debug("보유종목 %s 정보 조회 실패: %s", tk, e)
            result[tk] = {}
    return result


@st.cache_data(ttl=60)  # 1분마다 가격 갱신
def load_dividend_etfs() -> pd.DataFrame:
    """배당 ETF 데이터를 수집하여 안정성 + 배당 수익률 기준으로 순위를 매긴다."""
    import yfinance as yf

    # 주요 배당 ETF 목록 (config 파일에서 로드)
    etf_cfg_path = ROOT / "config" / "us_dividend_etfs.yaml"
    if not etf_cfg_path.exists():
        logger.warning("config/us_dividend_etfs.yaml 없음")
        return pd.DataFrame()
    with open(etf_cfg_path, encoding="utf-8") as f:
        _etf_cfg = yaml.safe_load(f) or {}
    etf_list = {e["ticker"]: e.get("name", e["ticker"]) for e in _etf_cfg.get("etfs", []) if "ticker" in e}

    tickers = list(etf_list.keys())

    # 3개월 가격 데이터
    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False, timeout=15)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
    except Exception as e:
        logger.debug("US ETF 3개월 가격 다운로드 실패: %s", e)
        return pd.DataFrame()

    # 최신 시세 (1분봉)
    _etf_latest: dict[str, float] = {}
    try:
        _intra = yf.download(tickers, period="1d", interval="1m",
                             auto_adjust=True, progress=False, timeout=15, threads=True)["Close"]
        if isinstance(_intra, pd.Series):
            _intra = _intra.to_frame(tickers[0])
        if not _intra.empty:
            for _tk in tickers:
                if _tk in _intra.columns:
                    _ts = _intra[_tk].dropna()
                    if len(_ts) > 0:
                        _etf_latest[_tk] = float(_ts.iloc[-1])
    except Exception as e:
        logger.debug("US ETF 장중 가격 조회 실패: %s", e)

    # 환율
    fx_rate = 1450.0
    try:
        fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
        if len(fx_data) > 0:
            fx_rate = float(fx_data.values.flat[-1])
    except Exception as e:
        logger.debug("환율 조회 실패, 기본값 1450 사용: %s", e)

    rows = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        try:
            info = yf.Ticker(tk).info or {}
        except Exception as e:
            logger.debug("US ETF %s info 조회 실패: %s", tk, e)
            continue

        _dy = info.get("yield")
        div_yield = _dy if _dy is not None else (info.get("dividendYield") or 0)
        _b3 = info.get("beta3Year")
        _b1 = info.get("beta")
        beta = _b3 if _b3 is not None else (_b1 if _b1 is not None else None)

        current = _etf_latest.get(tk, float(ts.iloc[-1]))
        current_krw = int(round(current * fx_rate))

        # 변동성 (3개월 일간 수익률 기준 연율화)
        daily_ret = ts.pct_change(fill_method=None).dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0

        # 3개월 수익률
        _base_price = float(ts.iloc[0])
        ret_3m = (current / _base_price - 1) * 100 if abs(_base_price) > 1e-10 else 0.0

        # 매수 타이밍 (공유 모듈)
        timing, timing_score, _rsi, _ma20_dist = compute_timing_score(ts)
        target_price = compute_target_price(ts, timing_score, fx_rate)

        # 종합 점수 (공유 모듈)
        score = compute_etf_score(div_yield, vol, ret_3m, beta)

        # 1주/1개월 평균
        avg_1w = int(round(ts.iloc[-5:].mean() * fx_rate)) if len(ts) >= 5 else None
        avg_1m = int(round(ts.iloc[-21:].mean() * fx_rate)) if len(ts) >= 21 else None
        avg_3m_val = int(round(ts.iloc[-63:].mean() * fx_rate)) if len(ts) >= 63 else None

        # 추천 수량 (공유 모듈)
        rec_qty = compute_etf_qty(score, timing_score)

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
            "3개월 평균(원)": f"₩{avg_3m_val:,}" if avg_3m_val else "-",
            "_score": score,
            "_fx": fx_rate,
            "_timing_order": _TIMING_SORT_ORDER.get(timing_score, 5),
            "_div_yield_raw": div_yield,
        })

    if not rows:
        return pd.DataFrame()

    # 매수 타이밍 좋은 순 → 종합점수 높은 순
    df = pd.DataFrame(rows).sort_values(
        ["_timing_order", "_score"], ascending=[True, False]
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

    try:
        with open(etf_path, encoding="utf-8") as f:
            etf_cfg = yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("korean_etfs.yaml 파싱 실패: %s", e)
        return pd.DataFrame()

    etf_list = {e["ticker"]: e.get("name", e["ticker"]) for e in etf_cfg.get("etfs", []) if "ticker" in e}
    tickers = list(etf_list.keys())

    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False, timeout=15)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
    except Exception as e:
        logger.debug("KR ETF 3개월 가격 다운로드 실패: %s", e)
        return pd.DataFrame()

    # 최신 시세 (1분봉)
    _kr_etf_latest: dict[str, float] = {}
    try:
        _intra = yf.download(tickers, period="1d", interval="1m",
                             auto_adjust=True, progress=False, timeout=15, threads=True)["Close"]
        if isinstance(_intra, pd.Series):
            _intra = _intra.to_frame(tickers[0])
        if not _intra.empty:
            for _tk in tickers:
                if _tk in _intra.columns:
                    _ts = _intra[_tk].dropna()
                    if len(_ts) > 0:
                        _kr_etf_latest[_tk] = float(_ts.iloc[-1])
    except Exception as e:
        logger.debug("KR ETF 장중 가격 조회 실패: %s", e)

    # 배당금 이력 + 베타 수집 (공유 모듈 위임)
    div_yield_map, beta_map = compute_kr_etf_div_beta(tickers, prices, _kr_etf_latest)

    rows = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        div_yield = div_yield_map.get(tk, 0)
        beta = beta_map.get(tk, None)

        current = _kr_etf_latest.get(tk, float(ts.iloc[-1]))
        current_krw = int(round(current))  # 원화 직접

        daily_ret = ts.pct_change(fill_method=None).dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0
        _base_price_kr = float(ts.iloc[0])
        ret_3m = (current / _base_price_kr - 1) * 100 if abs(_base_price_kr) > 1e-10 else 0.0

        # 매수 타이밍 (공유 모듈)
        timing, timing_score, _rsi, _ma20_dist = compute_timing_score(ts)
        target_price = compute_target_price(ts, timing_score, 1.0)

        # 종합 점수 (공유 모듈 — 이진 베타 통일)
        score = compute_etf_score(div_yield, vol, ret_3m, beta)

        avg_1w = int(round(ts.iloc[-5:].mean())) if len(ts) >= 5 else None
        avg_1m = int(round(ts.iloc[-21:].mean())) if len(ts) >= 21 else None
        avg_3m_val = int(round(ts.iloc[-63:].mean())) if len(ts) >= 63 else None

        # 추천 수량 (공유 모듈)
        rec_qty = compute_etf_qty(score, timing_score)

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
            "3개월 평균(원)": f"₩{avg_3m_val:,}" if avg_3m_val else "-",
            "_score": score,
            "_timing_order": _TIMING_SORT_ORDER.get(timing_score, 5),
            "_div_yield_raw": div_yield,
        })

    if not rows:
        return pd.DataFrame()

    # 매수 타이밍 좋은 순 → 종합점수 높은 순
    df = pd.DataFrame(rows).sort_values(
        ["_timing_order", "_score"], ascending=[True, False]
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
    try:
        import exchange_calendars as ecals
        cal = ecals.get_calendar(calendar_name)
        now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
        return cal.is_open_on_minute(now_utc)
    except Exception as e:
        logger.debug("시장 상태 확인 실패 (%s): %s", calendar_name, e)
        return False

# =========================================================================
# Overview (단일 페이지)
# =========================================================================
st.title("Quant Screener")

# 시장 선택 (URL 파라미터 연동: ?market=KR)
_qp = st.query_params
_default_market = "한국" if _qp.get("market", "US").upper() == "KR" else "미국"
_market_selection = st.radio(
    "시장 선택", ["미국", "한국"],
    index=["미국", "한국"].index(_default_market),
    horizontal=True, label_visibility="collapsed",
)
_market_code = "US" if _market_selection == "미국" else "KR"
st.query_params["market"] = _market_code
_calendar = "XNYS" if _market_code == "US" else "XKRX"

_market_open = _is_market_open(_calendar)
if _market_open:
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
if _market_code == "US":
    _market_status = "미국 장 운영 중 (가격 1분마다 갱신)" if _market_open else "미국 장 마감"
else:
    _market_status = "한국 장 운영 중 (가격 1분마다 갱신)" if _market_open else "한국 장 마감"

# 데이터 신선도 경고: 스크리닝 결과가 2일 이상 오래된 경우
_stale_warning = ""
if updated_at:
    try:
        _updated_dt = pd.Timestamp(updated_at)
        _age_hours = (pd.Timestamp.now() - _updated_dt).total_seconds() / 3600
        if _age_hours > 48:
            _stale_warning = f" | :warning: 데이터가 {_age_hours / 24:.0f}일 전 기준입니다. 파이프라인 실행이 필요합니다."
    except Exception as e:
        logger.debug("데이터 신선도 체크 실패: %s", e)

st.subheader("TOP 30")
if updated_at:
    st.caption(f"{updated_at} 기준 | {_market_status}{_stale_warning}")
else:
    st.caption(_market_status)

top30 = screening.head(30).copy()
top30_tickers = top30.index.tolist()

# 가격/환율 데이터 로드
prices_3m, fx_rate, latest_prices = load_prices_and_fx(tuple(top30_tickers), _market_code)


# 상승 가능성 / 타이밍 / 추천수량 — 공유 모듈 래퍼
def _upside_label(score):
    return _upside_label_fn(score)


rows = []
for ticker in top30_tickers:
  try:
    row_s = top30.loc[ticker]
    name_kr = name_map.get(ticker, "")
    sector_kr = sector_map.get(ticker, "")
    upside = _upside_label(row_s["composite_score"])

    # 가격 계산 (원화 환산)
    current_krw = avg_1w = avg_1m = avg_3m = None
    buy_timing = "판단 불가"
    target_krw = None
    rec_qty = "-"
    buy_style = ""
    buy_style_reason = ""
    if not prices_3m.empty and ticker in prices_3m.columns:
        ts = prices_3m[ticker].dropna()
        if len(ts) > 0:
            # 최신 시세 우선, 없으면 일봉 종가 사용
            _latest = latest_prices.get(ticker, float(ts.iloc[-1]))
            current_krw = int(round(_latest * fx_rate))
        if len(ts) >= 5:
            avg_1w = int(round(ts.iloc[-5:].mean() * fx_rate))
        if len(ts) >= 21:
            avg_1m = int(round(ts.iloc[-21:].mean() * fx_rate))
        if len(ts) >= 63:
            avg_3m = int(round(ts.iloc[-63:].mean() * fx_rate))
        buy_timing, _t_score, _, _ = compute_timing_score(ts)
        target_krw = compute_target_price(ts, _t_score, fx_rate)
        _comp_score = screening.loc[ticker, "composite_score"] if ticker in screening.index else 0
        rec_qty = _recommend_qty_fn(_comp_score, _t_score)

        # 투자 스타일 분류 (팩터 점수 전달)
        _factor_scores = {}
        for _fk in ("score_quality", "score_value", "score_momentum", "score_growth", "score_risk"):
            if ticker in screening.index and _fk in screening.columns:
                _fv = screening.loc[ticker, _fk]
                if pd.notna(_fv):  # NaN 전파 방지 (telegram.py와 동일 패턴)
                    _factor_scores[_fk] = float(_fv)
        buy_style, buy_style_reason = classify_buy_style(ts, _factor_scores)

    row_dict = {
        "기업명": name_kr,
        "상승 가능성": upside,
        "투자 스타일": buy_style if buy_style and buy_style != "판단 불가" else "-",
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
  except Exception as _row_err:
    logger.warning("종목 %s 처리 오류: %s", ticker, _row_err)
    continue

display_df = pd.DataFrame(rows)

if display_df.empty or "상승 가능성" not in display_df.columns:
    st.info("표시할 추천 종목이 없습니다.")
else:
    # '낮음', '매우 낮음' 제외 — 상승 가능성 높은 종목만 표시
    display_df = display_df[~display_df["상승 가능성"].isin(["낮음", "매우 낮음"])]

    if display_df.empty:
        st.info("상승 가능성이 '보통' 이상인 종목이 없습니다.")
    else:
        # KR 시장: 분야 컬럼 제거
        if _market_code == "KR" and "분야" in display_df.columns:
            display_df = display_df.drop(columns=["분야"])

        # 상승 가능성 높은 순 → 매수 타이밍 좋은 순 정렬
        _upside_order = {"매우 높음": 0, "높음": 1, "보통": 2}
        _timing_order = {"지금 매수": 0, "매수 괜찮음": 1, "중립": 2, "조금 대기": 3, "대기 권장": 4, "판단 불가": 5}
        display_df["_s1"] = display_df["상승 가능성"].map(_upside_order).fillna(9)
        display_df["_s2"] = display_df["매수 타이밍"].map(_timing_order).fillna(9)
        display_df = display_df.sort_values(["_s1", "_s2"]).drop(columns=["_s1", "_s2"])

        # 행 수에 맞게 테이블 높이 조정 (빈 공간 제거)
        _row_height = 35
        _header_height = 38
        _table_height = min(700, _header_height + len(display_df) * _row_height + 2)
        st.dataframe(display_df, width="stretch", height=_table_height, hide_index=True)
        st.markdown(
            """<small>
<b>상승 가능성</b> — 장기 전망 (팩터 점수 + 추세 품질 + 시장 전망 종합). 향후 수개월~1년 관점의 상승 여력.<br>
<b>투자 스타일</b> — <b>단타</b>: 고변동성·기술적 반등, 단기 수익 후 정리 | <b>스윙(1~4주)</b>: 중기 모멘텀 | <b>장기보유</b>: 펀더멘탈 우수, 장기 성장 기대.<br>
<b>매수 타이밍</b> — 단기 기술적 진입 시점 (RSI·이동평균·최근 추세 기반). '대기'는 단기 과열이니 며칠~몇 주 눌림목을 기다리라는 의미.
<br><b>매수 목표가(원)</b> — 타이밍이 '중립/대기'인 경우, 20일 이동평균선 기반 추천 매수가 (중립: 20MA, 조금 대기: 20MA×0.98, 대기 권장: 20MA×0.95).
<br>예) 상승 가능성 '높음' + 투자 스타일 '장기보유' + 매수 타이밍 '지금 매수' = <i>"펀더멘탈이 좋고 지금이 좋은 진입점, 장기 보유 추천"</i>
</small>""",
            unsafe_allow_html=True,
        )

st.markdown("---")

# ── 배당 ETF ──
st.subheader("배당 ETF")

div_etf_df = load_korean_dividend_etfs() if _market_code == "KR" else load_dividend_etfs()
if not div_etf_df.empty:
    st.dataframe(div_etf_df.reset_index(), width="stretch", height=550, hide_index=True)
    st.markdown(
        """<small>
<b>배당수익률</b> — 최근 12개월 기준 연간 배당금 / 현재가. 높을수록 배당 수입이 큼.<br>
<b>매수 타이밍</b> — RSI·이동평균 기반 단기 진입 시점. 개별 주식과 동일한 기준.<br>
<b>순위 기준</b> — 매수 타이밍이 좋고, 배당수익률 높고, 변동성 낮고, 3개월 수익률 양호한 ETF가 상위.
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

    holding_tickers = [h.get("ticker", "") for h in my_holdings if h.get("ticker")]
    hold_prices, hold_fx, hold_latest = load_prices_and_fx(tuple(holding_tickers), market=_market_code)
    fund_data = load_holding_fundamentals(tuple(holding_tickers))

    # 매도 설정 로드 (손절 기준 연동)
    _hold_sell_cfg = {}
    try:
        _hsc_path = ROOT / "config" / "settings.yaml"
        if _hsc_path.exists():
            with open(_hsc_path, encoding="utf-8") as _hscf:
                _hold_sell_cfg = (yaml.safe_load(_hscf) or {}).get("sell_signals", {})
    except Exception:
        pass
    _hold_stop_loss = _hold_sell_cfg.get("stop_loss_pct", -10.0)

    # 보유 종목 평가 — 공유 모듈 사용
    def _holding_assess(ts, pnl_pct, fund_info):
        return assess_holding(ts, pnl_pct, fund_info, stop_loss_pct=_hold_stop_loss)

    # 매수일 주가 로드 (증권사식 손익 계산용)
    buy_prices = _load_buy_prices(tuple(holding_tickers), my_holdings)

    hold_rows = []
    total_cost = 0
    total_value = 0
    total_stock_pnl = 0  # 증권사식: 주가 손익 합계

    for h in my_holdings:
        tk = h.get("ticker", "")
        if not tk:
            continue
        try:
            nm = h.get("name", tk)
            shares = h.get("shares", 0)
            cost = h.get("cost_krw", h.get("cost", 0))
            total_cost += cost

            current_krw = avg_1w = None
            current_val = 0
            stop_loss = "판단 불가"
            add_buy = "판단 불가"
            rec_qty = "-"
            _h_latest = 0.0

            if not hold_prices.empty and tk in hold_prices.columns:
                ts = hold_prices[tk].dropna()
                if len(ts) > 0:
                    _h_latest = hold_latest.get(tk, float(ts.iloc[-1]))
                    current_krw = int(round(_h_latest * hold_fx))
                    current_val = int(round(_h_latest * hold_fx * shares))
                if len(ts) >= 5:
                    avg_1w = int(round(ts.iloc[-5:].mean() * hold_fx))

                if len(ts) > 0:
                    pnl_pct_raw = ((current_val - cost) / cost * 100) if cost > 0 else 0
                    try:
                        add_buy, stop_loss, rec_qty = _holding_assess(ts, pnl_pct_raw, fund_data.get(tk, {}))
                    except Exception as e:
                        logger.warning("보유종목 %s 평가 실패: %s", tk, type(e).__name__)

            total_value += current_val

            # 증권사식 주가 손익: (현재가 - 매수가) × 수량 × 현재환율
            _buy_p = buy_prices.get(tk)
            if _buy_p is not None and _h_latest > 0:
                _stock_pnl = (_h_latest - _buy_p) * shares * hold_fx
                total_stock_pnl += _stock_pnl
            else:
                # 매수가 없으면 우리 방식으로 대체
                total_stock_pnl += current_val - cost

            if current_val > 0 and cost > 0:
                pnl = current_val - cost
                pnl_pct = pnl / cost * 100
            else:
                pnl = 0
                pnl_pct = 0

            hold_rows.append({
                "기업명": nm,
                "추가 매수 추천": add_buy,
                "추천 수량": rec_qty,
                "손절 판단": stop_loss,
                "보유수량": f"{shares:.2f}" if shares != int(shares) else str(int(shares)),
                "투자원금(원)": f"₩{cost:,}",
                "현재가치(원)": f"₩{current_val:,}" if current_val else "-",
                "수익률": f"{pnl_pct:+.1f}%" if current_val else "-",
                "현재가(원)": f"₩{current_krw:,}" if current_krw else "-",
                "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
            })
        except Exception as _h_err:
            logger.warning("보유종목 %s 처리 오류: %s", tk, _h_err)

    hold_df = pd.DataFrame(hold_rows)
    if hold_df.empty:
        st.info("보유 종목 가격 데이터를 불러오지 못했습니다.")
    else:
        # 추가 매수 추천 기준 정렬
        _buy_order = {
            "적극 추가 매수": 0,
            "추가 매수 괜찮음": 1,
            "중립": 2,
            "추가 매수 보류": 3,
            "추가 매수 비추": 4,
            "판단 불가": 5,
        }
        _qty_order = {"5주": 0, "3주": 1, "2주": 2, "1주": 3, "-": 4}
        hold_df["_s1"] = hold_df["추가 매수 추천"].map(_buy_order).fillna(9)
        hold_df["_s2"] = hold_df["추천 수량"].map(_qty_order).fillna(9)
        hold_df = hold_df.sort_values(["_s1", "_s2"]).drop(columns=["_s1", "_s2"])

        # 요약 메트릭
        total_pnl = total_value - total_cost
        total_pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0
        # 증권사식 손익 퍼센트 (총 투자원금 대비)
        _stock_pnl_pct = (total_stock_pnl / total_cost * 100) if total_cost > 0 else 0

        _fx_cfg = _load_fx_config()
        _fx_label = {"naver": "매매기준율", "prev_close": "전일종가", "spot": "스팟", "manual": "수동"}.get(
            _fx_cfg.get("fx_source", "naver"), "매매기준율"
        )

        col_h1, col_h2, col_h3, col_h4 = st.columns(4)
        with col_h1:
            st.metric("총 투자원금", f"₩{total_cost:,}")
        with col_h2:
            st.metric("현재 평가금액", f"₩{total_value:,}")
        with col_h3:
            st.metric(
                "주가 손익 (증권사)",
                f"₩{int(total_stock_pnl):,}",
                f"{_stock_pnl_pct:+.1f}%",
            )
        with col_h4:
            st.metric(
                "환차익 포함 손익",
                f"₩{total_pnl:,}",
                f"{total_pnl_pct:+.1f}%",
            )
        # 부가 정보
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        with col_s1:
            st.metric("보유 종목 수", f"{len(my_holdings)}종목")
        with col_s2:
            if _market_code != "KR":
                _fx_diff = int(total_pnl - total_stock_pnl)
                st.metric("환차 손익", f"₩{_fx_diff:,}")
        with col_s3:
            if _market_code != "KR":
                st.metric("적용 환율", f"₩{hold_fx:,.1f}", _fx_label)
        with col_s4:
            if _market_code != "KR":
                _ps = _load_fx_config().get("price_source", "yfinance")
                _ps_label = {"yfinance": "Yahoo Finance", "naver": "네이버 증권", "naver_yf": "네이버+YF"}.get(_ps, _ps)
                st.metric("시세 소스", _ps_label)

        st.dataframe(hold_df, width="stretch", height=500, hide_index=True)

        # ── 포트폴리오 리스크 모니터링 ──
        with st.expander("포트폴리오 리스크 분석", expanded=False):
            try:
                # 섹터 집중도 분석
                _sector_values = {}
                for _h in my_holdings:
                    _tk = _h.get("ticker", "")
                    if not _tk:
                        continue
                    _finfo = fund_data.get(_tk, {})
                    _sec = _finfo.get("sector", "Unknown")
                    if not _sec or pd.isna(_sec):
                        _sec = "Unknown"
                    _val = 0
                    if not hold_prices.empty and _tk in hold_prices.columns:
                        _ts_tmp = hold_prices[_tk].dropna()
                        if len(_ts_tmp) > 0:
                            _val = float(hold_latest.get(_tk, _ts_tmp.iloc[-1])) * hold_fx * _h.get("shares", 0)
                    _sector_values[_sec] = _sector_values.get(_sec, 0) + _val

                if total_value > 0 and _sector_values:
                    _sec_pct = {k: v / total_value * 100 for k, v in _sector_values.items() if v > 0}
                    _sec_sorted = sorted(_sec_pct.items(), key=lambda x: -x[1])

                    if not _sec_sorted:
                        st.caption("섹터 정보를 불러올 수 없습니다.")
                    else:
                        _risk_cols = st.columns(3)
                        # 최대 섹터 비중
                        _max_sec_name, _max_sec_pct = _sec_sorted[0]
                        _sec_warn = _max_sec_pct > 25
                        _risk_cols[0].metric(
                            "최대 섹터 비중",
                            f"{_max_sec_pct:.1f}%",
                            f"{_max_sec_name}",
                            delta_color="inverse" if _sec_warn else "off",
                        )
                        if _sec_warn:
                            _risk_cols[0].caption("25% 초과 — 분산 필요")

                        # 섹터 수
                        _risk_cols[1].metric("섹터 분산", f"{len(_sec_pct)}개 섹터")

                        # 종목 당 최대 비중
                        _pos_values = []
                        for _h in my_holdings:
                            _tk = _h.get("ticker", "")
                            if not _tk:
                                continue
                            _p = hold_latest.get(_tk)
                            if _p is None and not hold_prices.empty and _tk in hold_prices.columns:
                                _ts_fb = hold_prices[_tk].dropna()
                                _p = float(_ts_fb.iloc[-1]) if len(_ts_fb) > 0 else None
                            if _p is not None and _p > 0:
                                _pos_values.append(float(_p) * hold_fx * _h.get("shares", 0))
                        _max_pos = max((_pv / total_value * 100 for _pv in _pos_values), default=0)
                        _pos_warn = _max_pos > 15
                        _risk_cols[2].metric(
                            "최대 종목 비중",
                            f"{_max_pos:.1f}%",
                            delta_color="inverse" if _pos_warn else "off",
                        )

                        # 섹터 비중 바 차트
                        import altair as alt
                        _sec_chart_data = pd.DataFrame(
                            [{"섹터": k, "비중(%)": v} for k, v in _sec_sorted]
                        )
                        _chart = alt.Chart(_sec_chart_data).mark_bar().encode(
                            x=alt.X("비중(%):Q"),
                            y=alt.Y("섹터:N", sort="-x"),
                            color=alt.condition(
                                alt.datum["비중(%)"] > 25,
                                alt.value("#f44336"),
                                alt.value("#4caf50"),
                            ),
                        ).properties(height=max(len(_sec_sorted) * 30, 100))
                        st.altair_chart(_chart, width="stretch")
            except Exception as _risk_err:
                st.caption(f"리스크 분석 오류: {_risk_err}")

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


def _render_accuracy_cards(acc_data: pd.DataFrame, horizons: list[int]) -> bool:
    """적중률 카드를 렌더링한다. 데이터가 있으면 True 반환."""
    cards = []
    for h in horizons:
        hdata = acc_data[acc_data["horizon_days"] == h]
        if hdata.empty:
            continue
        pos_rate = hdata["was_positive"].mean() * 100
        if pd.isna(pos_rate):
            continue
        avg_ret_raw = hdata["return_pct"].mean()
        if pd.isna(avg_ret_raw):
            continue
        avg_ret = float(avg_ret_raw)
        _up_mask = hdata["return_pct"] > 0
        _down_mask = hdata["return_pct"] <= 0
        avg_up_raw = hdata.loc[_up_mask, "return_pct"].mean() if _up_mask.any() else 0.0
        avg_down_raw = hdata.loc[_down_mask, "return_pct"].mean() if _down_mask.any() else 0.0
        avg_up = float(avg_up_raw) if pd.notna(avg_up_raw) else 0.0
        avg_down = float(avg_down_raw) if pd.notna(avg_down_raw) else 0.0
        cards.append((h, pos_rate, avg_ret, avg_up, avg_down, len(hdata)))
    if not cards:
        return False
    cols = st.columns(len(cards))
    for col, (h, pos, avg, avg_up, avg_down, cnt) in zip(cols, cards):
        emoji = "\U0001f7e2" if pos >= 60 else "\U0001f7e1" if pos >= 45 else "\U0001f534"
        ret_color = "green" if avg >= 0 else "red"
        hit_cnt = int(round(cnt * pos / 100))
        col.markdown(
            f"<div style='text-align:center; padding:12px; "
            f"border-radius:12px; border:1px solid #333; background:#1a1a2e;'>"
            f"<div style='font-size:13px; color:#888;'>{h}일 후</div>"
            f"<div style='font-size:32px; font-weight:bold; margin:4px 0;'>{emoji} {pos:.0f}%</div>"
            f"<div style='font-size:12px; color:#888;'>({cnt}건 중 {hit_cnt}건 적중)</div>"
            f"<div style='margin-top:8px; font-size:14px; color:{ret_color};'>"
            f"평균 {avg:+.2f}%</div>"
            f"<div style='font-size:11px; color:#666; margin-top:4px;'>"
            f"상승 평균 <span style='color:#4caf50'>{avg_up:+.2f}%</span>"
            f" · 하락 평균 <span style='color:#f44336'>{avg_down:+.2f}%</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    return True


if _accuracy_path.exists():
    try:
        _acc_df = pd.read_csv(_accuracy_path, encoding="utf-8-sig", on_bad_lines="skip")
    except Exception as _ae:
        logger.warning("적중률 CSV 파싱 실패: %s", _ae)
        _acc_df = pd.DataFrame()
    _required_acc_cols = {"source", "horizon_days", "was_positive", "return_pct"}
    if not _acc_df.empty and _required_acc_cols.issubset(_acc_df.columns):
        _acc_top30 = _acc_df[_acc_df["source"] == "top30"]
        # 강력 매수: 텔레그램 알림 대상 = composite_score >= 60 (상승 가능성 높음 이상)
        _acc_strong = (
            _acc_top30[_acc_top30["composite_score"] >= 60]
            if "composite_score" in _acc_top30.columns
            else pd.DataFrame()
        )

        _n_strong = len(_acc_strong["ticker"].unique()) if not _acc_strong.empty and "ticker" in _acc_strong.columns else 0
        _n_top30 = len(_acc_top30["ticker"].unique()) if not _acc_top30.empty and "ticker" in _acc_top30.columns else 0
        _tab_strong, _tab_all = st.tabs(
            [f"강력 매수 [{_n_strong}종목]",
             f"전체 추천 (TOP 30) [{_n_top30}종목]"]
        )

        # 데이터 성숙도 경고
        _all_rec_dates = sorted(_acc_top30["rec_date"].dropna().unique()) if "rec_date" in _acc_top30.columns else []
        _n_days = len(_all_rec_dates)
        if _n_days < 30:
            st.warning(
                f"데이터 {_n_days}일 축적 (최소 30일 이상 권장). "
                "현재 적중률은 참고용이며, 데이터가 쌓일수록 신뢰도가 높아집니다."
            )
        st.caption("수익률은 거래 비용(수수료 + 세금 + 슬리피지 + 환전) 차감 후 순수익률입니다.")

        with _tab_strong:
            if _acc_strong.empty:
                st.info("강력 매수 적중률 데이터가 아직 없습니다.")
            else:
                _rec_dates = sorted(_acc_strong["rec_date"].dropna().unique()) if "rec_date" in _acc_strong.columns else []
                if _rec_dates:
                    st.caption(f"평가 기간: {_rec_dates[0]} ~ {_rec_dates[-1]} ({len(_rec_dates)}일)")
                if not _render_accuracy_cards(_acc_strong, [7, 14, 30]):
                    st.info("7일 이상 경과한 데이터가 축적되면 적중률이 표시됩니다.")
                with st.expander("단기 참고 (1~5일)", expanded=False):
                    if not _render_accuracy_cards(_acc_strong, [1, 3, 5]):
                        st.info("단기 적중률 데이터 축적 중...")

        with _tab_all:
            if _acc_top30.empty:
                st.info("적중률 데이터 축적 중...")
            else:
                _rec_dates_all = sorted(_acc_top30["rec_date"].dropna().unique()) if "rec_date" in _acc_top30.columns else []
                if _rec_dates_all:
                    st.caption(f"평가 기간: {_rec_dates_all[0]} ~ {_rec_dates_all[-1]} ({len(_rec_dates_all)}일)")
                if not _render_accuracy_cards(_acc_top30, [7, 14, 30]):
                    st.info("7일 이상 경과한 데이터가 축적되면 적중률이 표시됩니다.")
                with st.expander("단기 참고 (1~5일)", expanded=False):
                    if not _render_accuracy_cards(_acc_top30, [1, 3, 5]):
                        st.info("단기 적중률 데이터 축적 중...")
    else:
        st.info("적중률 데이터 축적 중...")
elif _history_path.exists():
    try:
        _hist_df = pd.read_csv(_history_path, encoding="utf-8-sig", on_bad_lines="skip")
        _days = _hist_df["date"].nunique() if (not _hist_df.empty and "date" in _hist_df.columns) else 0
    except Exception as e:
        logger.debug("추천 이력 CSV 파싱 실패: %s", e)
        _days = 0
    st.info(f"데이터 축적 중 ({_days}일 / 최소 1일 후 첫 적중률 표시)")
else:
    st.info("다음 스크리너 실행부터 추천 이력이 기록됩니다.")

# 가중치 조정 이력
if _weights_path.exists():
    try:
        with open(_weights_path, encoding="utf-8") as _wf:
            _w_data = json.load(_wf)
    except (json.JSONDecodeError, OSError) as _we:
        logger.warning("가중치 파일 손상: %s", _we)
        _w_data = {}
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
            width="stretch",
        )

# ── 매도 시그널 (보유 종목) ──
if my_holdings:
    st.markdown("---")
    st.subheader("매도 시그널")
    try:
        from src.scoring.sell_signals import compute_sell_signals, sell_urgency_label
        # settings.yaml에서 매도 시그널 설정 로드
        _sell_cfg = None
        try:
            _sell_cfg_path = ROOT / "config" / "settings.yaml"
            if _sell_cfg_path.exists():
                with open(_sell_cfg_path, encoding="utf-8") as _scf:
                    _sell_cfg = (yaml.safe_load(_scf) or {}).get("sell_signals")
        except Exception as e:
            logger.debug("매도 시그널 설정 로드 실패: %s", e)
        # 매도 시그널용 FX: 이미 로드된 hold_fx 사용
        _sell_fx = hold_fx
        _sell_rows = []
        for h in my_holdings:
            _tk = h.get("ticker", "")
            if not _tk:
                continue
            try:
                # 이미 로드된 hold_prices 재사용 (중복 다운로드 방지 + 가격 일관성 보장)
                if not hold_prices.empty and _tk in hold_prices.columns:
                    _sell_ts = hold_prices[_tk].dropna()
                else:
                    import yfinance as _yf_sell
                    _sell_ts = _yf_sell.download(_tk, period="1y", auto_adjust=True, progress=False, timeout=30)["Close"]
                    if isinstance(_sell_ts, pd.DataFrame):
                        _sell_ts = _sell_ts.iloc[:, 0]
                    _sell_ts = _sell_ts.dropna()
                if len(_sell_ts) < 5:
                    _kr_name = get_korean_name(_tk, h.get("name", _tk))
                    _sell_rows.append({
                        "종목": _kr_name,
                        "매도 판단": "-",
                        "긴급도": "분석 불가",
                        "수익률": "-",
                        "예상 반등": "-",
                        "사유": "가격 데이터 부족",
                    })
                    continue
                _cur_price = hold_latest.get(_tk, float(_sell_ts.iloc[-1]))
                # 매수가: buy_usd 우선, 없으면 cost_krw/shares/fx 역산
                _buy_usd = h.get("buy_usd")
                if _buy_usd is not None:
                    _cost_per_unit = float(_buy_usd)
                else:
                    _shares = h.get("shares", 1)
                    _cost_per = h.get("cost_krw", 0) / _shares if _shares > 0 else 0
                    if _market_code == "KR":
                        _cost_per_unit = _cost_per
                    else:
                        _cost_per_unit = _cost_per / _sell_fx if _sell_fx > 1 else _cost_per
                # 보유 일수 계산 (buy_date 있으면 사용)
                _hold_days = 0
                if h.get("buy_date"):
                    try:
                        _buy_dt = pd.Timestamp(h["buy_date"])
                        _hold_days = (pd.Timestamp.now() - _buy_dt).days
                    except Exception as e:
                        logger.debug("보유일 계산 실패 (%s): %s", h.get("ticker"), e)
                _sig = compute_sell_signals(_sell_ts, _cost_per_unit, hold_days=_hold_days, config=_sell_cfg)
                _kr_name = get_korean_name(_tk, h.get("name", _tk))
                _pnl = (_cur_price / _cost_per_unit - 1) * 100 if _cost_per_unit > 0 else 0
                _sell_rows.append({
                    "종목": _kr_name,
                    "매도 판단": _sig.action,
                    "긴급도": sell_urgency_label(_sig.urgency),
                    "수익률": f"{_pnl:+.1f}%",
                    "예상 반등": _sig.rebound_date if _sig.rebound_date else "-",
                    "사유": " / ".join(_sig.reasons[:3]),
                })
            except Exception as _sell_err:
                _kr_name = get_korean_name(_tk, h.get("name", _tk))
                _sell_rows.append({
                    "종목": _kr_name,
                    "매도 판단": "-",
                    "긴급도": "분석 불가",
                    "수익률": "-",
                    "예상 반등": "-",
                    "사유": f"데이터 로드 오류",
                })
                logger.warning("매도 시그널 분석 실패 (%s): %s", _tk, _sell_err)
        if _sell_rows:
            _sell_df = pd.DataFrame(_sell_rows)
            st.dataframe(_sell_df, width="stretch", hide_index=True)
        else:
            st.info("매도 시그널 없음")
    except Exception as _sell_module_err:
        logger.debug("매도 시그널 모듈 오류: %s", _sell_module_err)
        st.info("매도 시그널 모듈 로드 실패")

# ── 백테스트 결과 ──
_bt_metrics_path = ROOT / "output" / "backtest"
# 시장별 백테스트 파일 필터링: metrics_{market}_*.json 우선, 없으면 기존 형식 fallback (US만)
_bt_files = sorted(_bt_metrics_path.glob(f"metrics_{_market_code}_*.json"), reverse=True) if _bt_metrics_path.exists() else []
if not _bt_files and _market_code == "US" and _bt_metrics_path.exists():
    _bt_files = sorted(
        p for p in _bt_metrics_path.glob("metrics_*.json")
        if not any(f"_{m}_" in p.stem for m in ("KR", "JP", "CN", "EU"))
    )
    _bt_files = sorted(_bt_files, reverse=True)
if _bt_files:
    st.markdown("---")
    st.subheader("백테스트 성과")
    try:
        with open(_bt_files[0], encoding="utf-8") as _bf:
            _bt = json.load(_bf)
    except (json.JSONDecodeError, OSError) as _bte:
        logger.warning("백테스트 메트릭 파일 손상: %s", _bte)
        _bt = {}

    _bc1, _bc2, _bc3, _bc4 = st.columns(4)
    with _bc1:
        _cagr = (_bt.get("cagr") or 0) * 100
        st.metric("CAGR", f"{_cagr:+.2f}%")
    with _bc2:
        _alpha = (_bt.get("alpha") or 0) * 100
        st.metric("Alpha", f"{_alpha:+.2f}%")
    with _bc3:
        st.metric("Sharpe", f"{_bt.get('sharpe_ratio') or 0:.2f}")
    with _bc4:
        _mdd = (_bt.get("max_drawdown") or 0) * 100
        st.metric("MDD", f"{_mdd:.2f}%")

    _bc5, _bc6, _bc7, _bc8 = st.columns(4)
    with _bc5:
        st.metric("Sortino", f"{_bt.get('sortino_ratio') or 0:.2f}")
    with _bc6:
        st.metric("IR", f"{_bt.get('information_ratio') or 0:.2f}")
    with _bc7:
        st.metric("승률", f"{(_bt.get('win_rate') or 0)*100:.1f}%")
    with _bc8:
        st.metric("총 거래비용", f"{(_bt.get('total_cost') or 0)*100:.3f}%")

    # 누적 수익률 차트 (시장별 필터링)
    _cum_files = sorted(_bt_metrics_path.glob(f"cumulative_{_market_code}_*.csv"), reverse=True)
    if not _cum_files and _market_code == "US":
        _cum_files = sorted(
            (p for p in _bt_metrics_path.glob("cumulative_*.csv")
             if not any(f"_{m}_" in p.stem for m in ("KR", "JP", "CN", "EU"))),
            reverse=True,
        )
    if _cum_files:
        _cum_df = pd.read_csv(_cum_files[0], index_col=0, parse_dates=True, encoding="utf-8-sig")
        if not _cum_df.empty:
            _bench_name = "KOSPI" if _market_code == "KR" else "SPY"
            # 컬럼명을 한글로 변환하여 범례 가독성 향상
            _col_rename = {}
            if "portfolio" in _cum_df.columns:
                _col_rename["portfolio"] = "포트폴리오"
            if "benchmark" in _cum_df.columns:
                _col_rename["benchmark"] = f"벤치마크({_bench_name})"
            if _col_rename:
                _cum_df = _cum_df.rename(columns=_col_rename)
            st.line_chart(_cum_df, width="stretch")

