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

from src.utils import load_checklist_data, DEFAULT_FX_RATE_KRW
from src.scoring.timing import compute_timing_score, compute_target_price, compute_sell_target_prices, classify_buy_style, estimate_sell_date
from src.scoring.holdings import (
    upside_label as _upside_label_fn,
    recommend_qty as _recommend_qty_fn,
    assess_holding,
)
from src.scoring.etf_scoring import compute_etf_score, compute_etf_qty, compute_kr_etf_div_beta, compute_etf_stats
from src.scoring.sell_signals import compute_sell_signals, sell_urgency_label


def _safe_int(val) -> int | None:
    """NaN/inf 안전한 int(round(x)). NaN이면 None 반환."""
    try:
        v = float(val)
        if pd.notna(v) and abs(v) < 1e15:
            return int(round(v))
    except (TypeError, ValueError):
        pass
    return None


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
        screening = pd.read_csv(output / f"screening_{tag}.csv", index_col=0, encoding="utf-8-sig", on_bad_lines="skip")
        factors = pd.read_csv(output / f"factors_{tag}.csv", index_col=0, encoding="utf-8-sig", on_bad_lines="skip")
        portfolio = pd.read_csv(output / f"portfolio_{tag}.csv", index_col=0, encoding="utf-8-sig", on_bad_lines="skip")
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
        except Exception as e:
            logger.warning("my_holdings.yaml 환율 설정 로드 실패: %s", e)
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
        url = "https://finance.naver.com/marketindex/"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=8, context=ctx) as resp:
                html = resp.read().decode("euc-kr", errors="replace")
        except ssl.SSLError:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with urllib.request.urlopen(req, timeout=8, context=ctx) as resp:
                html = resp.read().decode("euc-kr", errors="replace")
        values = re.findall(r'<span class="value">([0-9,]+\.[0-9]+)</span>', html)
        if values:
            return float(values[0].replace(",", ""))  # 첫 번째 = USD/KRW
    except Exception as e:
        logger.debug("네이버 매매기준율 조회 실패: %s", e)
    return None



@st.cache_data(ttl=60)
def _fetch_simple_fx_rate() -> float:
    """yfinance에서 USD/KRW 환율을 조회한다 (ETF 전용 간이 버전)."""
    import yfinance as yf
    try:
        fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
        if len(fx_data) > 0:
            return float(fx_data.values.flat[-1])
    except Exception as e:
        logger.debug("환율 조회 실패, 기본값 %s 사용: %s", DEFAULT_FX_RATE_KRW, e)
    return DEFAULT_FX_RATE_KRW



def _extract_div_yield(info: dict) -> float:
    """yfinance info dict에서 배당수익률을 추출한다."""
    _dy = info.get("yield")
    div_yield = _dy if (_dy is not None and pd.notna(_dy)) else (info.get("dividendYield") or 0)
    if not pd.notna(div_yield):
        div_yield = 0.0
    return div_yield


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
    _ssl_fallback_ctx = ssl.create_default_context()
    _ssl_fallback_ctx.check_hostname = False
    _ssl_fallback_ctx.verify_mode = ssl.CERT_NONE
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
                try:
                    with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                        raw = resp.read()
                except ssl.SSLError:
                    with urllib.request.urlopen(req, timeout=5, context=_ssl_fallback_ctx) as resp:
                        raw = resp.read()
                data = _json.loads(raw.decode("utf-8"))
                price_str = data.get("closePrice")
                if price_str is not None:
                    # 네이버 API는 천단위 콤마 포함 문자열 반환 가능
                    price = float(str(price_str).replace(",", ""))
                    if price > 0:
                        result[tk] = price
                        break
            except Exception as e_nv:
                logger.debug("네이버 시세 %s 실패: %s", tk, e_nv)
                continue

    if result:
        logger.info("네이버 시세 조회 완료: %d/%d종목", len(result), len(tickers))
    else:
        logger.warning("네이버 시세 조회 실패: 0/%d종목", len(tickers))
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
        fx_rate = DEFAULT_FX_RATE_KRW  # USD/KRW 기본값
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
                _fx_src = "_done"  # yfinance 불필요
            else:
                _fx_src = "prev_close"  # 네이버 실패 → yfinance 전일종가 폴백
        if _fx_src in ("spot", "prev_close"):
            # yfinance KRW=X 1회만 다운로드
            try:
                fx_data = yf.download("KRW=X", period="5d", progress=False, timeout=10)["Close"]
                if _fx_src == "spot":
                    if len(fx_data) > 0:
                        fx_rate = float(fx_data.values.flat[-1])
                else:  # prev_close
                    if len(fx_data) >= 2:
                        fx_rate = float(fx_data.values.flat[-2])
                    elif len(fx_data) > 0:
                        fx_rate = float(fx_data.values.flat[-1])
            except Exception as e:
                logger.warning("환율(KRW=X) 조회 실패, 기본값 1450 사용: %s", e)

    # 주가 데이터 (3개월) — timeout 설정
    prices = pd.DataFrame()
    if tickers:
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
                # NaN 방어: yfinance가 NaN 반환 시 latest_prices에 NaN 저장 방지
                if pre is not None and pd.notna(pre):
                    latest_prices[tk] = float(pre)
                elif post is not None and pd.notna(post):
                    latest_prices[tk] = float(post)
                elif regular is not None and pd.notna(regular):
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
    try:
        with open(etf_cfg_path, encoding="utf-8") as f:
            _etf_cfg = yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("us_dividend_etfs.yaml 파싱 실패: %s", e)
        return pd.DataFrame()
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

    fx_rate = _fetch_simple_fx_rate()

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

        div_yield = _extract_div_yield(info)
        _b3 = info.get("beta3Year")
        _b1 = info.get("beta")
        beta = _b3 if _b3 is not None else (_b1 if _b1 is not None else None)

        _elp = _etf_latest.get(tk)
        current = _elp if (_elp is not None and pd.notna(_elp)) else float(ts.iloc[-1])
        current_krw = _safe_int(current * fx_rate) or 0

        vol, ret_3m = compute_etf_stats(ts)

        # 매수 타이밍 (공유 모듈)
        timing, timing_score, _rsi, _ma20_dist = compute_timing_score(ts)
        target_price = compute_target_price(ts, timing_score, fx_rate)
        _etf_sell = compute_sell_target_prices(ts, fx_rate, buy_style="장기보유")

        # 종합 점수 (공유 모듈)
        score = compute_etf_score(div_yield, vol, ret_3m, beta)

        # 1주/1개월 평균
        avg_1w = _safe_int(ts.iloc[-5:].mean() * fx_rate) if len(ts) >= 5 else None
        avg_1m = _safe_int(ts.iloc[-21:].mean() * fx_rate) if len(ts) >= 21 else None
        avg_3m_val = _safe_int(ts.iloc[-63:].mean() * fx_rate) if len(ts) >= 63 else None

        # 추천 수량 (공유 모듈)
        rec_qty = compute_etf_qty(score, timing_score)

        rows.append({
            "ticker": tk,
            "기업명": etf_list[tk],
            "배당수익률": f"{div_yield * 100:.1f}%",
            "매수 타이밍": timing,
            "익절가(원)": f"₩{_etf_sell['익절가']:,}" if _etf_sell["익절가"] else "-",
            "손절가(원)": f"₩{_etf_sell['손절가']:,}" if _etf_sell["손절가"] else "-",
            "현재가(원)": f"₩{current_krw:,}",
            "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
            "1개월 평균(원)": f"₩{avg_1m:,}" if avg_1m else "-",
            "_score": score,
            "_fx": fx_rate,
            "_timing_order": _TIMING_SORT_ORDER.get(timing_score, 5),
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
def load_accumulation_etfs() -> pd.DataFrame:
    """토스증권 매일 모으기용 US ETF 데이터를 수집한다."""
    import yfinance as yf

    cfg_path = ROOT / "config" / "us_accumulation_etfs.yaml"
    if not cfg_path.exists():
        logger.warning("config/us_accumulation_etfs.yaml 없음")
        return pd.DataFrame()
    try:
        with open(cfg_path, encoding="utf-8") as f:
            _cfg = yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("us_accumulation_etfs.yaml 파싱 실패: %s", e)
        return pd.DataFrame()
    etf_entries = [e for e in _cfg.get("etfs", []) if "ticker" in e]
    etf_map = {e["ticker"]: e.get("name", e["ticker"]) for e in etf_entries}
    cat_map = {e["ticker"]: e.get("category", "") for e in etf_entries}

    tickers = list(etf_map.keys())
    if not tickers:
        return pd.DataFrame()

    # 3개월 가격
    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False, timeout=15)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
    except Exception as e:
        logger.debug("적립 ETF 가격 다운로드 실패: %s", e)
        return pd.DataFrame()

    fx_rate = _fetch_simple_fx_rate()

    rows = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        try:
            info = yf.Ticker(tk).info or {}
        except Exception as e_info:
            logger.debug("yfinance info %s 실패: %s", tk, e_info)
            info = {}

        div_yield = _extract_div_yield(info)

        current = float(ts.iloc[-1])
        current_krw = _safe_int(current * fx_rate) or 0

        vol, ret_3m = compute_etf_stats(ts)

        # 매수 타이밍
        timing, timing_score, _, _ = compute_timing_score(ts)

        # 일 1만원 적립 시 매수 주수 (소수점)
        daily_shares = (10000 / current_krw) if current_krw > 0 else 0
        monthly_shares = daily_shares * 21  # 영업일 기준

        rows.append({
            "ticker": tk,
            "기업명": etf_map[tk],
            "카테고리": cat_map[tk],
            "배당수익률": f"{div_yield * 100:.1f}%",
            "변동성": f"{vol * 100:.1f}%",
            "3개월 수익률": f"{ret_3m:+.1f}%",
            "매수 타이밍": timing,
            "현재가(원)": f"₩{current_krw:,}",
            "일 매수량": f"{daily_shares:.4f}주",
            "월 매수량": f"{monthly_shares:.3f}주",
            "_timing_order": _TIMING_SORT_ORDER.get(timing_score, 5),
            "_div_yield_raw": div_yield,
            "_vol_raw": vol,
            "_ret_3m_raw": ret_3m,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # 종합 순위: 매수 타이밍 좋은 순 → 배당 높은 순 → 변동성 낮은 순
    df = df.sort_values(
        ["_timing_order", "_div_yield_raw", "_vol_raw"],
        ascending=[True, False, True],
    )
    result = df.set_index("ticker").drop(
        columns=["_timing_order", "_div_yield_raw", "_vol_raw", "_ret_3m_raw"]
    )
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

        _klp = _kr_etf_latest.get(tk)
        current = _klp if (_klp is not None and pd.notna(_klp)) else float(ts.iloc[-1])
        current_krw = _safe_int(current) or 0  # 원화 직접

        vol, ret_3m = compute_etf_stats(ts)

        # 매수 타이밍 (공유 모듈)
        timing, timing_score, _rsi, _ma20_dist = compute_timing_score(ts)
        target_price = compute_target_price(ts, timing_score, 1.0)
        _kr_etf_sell = compute_sell_target_prices(ts, 1.0, buy_style="장기보유")

        # 종합 점수 (공유 모듈 — 이진 베타 통일)
        score = compute_etf_score(div_yield, vol, ret_3m, beta)

        avg_1w = _safe_int(ts.iloc[-5:].mean()) if len(ts) >= 5 else None
        avg_1m = _safe_int(ts.iloc[-21:].mean()) if len(ts) >= 21 else None
        avg_3m_val = _safe_int(ts.iloc[-63:].mean()) if len(ts) >= 63 else None

        # 추천 수량 (공유 모듈)
        rec_qty = compute_etf_qty(score, timing_score)

        rows.append({
            "ticker": tk,
            "기업명": etf_list[tk],
            "배당수익률": f"{div_yield * 100:.1f}%",
            "매수 타이밍": timing,
            "익절가(원)": f"₩{_kr_etf_sell['익절가']:,}" if _kr_etf_sell["익절가"] else "-",
            "손절가(원)": f"₩{_kr_etf_sell['손절가']:,}" if _kr_etf_sell["손절가"] else "-",
            "현재가(원)": f"₩{current_krw:,}",
            "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
            "1개월 평균(원)": f"₩{avg_1m:,}" if avg_1m else "-",
            "_score": score,
            "_timing_order": _TIMING_SORT_ORDER.get(timing_score, 5),
            "_div_yield_raw": div_yield,
        })

    if not rows:
        return pd.DataFrame()

    # 매수 타이밍 좋은 순 → 배당수익률 높은 순
    df = pd.DataFrame(rows).sort_values(
        ["_timing_order", "_div_yield_raw"], ascending=[True, False]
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
    /* 라디오 탭과 캡션 사이 여백 축소 */
    div[data-testid="stRadio"] { margin-bottom: -2.5rem; }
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

# 시장 상태 + 데이터 기준 시각 (탭 바로 아래 표시)
_updated_at = _meta.get("last_updated", "")
if _market_code == "US":
    _market_status = "미국 장 운영 중 (가격 1분마다 갱신)" if _market_open else "미국 장 마감"
else:
    _market_status = "한국 장 운영 중 (가격 1분마다 갱신)" if _market_open else "한국 장 마감"

_stale_warning = ""
if _updated_at:
    try:
        _updated_dt = pd.Timestamp(_updated_at)
        _age_hours = (pd.Timestamp.now() - _updated_dt).total_seconds() / 3600
        if _age_hours > 48:
            _stale_warning = f" | :warning: 데이터가 {_age_hours / 24:.0f}일 전 기준입니다. 파이프라인 실행이 필요합니다."
    except Exception as e:
        logger.debug("데이터 신선도 체크 실패: %s", e)

if _updated_at:
    st.caption(f"{_updated_at} 기준 | {_market_status}{_stale_warning}")
else:
    st.caption(_market_status)

# ── 시장 개요 (레짐 + 매크로 시그널) ──
_regime_data = _meta.get("regime", {})
_macro_data = _meta.get("macro", {})
if _regime_data or _macro_data:
    with st.expander("시장 개요", expanded=True):
        _ov_cols = st.columns(5)
        # 레짐
        _regime_label = _regime_data.get("label", "알 수 없음")
        _regime_conf = _regime_data.get("confidence", 0)
        _regime_emoji = {"상승장": "🟢", "하락장": "🔴", "횡보장": "🟡"}.get(_regime_label, "⚪")
        _ov_cols[0].metric("시장 레짐", f"{_regime_emoji} {_regime_label}", f"확신도 {_regime_conf * 100:.0f}%")
        # VIX
        _vix = _macro_data.get("vix_level", 0)
        _vix_trend = _macro_data.get("vix_trend", "")
        _vix_emoji = "🔴" if _vix > 25 else ("🟡" if _vix > 18 else "🟢")
        _ov_cols[1].metric("VIX", f"{_vix_emoji} {_vix:.1f}", _vix_trend)
        # Fear & Greed
        _fg = _macro_data.get("fear_greed_value", 0)
        _fg_label = _macro_data.get("fear_greed_label", "")
        _fg_emoji = "🔴" if _fg < 30 else ("🟡" if _fg < 50 else "🟢")
        _ov_cols[2].metric("Fear & Greed", f"{_fg_emoji} {_fg:.0f}", _fg_label)
        # 수익률 곡선
        _yc = _macro_data.get("yield_curve_spread", 0)
        _yc_sig = _macro_data.get("yield_curve_signal", "")
        _yc_emoji = "🔴" if _yc_sig == "inverted" else ("🟡" if _yc_sig == "flat" else "🟢")
        _ov_cols[3].metric("수익률 곡선", f"{_yc_emoji} {_yc:.2f}%", _yc_sig)
        # 시장 광폭 (MA200 위 종목 비율)
        _breadth = _meta.get("market_breadth_pct", 0)
        _breadth_emoji = "🟢" if _breadth > 60 else ("🟡" if _breadth > 40 else "🔴")
        _ov_cols[4].metric("시장 광폭", f"{_breadth_emoji} {_breadth:.0f}%", "MA200 위 비율")

        # 레짐 시그널 상세
        _sig_details = _regime_data.get("signals", {})
        if _sig_details:
            _sig_text = " | ".join(f"**{k}**: {v}" for k, v in _sig_details.items() if k != "종합점수")
            st.caption(_sig_text)

# ── 섹터 분포 (TOP 30 내 섹터별 집중도) ──
if "sector" in factors.columns:
    _top30_idx = screening.head(30).index
    _top30_sectors = factors.loc[_top30_idx.intersection(factors.index), "sector"].fillna("Unknown")
    if len(_top30_sectors) > 0:
        _sector_counts = _top30_sectors.value_counts()
        with st.expander("섹터 분포 (TOP 30)", expanded=False):
            _sc_cols = st.columns(min(len(_sector_counts), 6))
            for i, (sec, cnt) in enumerate(_sector_counts.head(6).items()):
                _pct = cnt / len(_top30_sectors) * 100
                _sc_cols[i].metric(sec, f"{cnt}종목", f"{_pct:.0f}%")
            if len(_sector_counts) > 6:
                _rest = _sector_counts.iloc[6:].sum()
                st.caption(f"기타 {len(_sector_counts) - 6}개 섹터: {_rest}종목")

# 섹터, 기업명 매핑

_eng_name_map = factors["company_name"] if "company_name" in factors.columns else pd.Series("", index=factors.index)
if _market_code == "KR":
    # 한국 시장: company_name이 이미 한글명
    name_map = _eng_name_map
else:
    name_map = pd.Series(
        {t: get_korean_name(t, _eng_name_map.get(t, "")) for t in factors.index},
        index=factors.index,
    )

# ── TOP 30 + 배당 ETF (좌우 2분할) ──
top30_tickers = screening.head(30).index.tolist()

# 가격/환율 데이터 로드
prices_3m, fx_rate, latest_prices = load_prices_and_fx(tuple(top30_tickers), _market_code)
div_etf_df = load_korean_dividend_etfs() if _market_code == "KR" else load_dividend_etfs()


# 상승 가능성 / 타이밍 / 추천수량 — 공유 모듈 래퍼
def _upside_label(score):
    return _upside_label_fn(score)


rows = []
for ticker in top30_tickers:
  try:
    row_s = screening.loc[ticker]
    name_kr = name_map.get(ticker, "")
    upside = _upside_label(row_s["composite_score"])

    # 가격 계산 (원화 환산)
    current_krw = avg_1w = avg_1m = avg_3m = None
    buy_timing = "판단 불가"
    target_krw = None
    _sell_targets: dict[str, int | None] = {"익절가": None, "손절가": None, "트레일링스톱가": None}
    rec_qty = "-"
    buy_style = ""
    buy_style_reason = ""
    _factor_scores: dict = {}
    if not prices_3m.empty and ticker in prices_3m.columns:
        ts = prices_3m[ticker].dropna()
        if len(ts) > 0:
            # 최신 시세 우선, 없으면 일봉 종가 사용 (NaN 방어)
            _lp = latest_prices.get(ticker)
            _latest = _lp if (_lp is not None and pd.notna(_lp)) else float(ts.iloc[-1])
            current_krw = _safe_int(_latest * fx_rate) or 0
        if len(ts) >= 5:
            avg_1w = _safe_int(ts.iloc[-5:].mean() * fx_rate)
        if len(ts) >= 21:
            avg_1m = _safe_int(ts.iloc[-21:].mean() * fx_rate)
        if len(ts) >= 63:
            avg_3m = _safe_int(ts.iloc[-63:].mean() * fx_rate)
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

        # 매도 목표가 (스타일 연동)
        _sell_targets = compute_sell_target_prices(ts, fx_rate, buy_style=buy_style)

    # 단타/스윙 예상 매도일
    _sell_by = ""
    if buy_style in ("단타", "스윙(1~4주)") and not prices_3m.empty and ticker in prices_3m.columns:
        try:
            _sell_by = estimate_sell_date(buy_style, ts, _factor_scores)
        except Exception as e:
            logger.debug("예상 매도일 계산 실패 (%s): %s", ticker, e)
            _sell_by = ""

    _style_display = buy_style if buy_style and buy_style != "판단 불가" else "-"
    if _sell_by and _style_display != "-":
        _style_display = f"{_style_display} (~{_sell_by})"

    # ML 예측 시그널
    _pred_signal = "-"
    if ticker in screening.index and "pred_signal" in screening.columns:
        _ps = screening.loc[ticker, "pred_signal"]
        if pd.notna(_ps) and str(_ps):
            _pred_signal = str(_ps)

    row_dict = {
        "기업명": name_kr,
        "티커": ticker,
        "상승 가능성": upside,
        "AI 예측": _pred_signal,
        "투자 스타일": _style_display,
        "매수 타이밍": buy_timing,
        "익절가(원)": f"₩{_sell_targets['익절가']:,}" if _sell_targets["익절가"] else "-",
        "손절가(원)": f"₩{_sell_targets['손절가']:,}" if _sell_targets["손절가"] else "-",
        "현재가(원)": f"₩{current_krw:,}" if current_krw else "-",
        "1주 평균(원)": f"₩{avg_1w:,}" if avg_1w else "-",
        "1개월 평균(원)": f"₩{avg_1m:,}" if avg_1m else "-",
    }
    rows.append(row_dict)
  except Exception as _row_err:
    logger.warning("종목 %s 처리 오류: %s", ticker, _row_err)
    continue

display_df = pd.DataFrame(rows)

# 정렬/필터링 (렌더링 전 처리)
if not display_df.empty and "상승 가능성" in display_df.columns:
    display_df = display_df[~display_df["상승 가능성"].isin(["낮음", "매우 낮음"])]
    if not display_df.empty:
        _upside_order = {"매우 높음": 0, "높음": 1, "보통": 2}
        _timing_order = {"지금 매수": 0, "매수 괜찮음": 1, "중립": 2, "조금 대기": 3, "대기 권장": 4, "판단 불가": 5}
        display_df["_s1"] = display_df["상승 가능성"].map(_upside_order).fillna(9)
        display_df["_s2"] = display_df["매수 타이밍"].map(_timing_order).fillna(9)
        display_df = display_df.sort_values(["_s1", "_s2"]).drop(columns=["_s1", "_s2"])

# 두 표의 통일 높이 계산
_row_height = 35
_header_height = 38
_top30_rows = len(display_df) if not display_df.empty else 0
_etf_rows = len(div_etf_df) if not div_etf_df.empty else 0
_shared_height = min(700, _header_height + max(_top30_rows, _etf_rows) * _row_height + 2)

# ── 좌우 2분할: TOP 30 | 배당 ETF ──
_col_top30, _col_etf = st.columns(2)

with _col_top30:
    st.subheader("TOP 30")
    if display_df.empty or "상승 가능성" not in display_df.columns:
        st.info("표시할 추천 종목이 없습니다.")
    else:
        st.dataframe(display_df, height=_shared_height, hide_index=True)

with _col_etf:
    st.subheader("배당 ETF")
    if not div_etf_df.empty:
        st.dataframe(div_etf_df.reset_index(), height=_shared_height, hide_index=True)
    else:
        st.warning("배당 ETF 데이터를 불러오지 못했습니다.")

# ── AI 예측 모델 요약 (prediction_summary 파일에서 로드) ──
_output_dir = ROOT / "output"
_pred_summary_path = _output_dir / f"prediction_summary_{_market_code}.txt"
if _pred_summary_path.exists():
    try:
        _pred_text = _pred_summary_path.read_text(encoding="utf-8").strip()
        if _pred_text:
            st.caption(_pred_text)
    except OSError:
        pass

st.markdown("---")

# ── ETF 모으기 (토스증권 매일 ₩10,000 적립) ──
if _market_code == "US":
    st.subheader("ETF 모으기 (매일 ₩10,000 적립)")
    st.caption("토스증권 해외주식 모으기 — 배당수익률·안정성·성장성 기준 순위")
    _accum_df = load_accumulation_etfs()
    if not _accum_df.empty:
        _row_h = 35
        _hdr_h = 38
        _accum_height = min(700, _hdr_h + len(_accum_df) * _row_h + 2)
        st.dataframe(_accum_df.reset_index(), height=_accum_height, hide_index=True)
    else:
        st.warning("ETF 모으기 데이터를 불러오지 못했습니다.")

    st.markdown("---")

# ── 현재 보유 종목 ──
my_holdings = get_my_holdings(market=_market_code)

if my_holdings:
    st.subheader("현재 보유 종목")

    holding_tickers = [h.get("ticker", "") for h in my_holdings if h.get("ticker")]
    try:
        hold_prices, hold_fx, hold_latest = load_prices_and_fx(tuple(holding_tickers), market=_market_code)
    except Exception as _hp_e:
        logger.warning("보유 종목 가격 로드 실패: %s", _hp_e)
        hold_prices, hold_fx, hold_latest = pd.DataFrame(), 1.0 if _market_code == "KR" else DEFAULT_FX_RATE_KRW, {}
    fund_data = load_holding_fundamentals(tuple(holding_tickers))

    # 매도 설정 로드 (손절 기준 연동)
    _hold_sell_cfg = {}
    try:
        _hsc_path = ROOT / "config" / "settings.yaml"
        if _hsc_path.exists():
            with open(_hsc_path, encoding="utf-8") as _hscf:
                _hold_sell_cfg = (yaml.safe_load(_hscf) or {}).get("sell_signals", {})
    except Exception as e:
        logger.warning("매도 설정 로드 실패, 기본값 사용: %s", e)

    # 레짐별 손절 기준 반영 (meta JSON에서 로드)
    # meta stop_loss_pct가 있으면 sell_cfg에 설정 + _skip_regime_stop 플래그로 이중 조정 방지
    # regime name은 항상 전달하여 profit_target/trailing_stop 등 다른 레짐 조정도 적용
    _meta_sell_path = ROOT / "output" / f"meta_{_market_code}.json"
    _dash_regime_name = ""
    if _meta_sell_path.exists():
        try:
            with open(_meta_sell_path, encoding="utf-8") as _msf:
                _meta_sell = json.load(_msf)
            _regime_adj_d = (_meta_sell.get("regime") or {}).get("adjustments") or {}
            _regime_stop_d = _regime_adj_d.get("stop_loss_pct")
            _dash_regime_name = (_meta_sell.get("regime") or {}).get("regime", "")
            if _regime_stop_d is not None:
                _user_stop_d = _hold_sell_cfg.get("stop_loss_pct", -6.0)
                if _regime_stop_d > _user_stop_d:
                    _hold_sell_cfg["stop_loss_pct"] = _regime_stop_d
                _hold_sell_cfg["_skip_regime_stop"] = True
        except Exception as e:
            logger.debug("레짐 meta 로드 실패: %s", e)

    _hold_stop_loss = _hold_sell_cfg.get("stop_loss_pct", -6.0)

    # 건전성 체크리스트용 데이터 로드 (screening, factors, trend)
    _output_dir = ROOT / "output"
    _dash_screening_tickers, _dash_factors_map, _dash_trend_map = load_checklist_data(_output_dir, _market_code)

    def _build_checklist_data(ticker: str) -> dict:
        """종목별 건전성 체크리스트 데이터 조립."""
        _cl: dict = {"ticker": ticker, "screening_tickers": _dash_screening_tickers}
        _frow = _dash_factors_map.get(ticker, {})
        _trow = _dash_trend_map.get(ticker, {})
        _eps = _frow.get("eps_growth_yoy")
        if _eps is not None and pd.notna(_eps):
            _cl["eps_growth_yoy"] = _eps
        _ma200 = _trow.get("above_ma200")
        if _ma200 is not None and pd.notna(_ma200):
            _cl["above_ma200"] = bool(_ma200)
        _ep = _frow.get("earnings_proximity")
        if _ep is not None and pd.notna(_ep):
            _cl["earnings_proximity"] = _ep
        return _cl

    # 보유 종목 평가 — 공유 모듈 사용
    def _holding_assess(ts, pnl_pct, fund_info):
        return assess_holding(ts, pnl_pct, fund_info, stop_loss_pct=_hold_stop_loss)

    hold_rows = []
    total_cost = 0
    total_value = 0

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
            pnl_pct_raw = 0.0   # 평가 로직(매도시그널/보유평가)에 사용하는 손익률 (USD 기준)
            pnl_pct_display = 0.0  # 테이블 "수익률" 열 표시용 — 항상 KRW 기준 (투자원금과 일관성)

            if not hold_prices.empty and tk in hold_prices.columns:
                ts = hold_prices[tk].dropna()
                if len(ts) > 0:
                    _hlp = hold_latest.get(tk)
                    _h_latest = _hlp if (_hlp is not None and pd.notna(_hlp)) else float(ts.iloc[-1])
                    current_krw = _safe_int(_h_latest * hold_fx) or 0
                    current_val = _safe_int(_h_latest * hold_fx * shares) or 0
                if len(ts) >= 5:
                    avg_1w = _safe_int(ts.iloc[-5:].mean() * hold_fx)

                if len(ts) > 0:
                    # 표시용: KRW 기준 수익률 (현재가치원 / 투자원금원 와 일관성 유지)
                    pnl_pct_display = ((current_val - cost) / cost * 100) if cost > 0 else 0
                    # 평가용: buy_usd 기반 순수 주가 손익률 (매도시그널/보유평가 입력값)
                    _buy_usd_val = h.get("buy_usd")
                    if _buy_usd_val is not None and _market_code != "KR":
                        _cost_per = float(_buy_usd_val)
                        pnl_pct_raw = round((_h_latest / _cost_per - 1) * 100, 6) if _cost_per > 0 else 0
                    else:
                        pnl_pct_raw = pnl_pct_display
                    try:
                        add_buy, stop_loss, rec_qty = _holding_assess(ts, pnl_pct_raw, fund_data.get(tk, {}))
                        # 매도 시그널과 일관성: urgency >= 3이면 매수 추천 억제
                        if len(ts) >= 5 and _hold_sell_cfg is not None:
                            _buy_usd_h = h.get("buy_usd")
                            if _buy_usd_h is not None and _market_code != "KR":
                                _cpu_h = float(_buy_usd_h)
                            elif _market_code == "KR":
                                _cpu_h = cost / shares if shares > 0 else 0
                            else:
                                _cpu_h = cost / (shares * hold_fx) if (shares > 0 and hold_fx > 0) else 0
                            _hd = 0
                            if h.get("buy_date"):
                                try:
                                    _hd = (pd.Timestamp.now() - pd.Timestamp(h["buy_date"])).days
                                except Exception as e:
                                    logger.debug("보유종목 %s buy_date 파싱 실패: %s", tk, e)
                            _sell_check = compute_sell_signals(ts, _cpu_h, hold_days=_hd, config=_hold_sell_cfg, checklist_data=_build_checklist_data(tk), regime=_dash_regime_name)
                            if _sell_check.urgency >= 5:
                                add_buy = "추가 매수 비추"
                                stop_loss = "즉시 매도"
                                rec_qty = "-"
                            elif _sell_check.urgency >= 3:
                                if add_buy in ("적극 추가 매수", "추가 매수 괜찮음"):
                                    add_buy = "추가 매수 보류"
                                    stop_loss = "매도 시그널 확인"
                                    rec_qty = "-"
                    except Exception as e:
                        logger.warning("보유종목 %s 평가 실패: %s", tk, type(e).__name__)

            total_value += current_val

            hold_rows.append({
                "기업명": nm,
                "추가 매수 추천": add_buy,
                "추천 수량": rec_qty,
                "손절 판단": stop_loss,
                "보유수량": f"{shares:.2f}" if shares != int(shares) else str(int(shares)),
                "투자원금(원)": f"₩{cost:,}",
                "현재가치(원)": f"₩{current_val:,}" if current_val else "-",
                "수익률": f"{pnl_pct_display:+.1f}%" if current_val else "-",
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

        col_h1, col_h2, col_h3, col_h4 = st.columns(4)
        with col_h1:
            st.metric("총 투자원금", f"₩{total_cost:,}")
        with col_h2:
            st.metric("총 현재가", f"₩{total_value:,}")
        with col_h3:
            st.metric("현재 수익률", f"{total_pnl_pct:+.1f}%", f"₩{total_pnl:,}")
        with col_h4:
            st.metric("보유 종목 수", f"{len(my_holdings)}종목")

        st.dataframe(hold_df, width="stretch", height=500, hide_index=True)

st.markdown("---")

# =========================================================================
# 거래 캘린더 (현재 보유 종목 하단)
# =========================================================================
_trade_csv = ROOT / "output" / "trade_history.csv"
if _trade_csv.exists():
    st.subheader("매도 캘린더 (익절/손절)")

    @st.cache_data(ttl=3600)
    def _load_trades() -> pd.DataFrame:
        try:
            tdf = pd.read_csv(_trade_csv, encoding="utf-8-sig", on_bad_lines="skip")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError) as e:
            logger.warning("매도 거래 CSV 로드 실패: %s", e)
            return pd.DataFrame()
        tdf["date"] = pd.to_datetime(tdf["date"], errors="coerce")
        return tdf

    @st.cache_data(ttl=3600)
    def _calc_sell_pnl(tdf: pd.DataFrame) -> pd.DataFrame:
        """매도 거래에 평균 매수단가 대비 손익 계산."""
        sells = tdf[tdf["type"] == "매도"].copy()
        if sells.empty:
            sells["avg_buy_price"] = pd.Series(dtype="float64")
            sells["pnl_pct"] = pd.Series(dtype="float64")
            sells["pnl_type"] = pd.Series(dtype="object")
            return sells
        # 매수 내역으로 종목별 평균 매수단가 계산 (가중평균)
        buys = tdf[tdf["type"] == "매수"].copy()
        avg_cost = {}
        if not buys.empty:
            for code, grp in buys.groupby("code"):
                total_amt = grp["amount_krw"].sum()
                total_qty = grp["qty"].sum()
                avg_cost[code] = total_amt / total_qty if total_qty > 0 else 0
        sells["avg_buy_price"] = sells["code"].map(avg_cost).fillna(0)
        sells["pnl_pct"] = sells.apply(
            lambda r: ((r["price_krw"] - r["avg_buy_price"]) / r["avg_buy_price"] * 100)
            if r["avg_buy_price"] > 0 and pd.notna(r["price_krw"]) else 0.0, axis=1
        )
        sells["pnl_type"] = sells["pnl_pct"].apply(
            lambda x: "익절" if x >= 0 else "손절"
        )
        return sells

    _trades = _load_trades()
    _sells = _calc_sell_pnl(_trades)

    if not _sells.empty:
        _min_month = _sells["date"].min().to_period("M")
        _max_month = _sells["date"].max().to_period("M")
        _all_months = pd.period_range(_min_month, _max_month, freq="M")
        _month_labels = [str(m) for m in _all_months]

        # session_state 기반 월 인덱스 관리
        if "cal_month_idx" not in st.session_state:
            st.session_state.cal_month_idx = len(_month_labels) - 1

        # 범위 보정 (데이터 변경 시 인덱스 초과 방지)
        if st.session_state.cal_month_idx >= len(_month_labels):
            st.session_state.cal_month_idx = len(_month_labels) - 1
        if st.session_state.cal_month_idx < 0:
            st.session_state.cal_month_idx = 0

        # 화살표 버튼 + 연월 표시
        _nav_left, _nav_center, _nav_right = st.columns([1, 3, 1])
        with _nav_left:
            if st.button("◀", key="cal_prev", disabled=(st.session_state.cal_month_idx <= 0)):
                st.session_state.cal_month_idx -= 1
                st.rerun()
        with _nav_center:
            _cur_period = pd.Period(_month_labels[st.session_state.cal_month_idx], freq="M")
            st.markdown(
                f"<h3 style='text-align:center;margin:0;padding:8px 0'>"
                f"{_cur_period.year}년 {_cur_period.month}월</h3>",
                unsafe_allow_html=True,
            )
        with _nav_right:
            if st.button("▶", key="cal_next", disabled=(st.session_state.cal_month_idx >= len(_month_labels) - 1)):
                st.session_state.cal_month_idx += 1
                st.rerun()

        _sel_period = _cur_period
        _month_sells = _sells[_sells["date"].dt.to_period("M") == _sel_period].copy()

        # ── 월별 요약 메트릭 ──
        _sell_total = _month_sells["amount_krw"].sum()
        _profit_sells = _month_sells[_month_sells["pnl_type"] == "익절"]
        _loss_sells = _month_sells[_month_sells["pnl_type"] == "손절"]
        _avg_pnl_raw = _month_sells["pnl_pct"].mean() if not _month_sells.empty else 0.0
        _avg_pnl = _avg_pnl_raw if pd.notna(_avg_pnl_raw) else 0.0

        _mc1, _mc2, _mc3, _mc4 = st.columns(4)
        with _mc1:
            st.metric("매도 금액", f"{_sell_total:,.0f}원", help=f"{len(_month_sells)}건")
        with _mc2:
            st.metric("익절", f"{len(_profit_sells)}건",
                       delta=f"{_profit_sells['amount_krw'].sum():,.0f}원")
        with _mc3:
            st.metric("손절", f"{len(_loss_sells)}건",
                       delta=f"-{_loss_sells['amount_krw'].sum():,.0f}원",
                       delta_color="inverse")
        with _mc4:
            st.metric("평균 수익률", f"{_avg_pnl:+.1f}%")

        # ── 캘린더 그리드 ──
        import calendar as _cal_mod

        _year = _sel_period.year
        _month = _sel_period.month
        _first_weekday, _days_in_month = _cal_mod.monthrange(_year, _month)
        _first_weekday = (_first_weekday + 1) % 7  # 일요일=0

        # 날짜별 매도 그룹
        _daily = {}
        for _, _r in _month_sells.iterrows():
            _d = _r["date"].day
            if _d not in _daily:
                _daily[_d] = []
            _daily[_d].append(_r)

        # 요일 헤더
        _weekdays = ["일", "월", "화", "수", "목", "금", "토"]
        _hcols = st.columns(7)
        for _wi, _wd in enumerate(_weekdays):
            with _hcols[_wi]:
                _wd_style = "color: red;" if _wi == 0 else ("color: blue;" if _wi == 6 else "")
                st.markdown(f"<div style='text-align:center;font-weight:bold;{_wd_style}'>{_wd}</div>",
                           unsafe_allow_html=True)

        # 캘린더 셀 렌더링
        _day = 1
        _cell_idx = 0
        for _week in range(6):
            if _day > _days_in_month:
                break
            _cols = st.columns(7)
            for _wi in range(7):
                with _cols[_wi]:
                    if _cell_idx < _first_weekday or _day > _days_in_month:
                        st.markdown("&nbsp;", unsafe_allow_html=True)
                    else:
                        _day_trades = _daily.get(_day, [])
                        _day_str = str(_day)

                        if _day_trades:
                            _cell_lines = [f"**{_day_str}**"]

                            for _t in _day_trades[:4]:
                                _pnl = _t["pnl_pct"]
                                _color = "#4CAF50" if _pnl >= 0 else "#F44336"
                                _icon = "△" if _pnl >= 0 else "▽"
                                _label = "익절" if _pnl >= 0 else "손절"
                                _cell_lines.append(
                                    f"<span style='color:{_color};font-size:11px'>"
                                    f"{_icon} {_t['name'][:6]} {_pnl:+.1f}%</span>"
                                )
                            if len(_day_trades) > 4:
                                _cell_lines.append(
                                    f"<span style='font-size:11px;color:gray'>"
                                    f"...외 {len(_day_trades)-4}건</span>"
                                )

                            st.markdown("<br>".join(_cell_lines), unsafe_allow_html=True)
                        else:
                            st.markdown(f"<span style='color:gray'>{_day_str}</span>",
                                       unsafe_allow_html=True)
                        _day += 1
                _cell_idx += 1

        # ── 해당 월 상세 매도 내역 테이블 ──
        if not _month_sells.empty:
            st.markdown("---")
            _detail = _month_sells[["date", "name", "code",
                                     "qty", "price_krw", "avg_buy_price",
                                     "amount_krw", "pnl_pct", "pnl_type"]].copy()
            _detail["date"] = _detail["date"].dt.strftime("%m/%d")
            _detail["avg_buy_price"] = _detail["avg_buy_price"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "-")
            _detail["price_krw"] = _detail["price_krw"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "-")
            _detail["amount_krw"] = _detail["amount_krw"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "-")
            _detail["pnl_pct"] = _detail["pnl_pct"].apply(lambda x: f"{x:+.1f}%" if pd.notna(x) else "-")
            _detail.columns = ["날짜", "종목명", "코드",
                               "수량", "매도단가", "평균매수단가",
                               "매도금액", "수익률", "구분"]
            st.dataframe(_detail, width="stretch", hide_index=True,
                        height=min(600, 35 + len(_detail) * 35 + 2))

        # ── 월별 익절/손절 추이 차트 ──
        st.markdown("---")
        _monthly_agg = _sells.copy()
        _monthly_agg["month"] = _monthly_agg["date"].dt.to_period("M").astype(str)
        _profit_monthly = _monthly_agg[_monthly_agg["pnl_type"] == "익절"].groupby("month")["amount_krw"].sum()
        _loss_monthly = _monthly_agg[_monthly_agg["pnl_type"] == "손절"].groupby("month")["amount_krw"].sum()
        _chart_df = pd.DataFrame({
            "익절": _profit_monthly,
            "손절": _loss_monthly,
        }).fillna(0)
        _chart_df.index.name = "월"
        st.bar_chart(_chart_df, color=["#4CAF50", "#F44336"])


# ── 매도 시그널 (보유 종목) ──
if my_holdings:
    st.markdown("---")
    st.subheader("매도 시그널")
    try:
        # settings.yaml에서 매도 시그널 설정 로드
        _sell_cfg = None
        try:
            _sell_cfg_path = ROOT / "config" / "settings.yaml"
            if _sell_cfg_path.exists():
                with open(_sell_cfg_path, encoding="utf-8") as _scf:
                    _sell_cfg = (yaml.safe_load(_scf) or {}).get("sell_signals")
        except Exception as e:
            logger.debug("매도 시그널 설정 로드 실패: %s", e)
        # 레짐별 손절 기준 반영 (사용자보다 타이트할 때만 + 이중조정 방지)
        if _meta_sell_path.exists():
            try:
                with open(_meta_sell_path, encoding="utf-8") as _msf2:
                    _meta_sell2 = json.load(_msf2)
                _rs2 = (_meta_sell2.get("regime") or {}).get("adjustments") or {}
                _rs2_stop = _rs2.get("stop_loss_pct")
                if _rs2_stop is not None:
                    if _sell_cfg is None:
                        _sell_cfg = {}
                    _user_stop2 = _sell_cfg.get("stop_loss_pct", -6.0)
                    if _rs2_stop > _user_stop2:
                        _sell_cfg["stop_loss_pct"] = _rs2_stop
                    _sell_cfg["_skip_regime_stop"] = True
            except Exception as _meta_err:
                logger.warning("레짐 meta 파싱 오류 — 기본 손절 기준 적용: %s", _meta_err)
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
                        _sell_ts = _sell_ts.iloc[:, 0] if _sell_ts.shape[1] > 0 else pd.Series(dtype=float)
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
                # 매수가: cost_krw / (shares × 환율) → 원화 수익률 기준 통일
                # compute_sell_signals 내부 pnl_pct = (현재USD / cost_per_unit - 1)
                # 이 값이 원화 수익률과 동일하도록 cost_per_unit 설정
                _shares = h.get("shares", 1)
                _cost_krw = h.get("cost_krw", 0)
                # 1순위: buy_usd (증권사 평균매수가), 2순위: cost_krw 환산
                _buy_usd = h.get("buy_usd")
                if _buy_usd is not None and _market_code != "KR":
                    _cost_per_unit = float(_buy_usd)
                elif _market_code == "KR":
                    _cost_per_unit = _cost_krw / _shares if _shares > 0 else 0
                else:
                    _cost_per_unit = _cost_krw / (_shares * _sell_fx) if (_shares > 0 and _sell_fx > 0) else 0
                # 보유 일수 계산 (buy_date 있으면 사용)
                _hold_days = 0
                if h.get("buy_date"):
                    try:
                        _buy_dt = pd.Timestamp(h["buy_date"])
                        _hold_days = (pd.Timestamp.now() - _buy_dt).days
                    except Exception as e:
                        logger.debug("보유일 계산 실패 (%s): %s", h.get("ticker"), e)
                _sig = compute_sell_signals(_sell_ts, _cost_per_unit, hold_days=_hold_days, config=_sell_cfg, checklist_data=_build_checklist_data(_tk), regime=_dash_regime_name)
                _kr_name = get_korean_name(_tk, h.get("name", _tk))
                _pnl = _sig.pnl_pct
                _sell_pct_str = f"{_sig.sell_pct}%" if _sig.sell_pct > 0 else "-"
                _sell_rows.append({
                    "종목": _kr_name,
                    "매도 판단": _sig.action,
                    "긴급도": sell_urgency_label(_sig.urgency),
                    "매도 비율": _sell_pct_str,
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
        logger.warning("매도 시그널 모듈 오류: %s", _sell_module_err)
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
    def _m(val, default=0):
        """NaN-safe metric value (NaN or 0 = NaN 방지)."""
        v = val if val is not None else default
        return v if pd.notna(v) else default

    with _bc1:
        st.metric("CAGR", f"{_m(_bt.get('cagr'))*100:+.2f}%")
    with _bc2:
        st.metric("Alpha", f"{_m(_bt.get('alpha'))*100:+.2f}%")
    with _bc3:
        st.metric("Sharpe", f"{_m(_bt.get('sharpe_ratio')):.2f}")
    with _bc4:
        st.metric("MDD", f"{_m(_bt.get('max_drawdown'))*100:.2f}%")

    _bc5, _bc6, _bc7, _bc8 = st.columns(4)
    with _bc5:
        st.metric("Sortino", f"{_m(_bt.get('sortino_ratio')):.2f}")
    with _bc6:
        st.metric("IR", f"{_m(_bt.get('information_ratio')):.2f}")
    with _bc7:
        st.metric("승률", f"{_m(_bt.get('win_rate'))*100:.1f}%")
    with _bc8:
        st.metric("총 거래비용", f"{_m(_bt.get('total_cost'))*100:.3f}%")

    # 누적 수익률 차트 (시장별 필터링)
    _cum_files = sorted(_bt_metrics_path.glob(f"cumulative_{_market_code}_*.csv"), reverse=True)
    if not _cum_files and _market_code == "US":
        _cum_files = sorted(
            (p for p in _bt_metrics_path.glob("cumulative_*.csv")
             if not any(f"_{m}_" in p.stem for m in ("KR", "JP", "CN", "EU"))),
            reverse=True,
        )
    if _cum_files:
        try:
            _cum_df = pd.read_csv(_cum_files[0], index_col=0, parse_dates=True, encoding="utf-8-sig", on_bad_lines="skip")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError) as _cum_e:
            logger.warning("누적 수익률 CSV 로드 실패: %s", _cum_e)
            _cum_df = pd.DataFrame()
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


# =========================================================================
# 거래내역 분석
# =========================================================================
st.markdown("---")
st.subheader("거래내역 분석")

_trade_files = sorted(ROOT.glob("거래내역*.xlsx"))
if not _trade_files:
    st.info("거래내역 엑셀 파일이 프로젝트 루트에 없습니다. (예: 거래내역_20241201-20260308.xlsx)")
else:
    import re as _re_trade

    @st.cache_data(ttl=3600)
    def _load_trade_history(file_path: str) -> pd.DataFrame:
        """거래내역 엑셀 파싱."""
        df = pd.read_excel(file_path)
        records = []
        for _, row in df.iterrows():
            s = str(row.get("거래대금", "0")).replace(",", "")
            m = _re_trade.search(r"(\d+(?:\.\d+)?)\(\$(\d+(?:\.\d+)?)\)", s)
            if m:
                krw, usd, market = float(m.group(1)), float(m.group(2)), "US"
            else:
                try:
                    krw, usd, market = float(s), 0, "KR"
                except (ValueError, TypeError):
                    krw, usd, market = 0, 0, "KR"
            records.append({
                "date": pd.Timestamp(row["거래일자"]),
                "type": row["거래구분"],
                "name": str(row["종목명"]),
                "qty": float(row.get("거래수량", 0) or 0),
                "krw": krw,
                "usd": usd,
                "market": market,
            })
        return pd.DataFrame(records)

    _trade_file = _trade_files[-1]  # 최신 파일
    st.caption(f"데이터: {_trade_file.name}")

    try:
        _trades = _load_trade_history(str(_trade_file))
    except Exception as _te:
        st.error(f"거래내역 파싱 실패: {_te}")
        _trades = pd.DataFrame()

    if not _trades.empty:
        _buys = _trades[_trades["type"] == "구매"]
        _sells = _trades[_trades["type"] == "판매"]

        # 기본 통계
        _tc1, _tc2, _tc3, _tc4 = st.columns(4)
        with _tc1:
            st.metric("총 거래", f"{len(_trades)}건")
        with _tc2:
            st.metric("매수", f"{len(_buys)}건")
        with _tc3:
            st.metric("매도", f"{len(_sells)}건")
        with _tc4:
            _net_invest = _buys["krw"].sum() - _sells["krw"].sum()
            st.metric("순 투자금액", f"₩{_net_invest:,.0f}")

        # 종목별 집계
        from collections import defaultdict as _ddict
        _hmap = _ddict(lambda: {"buy_qty": 0, "sell_qty": 0, "buy_krw": 0, "sell_krw": 0, "market": "US"})
        for _, _t in _trades.iterrows():
            _h = _hmap[_t["name"]]
            _h["market"] = _t["market"]
            if _t["type"] == "구매":
                _h["buy_qty"] += _t["qty"]
                _h["buy_krw"] += _t["krw"]
            else:
                _h["sell_qty"] += _t["qty"]
                _h["sell_krw"] += _t["krw"]

        # 완전 매도 종목 실현 손익
        _closed = []
        for _nm, _hv in _hmap.items():
            _nq = _hv["buy_qty"] - _hv["sell_qty"]
            if abs(_nq) <= 0.001 and _hv["sell_qty"] > 0:
                _pnl = _hv["sell_krw"] - _hv["buy_krw"]
                _pnl_p = (_pnl / _hv["buy_krw"] * 100) if _hv["buy_krw"] > 0 else 0
                _closed.append({"종목": _nm, "시장": _hv["market"], "매수(₩)": _hv["buy_krw"],
                                "매도(₩)": _hv["sell_krw"], "실현손익(₩)": _pnl, "수익률(%)": round(_pnl_p, 1)})

        if _closed:
            _closed_df = pd.DataFrame(_closed).sort_values("실현손익(₩)")
            _winners = _closed_df[_closed_df["실현손익(₩)"] > 0]
            _losers = _closed_df[_closed_df["실현손익(₩)"] < 0]

            _rc1, _rc2, _rc3, _rc4 = st.columns(4)
            with _rc1:
                _total_realized = _closed_df["실현손익(₩)"].sum()
                st.metric("총 실현 손익", f"₩{_total_realized:+,.0f}",
                          delta_color="normal" if _total_realized >= 0 else "inverse")
            with _rc2:
                _wr = len(_winners) / len(_closed_df) * 100 if len(_closed_df) > 0 else 0
                st.metric("승률", f"{_wr:.0f}%")
            with _rc3:
                st.metric("수익 합계", f"₩{_winners['실현손익(₩)'].sum():+,.0f}")
            with _rc4:
                st.metric("손실 합계", f"₩{_losers['실현손익(₩)'].sum():+,.0f}")

            # 실현 손익 테이블
            _show_closed = _closed_df.copy()
            _show_closed["매수(₩)"] = _show_closed["매수(₩)"].apply(lambda x: f"₩{x:,.0f}")
            _show_closed["매도(₩)"] = _show_closed["매도(₩)"].apply(lambda x: f"₩{x:,.0f}")
            _show_closed["실현손익(₩)"] = _show_closed["실현손익(₩)"].apply(lambda x: f"₩{x:+,.0f}")
            _show_closed["수익률(%)"] = _show_closed["수익률(%)"].apply(lambda x: f"{x:+.1f}%")
            st.dataframe(_show_closed, hide_index=True, height=400)

        # 월별 거래 추이 차트
        st.markdown("**월별 거래 추이**")
        _trades["month"] = _trades["date"].dt.to_period("M").astype(str)
        _monthly_buy = _buys.groupby(_buys["date"].dt.to_period("M").astype(str))["krw"].sum()
        _monthly_sell = _sells.groupby(_sells["date"].dt.to_period("M").astype(str))["krw"].sum()
        _monthly_df = pd.DataFrame({"매수": _monthly_buy, "매도": _monthly_sell}).fillna(0)
        st.bar_chart(_monthly_df)

