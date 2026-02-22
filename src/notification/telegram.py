"""텔레그램 봇을 통한 스크리닝 결과 알림 모듈.

사용법:
  1. .env 파일에 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 설정
  2. send_screening_alert() 호출 → TOP 30 + 배당 ETF + 보유 종목 알림 전송
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
import urllib.parse
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

MAX_MSG_LEN = 4096  # 텔레그램 메시지 최대 길이


def _send_message(text: str, parse_mode: str = "HTML") -> bool:
    """텔레그램 메시지를 전송한다."""
    if not BOT_TOKEN or not CHAT_ID:
        logger.warning("텔레그램 설정 없음 (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": parse_mode,
    }).encode("utf-8")

    try:
        req = urllib.request.Request(url, data=data)
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            if result.get("ok"):
                return True
            logger.error("텔레그램 API 오류: %s", result)
            return False
    except Exception as e:
        logger.error("텔레그램 전송 실패: %s", e)
        return False


def _split_and_send(text: str) -> bool:
    """긴 메시지를 나눠서 전송한다."""
    if len(text) <= MAX_MSG_LEN:
        return _send_message(text)

    chunks = []
    lines = text.split("\n")
    current = ""
    for line in lines:
        if len(current) + len(line) + 1 > MAX_MSG_LEN:
            chunks.append(current)
            current = line
        else:
            current = current + "\n" + line if current else line
    if current:
        chunks.append(current)

    success = True
    for chunk in chunks:
        if not _send_message(chunk):
            success = False
    return success


def _upside_label(score: float) -> str:
    """종합점수 → 상승 가능성 등급."""
    if score >= 65:
        return "매우 높음"
    elif score >= 60:
        return "높음"
    elif score >= 55:
        return "보통"
    elif score >= 50:
        return "낮음"
    return "매우 낮음"


def _buy_timing_label(ts) -> str:
    """가격 시계열 → 매수 타이밍 라벨."""
    if len(ts) < 20:
        return "판단 불가"

    current = float(ts.iloc[-1])

    # RSI(14)
    delta = ts.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    _gain_val = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
    _loss_val = float(loss.iloc[-1]) if pd.notna(loss.iloc[-1]) else 0.0
    rs = _gain_val / _loss_val if _loss_val != 0 else 100
    rsi = 100 - (100 / (1 + rs))

    # 20일 이동평균
    _ma20_raw = ts.rolling(20).mean().iloc[-1]
    ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current
    pct_ma20 = (current / ma20 - 1) * 100 if ma20 != 0 else 0.0

    # 최근 5일 추세
    _base_recent = float(ts.iloc[-min(5, len(ts))])
    recent = (current / _base_recent - 1) * 100 if abs(_base_recent) > 1e-10 else 0.0

    # 1주 평균 대비
    avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
    pct_1w = (current / avg_1w - 1) * 100 if abs(avg_1w) > 1e-10 else 0.0

    score = 0
    if rsi <= 30:
        score += 2
    elif rsi <= 45:
        score += 1
    elif rsi >= 70:
        score -= 2
    elif rsi >= 60:
        score -= 1

    if pct_ma20 < -3:
        score += 1
    elif pct_ma20 > 5:
        score -= 1

    if -5 < recent < -1:
        score += 1
    elif recent < -5:
        score -= 1

    if pct_1w < -2:
        score += 1

    if score >= 2:
        return "지금 매수"
    elif score >= 1:
        return "매수 괜찮음"
    elif score == 0:
        return "중립"
    elif score >= -1:
        return "조금 대기"
    return "대기 권장"


def _fetch_etf_timings() -> list[tuple[str, str, str]]:
    """배당 ETF 목록의 매수 타이밍을 계산하여 (기업명, 티커, 타이밍) 리스트를 반환."""
    import yfinance as yf

    etf_list = {
        "SCHD": "슈왑 미국 배당",
        "VYM": "뱅가드 고배당",
        "HDV": "iShares 고배당",
        "DVY": "iShares 셀렉트 배당",
        "SPYD": "SPDR 고배당",
        "VIG": "뱅가드 배당 성장",
        "DGRO": "iShares 배당 성장",
        "NOBL": "ProShares 배당 귀족",
        "SDY": "SPDR 배당 귀족",
        "DIVO": "Amplify 배당 인컴",
        "JEPI": "JP모건 프리미엄 인컴",
        "JEPQ": "JP모건 나스닥 인컴",
        "QYLD": "Global X 나스닥 커버드콜",
        "XYLD": "Global X S&P500 커버드콜",
        "DGRW": "WisdomTree 배당 성장",
        "FDL": "First Trust 고배당",
        "SPHD": "Invesco 고배당 저변동",
        "LVHD": "Legg Mason 저변동 고배당",
        "CDC": "VictoryShares 배당 가속",
        "RDVY": "First Trust 배당 상승",
    }

    tickers = list(etf_list.keys())
    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False)["Close"]
    except Exception:
        return []

    results = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        # 배당수익률 + 변동성 기반 간이 점수로 정렬
        try:
            info = yf.Ticker(tk).info
        except Exception:
            continue

        div_yield = info.get("yield") or info.get("dividendYield") or 0
        beta = info.get("beta3Year") or info.get("beta") or 0
        daily_ret = ts.pct_change().dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0
        ret_3m = (float(ts.iloc[-1]) / float(ts.iloc[0]) - 1) * 100

        etf_score = 0
        etf_score += min(div_yield * 100 * 5, 30)
        etf_score += max(0, 30 - vol * 100)
        etf_score += min(max(ret_3m, 0) * 2, 20)
        if beta and beta < 1.0:
            etf_score += 10
        if beta and beta > 1.3:
            etf_score -= 10

        timing = _buy_timing_label(ts)
        results.append((etf_list[tk], tk, timing, etf_score))

    results.sort(key=lambda x: x[3], reverse=True)
    return [(name, tk, timing) for name, tk, timing, _ in results]


def _fetch_kr_etf_timings() -> list[tuple[str, str, str]]:
    """한국 배당 ETF 목록의 매수 타이밍을 계산하여 (기업명, 티커, 타이밍) 리스트를 반환."""
    import yfinance as yf

    etf_path = PROJECT_ROOT / "config" / "korean_etfs.yaml"
    if not etf_path.exists():
        return []

    with open(etf_path, encoding="utf-8") as f:
        etf_cfg = yaml.safe_load(f)

    etf_list = {e["ticker"]: e["name"] for e in etf_cfg.get("etfs", [])}
    tickers = list(etf_list.keys())

    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False)["Close"]
    except Exception:
        return []

    # 배당수익률 직접 계산 (info에 yield/dividendYield 없는 한국 ETF 대응)
    div_yield_map: dict[str, float] = {}
    for tk in tickers:
        try:
            divs = yf.Ticker(tk).dividends
            if len(divs) > 0:
                one_year_ago = pd.Timestamp.now(tz="Asia/Seoul") - pd.Timedelta(days=365)
                recent = divs[divs.index >= one_year_ago]
                total_div = recent.sum()
                price_now = prices[tk].dropna().iloc[-1] if tk in prices.columns else 0
                if price_now > 0:
                    div_yield_map[tk] = total_div / float(price_now)
        except Exception:
            pass

    results = []
    for tk in tickers:
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        div_yield = div_yield_map.get(tk, 0)
        daily_ret = ts.pct_change().dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0
        ret_3m = (float(ts.iloc[-1]) / float(ts.iloc[0]) - 1) * 100

        etf_score = 0
        etf_score += min(div_yield * 100 * 5, 30)
        etf_score += max(0, 30 - vol * 100)
        etf_score += min(max(ret_3m, 0) * 2, 20)

        timing = _buy_timing_label(ts)
        results.append((etf_list[tk], tk, timing, etf_score))

    results.sort(key=lambda x: x[3], reverse=True)
    return [(name, tk, timing) for name, tk, timing, _ in results]


_INDUSTRY_BENCH = {
    "Aerospace & Defense":              {"pe": 45, "roe": 0.12, "margin": 0.09, "de": 75, "rev_g": 0.05, "earn_g": 0.07},
    "Semiconductors":                   {"pe": 38, "roe": 0.15, "margin": 0.18, "de": 30, "rev_g": 0.12, "earn_g": 0.15},
    "Consumer Electronics":             {"pe": 30, "roe": 0.25, "margin": 0.20, "de": 60, "rev_g": 0.08, "earn_g": 0.10},
    "Software - Application":           {"pe": 45, "roe": 0.15, "margin": 0.18, "de": 35, "rev_g": 0.15, "earn_g": 0.15},
    "Software - Infrastructure":        {"pe": 50, "roe": 0.12, "margin": 0.15, "de": 40, "rev_g": 0.18, "earn_g": 0.18},
    "Drug Manufacturers - General":     {"pe": 22, "roe": 0.18, "margin": 0.20, "de": 60, "rev_g": 0.07, "earn_g": 0.08},
    "Biotechnology":                    {"pe": 30, "roe": 0.10, "margin": 0.10, "de": 50, "rev_g": 0.10, "earn_g": 0.12},
    "Drug Manufacturers - Specialty & Generic": {"pe": 15, "roe": 0.12, "margin": 0.12, "de": 55, "rev_g": 0.05, "earn_g": 0.06},
    "Insurance - Property & Casualty":  {"pe": 13, "roe": 0.12, "margin": 0.09, "de": 30, "rev_g": 0.06, "earn_g": 0.08},
    "Insurance - Diversified":          {"pe": 14, "roe": 0.15, "margin": 0.12, "de": 50, "rev_g": 0.06, "earn_g": 0.08},
    "Asset Management":                 {"pe": 16, "roe": 0.14, "margin": 0.22, "de": 40, "rev_g": 0.06, "earn_g": 0.08},
    "Credit Services":                  {"pe": 14, "roe": 0.18, "margin": 0.20, "de": 60, "rev_g": 0.08, "earn_g": 0.10},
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


def _holding_score(ts, pnl_pct: float, fund_info: dict) -> int:
    """보유 종목 통합 점수 — 섹터 상대 펀더멘탈 + 기술적 + 수익률."""
    score = 0

    # 1) 섹터 상대 펀더멘탈
    industry = fund_info.get("industry", "")
    sector = fund_info.get("sector", "")
    bench = _INDUSTRY_BENCH.get(industry) or _SECTOR_BENCH.get(sector) or _MARKET_BENCH

    pe = fund_info.get("forwardPE") or fund_info.get("forwardPe") or fund_info.get("trailingPE") or fund_info.get("trailingPe")
    if pe and pe > 0 and bench["pe"] > 0:
        ratio = pe / bench["pe"]
        if ratio < 0.65:
            score += 2
        elif ratio < 1.0:
            score += 1
        elif ratio > 1.5:
            score -= 1

    roe = fund_info.get("returnOnEquity")
    if roe is not None and bench["roe"] > 0:
        if roe < 0:
            score -= 1
        else:
            ratio = roe / bench["roe"]
            if ratio > 1.5:
                score += 2
            elif ratio > 1.0:
                score += 1
            elif ratio < 0.5:
                score -= 1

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

    dte = fund_info.get("debtToEquity")
    if dte is not None and bench["de"] > 0:
        ratio = dte / bench["de"]
        if ratio < 0.6:
            score += 1
        elif ratio > 1.8:
            score -= 1

    rev_g = fund_info.get("revenueGrowth")
    if rev_g is not None:
        diff = rev_g - bench["rev_g"]
        if diff > 0.10:
            score += 1
        elif diff < -0.10:
            score -= 1

    earn_g = fund_info.get("earningsGrowth")
    if earn_g is not None:
        diff = earn_g - bench["earn_g"]
        if diff > 0.10:
            score += 1
        elif diff < -0.15:
            score -= 1

    # 2) 기술적 타이밍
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
        pct_from_ma20 = (current / ma20 - 1) * 100 if abs(ma20) > 1e-10 else 0.0
        _base_5d = float(ts.iloc[-5]) if len(ts) >= 5 and pd.notna(ts.iloc[-5]) and abs(float(ts.iloc[-5])) > 1e-10 else current
        recent_trend = (current / _base_5d - 1) * 100
        avg_1w = float(ts.iloc[-5:].mean())
        pct_from_1w = (current / avg_1w - 1) * 100 if abs(avg_1w) > 1e-10 else 0.0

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

    return score


def _fetch_holdings_alerts(market: str = "US") -> tuple[list[str], list[str]]:
    """보유 종목 평가 → (적극 추가 매수 목록, 손절 검토 목록)."""
    import yfinance as yf

    holdings_path = PROJECT_ROOT / "config" / "my_holdings.yaml"
    if not holdings_path.exists():
        return [], []

    _key = "holdings_kr" if market == "KR" else "holdings"
    with open(holdings_path, encoding="utf-8") as f:
        holdings = (yaml.safe_load(f) or {}).get(_key, [])
    if not holdings:
        return [], []

    tickers = [h["ticker"] for h in holdings]
    try:
        prices = yf.download(tickers, period="6mo", auto_adjust=True, progress=False)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])
    except Exception:
        return [], []

    # 환율 (KR 시장은 환율 변환 불필요)
    if market == "KR":
        fx = 1.0
    else:
        try:
            fx = float(yf.Ticker("USDKRW=X").history(period="1d")["Close"].iloc[-1])
        except Exception:
            fx = 1400.0

    aggressive_buy = []  # score >= 5
    stop_loss = []       # score <= -3

    for h in holdings:
        tk = h["ticker"]
        nm = h["name"]
        shares = h["shares"]
        cost_krw = h.get("cost_krw", 0)

        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 5:
            continue

        current = float(ts.iloc[-1])
        cost_per_share = cost_krw / shares / fx if shares > 0 and fx > 0 and cost_krw > 0 else current
        pnl_pct = (current / cost_per_share - 1) * 100

        try:
            fund_info = yf.Ticker(tk).info
        except Exception:
            fund_info = {}

        s = _holding_score(ts, pnl_pct, fund_info)

        if s >= 5:
            aggressive_buy.append(f"{nm}({tk})")
        elif s <= -3:
            stop_loss.append(f"{nm}({tk})")

    return aggressive_buy, stop_loss


def send_screening_alert(market: str = "US") -> bool:
    """파이프라인 완료 후 TOP 30 + 배당 ETF + 보유 종목 알림을 텔레그램으로 전송한다."""
    import yfinance as yf

    output_dir = PROJECT_ROOT / "output"

    # 메타 로드 (시장별 파일, US fallback)
    meta_path = output_dir / f"meta_{market}.json"
    if not meta_path.exists() and market == "US":
        meta_path = output_dir / "meta.json"
    if not meta_path.exists():
        logger.warning("meta_%s.json 없음 — 알림 건너뜀", market)
        return False

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    # 최신 스크리닝 파일 (시장별)
    csvs = sorted(output_dir.glob(f"screening_{market}_*.csv"))
    if not csvs and market == "US":
        csvs = sorted(
            p for p in output_dir.glob("screening_*.csv")
            if not any(f"_{m}_" in p.stem for m in ("KR", "JP", "CN", "EU"))
        )
    if not csvs:
        logger.warning("%s 스크리닝 결과 없음", market)
        return False

    screening = pd.read_csv(csvs[-1], index_col=0)

    # 기업명 매핑
    if market == "KR":
        # KR: factors 파일의 company_name 사용 (한글명)
        factor_csvs = sorted(output_dir.glob(f"factors_{market}_*.csv"))
        kr_names = {}
        if factor_csvs:
            factors = pd.read_csv(factor_csvs[-1], index_col=0)
            if "company_name" in factors.columns:
                kr_names = factors["company_name"].to_dict()
    else:
        # US: korean_names.yaml 사용
        names_path = PROJECT_ROOT / "config" / "korean_names.yaml"
        kr_names = {}
        if names_path.exists():
            with open(names_path, encoding="utf-8") as f:
                kr_names = yaml.safe_load(f) or {}

    # 전체 분석 결과에서 상승 가능성 '매우 높음' (composite_score >= 65) 필터
    very_high = screening[screening["composite_score"] >= 65]
    logger.info("상승 가능성 '매우 높음': %d종목 → 매수 타이밍 분석 중...", len(very_high))

    # 해당 종목들의 가격 데이터로 매수 타이밍 계산
    candidates = very_high.index.tolist()
    try:
        prices = yf.download(candidates, period="3mo", auto_adjust=True, progress=False)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=candidates[0])
    except Exception:
        prices = pd.DataFrame()

    # '매우 높음' + '지금 매수' 필터 → 점수 높은 순 최대 10개
    top_filtered = []
    for ticker, row in very_high.iterrows():
        if not prices.empty and ticker in prices.columns:
            ts = prices[ticker].dropna()
            timing = _buy_timing_label(ts)
            if timing == "지금 매수":
                name = kr_names.get(ticker, ticker)
                top_filtered.append(name)
        if len(top_filtered) >= 10:
            break

    # ── 메시지 구성 ──
    updated = meta.get("last_updated", "알 수 없음")

    # 배당 ETF 중 매수 타이밍 '지금 매수'만 필터
    logger.info("배당 ETF 데이터 수집 중...")
    etf_results = _fetch_kr_etf_timings() if market == "KR" else _fetch_etf_timings()
    etf_filtered = [
        name if market == "KR" else f"{name}({tk})"
        for name, tk, timing in etf_results
        if timing == "지금 매수"
    ]

    market_label = market
    lines = [
        f"📊 <b>Quant Screener {market_label}</b>  ({updated})",
        "",
        f"<b>1. TOP 30</b> (상승 가능성 매우 높음 + 지금 매수)",
    ]

    if top_filtered:
        for i, name in enumerate(top_filtered[:10], 1):
            lines.append(f"{i}. {name}")
    else:
        lines.append("해당 종목 없음")

    lines.append("")
    lines.append(f"<b>2. 배당 ETF</b> (지금 매수)")

    if etf_filtered:
        for j, name in enumerate(etf_filtered[:10], 1):
            lines.append(f"{j}. {name}")
    else:
        lines.append("해당 종목 없음")

    # 보유 종목 알림
    logger.info("보유 종목 평가 중...")
    agg_buy, stop = _fetch_holdings_alerts(market)
    if agg_buy or stop:

        lines.append("")
        lines.append("🟢 <b>3-1. 보유 종목</b> (적극 추가 매수)")

        if agg_buy:
            for k, item in enumerate(agg_buy, 1):
                lines.append(f"{k}. {item}")
        else:
            lines.append("해당 종목 없음")

        lines.append("")
        lines.append("🔴 <b>3-2. 보유 종목</b> (손절 검토)")

        if stop:
            for k, item in enumerate(stop, 1):
                lines.append(f"{k}. {item}")
        else:
            lines.append("해당 종목 없음")

    msg = "\n".join(lines)
    logger.info("텔레그램 알림 전송 중... (%d자)", len(msg))
    return _split_and_send(msg)


def send_kr_hourly_alert() -> bool:
    """KR 장중 1시간마다 실시간 가격으로 알림을 전송한다.

    파이프라인 재실행 없이 기존 스크리닝 결과 + 실시간 가격으로 타이밍 재계산.
    """
    import yfinance as yf
    from datetime import datetime

    output_dir = PROJECT_ROOT / "output"

    # 기존 KR 스크리닝 결과 로드
    csvs = sorted(output_dir.glob("screening_KR_*.csv"))
    if not csvs:
        logger.warning("KR 스크리닝 결과 없음 — 장중 알림 건너뜀")
        return False

    screening = pd.read_csv(csvs[-1], index_col=0)

    # 기업명 매핑 (factors 파일에서)
    factor_csvs = sorted(output_dir.glob("factors_KR_*.csv"))
    kr_names = {}
    if factor_csvs:
        factors = pd.read_csv(factor_csvs[-1], index_col=0)
        if "company_name" in factors.columns:
            kr_names = factors["company_name"].to_dict()

    # 상승 가능성 '매우 높음' 필터
    very_high = screening[screening["composite_score"] >= 65]
    logger.info("[KR 장중] 상승 가능성 '매우 높음': %d종목 → 실시간 타이밍 분석...", len(very_high))

    # 실시간 가격으로 매수 타이밍 재계산
    candidates = very_high.index.tolist()
    try:
        prices = yf.download(candidates, period="3mo", auto_adjust=True, progress=False)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=candidates[0])
    except Exception:
        prices = pd.DataFrame()

    top_filtered = []
    for ticker in candidates:
        if not prices.empty and ticker in prices.columns:
            ts = prices[ticker].dropna()
            timing = _buy_timing_label(ts)
            if timing == "지금 매수":
                name = kr_names.get(ticker, ticker)
                top_filtered.append(name)
        if len(top_filtered) >= 10:
            break

    # 배당 ETF 실시간 타이밍
    logger.info("[KR 장중] 배당 ETF 타이밍 분석...")
    etf_results = _fetch_kr_etf_timings()
    etf_filtered = [
        name for name, tk, timing in etf_results
        if timing == "지금 매수"
    ]

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"📊 <b>Quant Screener KR</b>  ({now_str})",
        "",
        f"<b>1. TOP 30</b> (상승 가능성 매우 높음 + 지금 매수)",
    ]

    if top_filtered:
        for i, name in enumerate(top_filtered[:10], 1):
            lines.append(f"{i}. {name}")
    else:
        lines.append("해당 종목 없음")

    lines.append("")
    lines.append(f"<b>2. 배당 ETF</b> (지금 매수)")

    if etf_filtered:
        for j, name in enumerate(etf_filtered[:10], 1):
            lines.append(f"{j}. {name}")
    else:
        lines.append("해당 종목 없음")

    msg = "\n".join(lines)
    logger.info("[KR 장중] 텔레그램 전송 중... (%d자)", len(msg))
    return _split_and_send(msg)


def send_test_message() -> bool:
    """연결 테스트 메시지를 전송한다."""
    return _send_message("✅ Quant Screener 텔레그램 연동 성공!\n봇이 정상적으로 작동합니다.")
