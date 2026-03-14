"""텔레그램 봇을 통한 스크리닝 결과 알림 모듈.

사용법:
  1. .env 파일에 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 설정
  2. send_screening_alert() 호출 → TOP 30 + 배당 ETF + 보유 종목 알림 전송
"""

from __future__ import annotations

import html as html_mod
import json
import logging
import os
import time
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.scoring.timing import compute_timing_score, classify_buy_style
from src.scoring.holdings import compute_holding_score
from src.scoring.etf_scoring import compute_etf_score, compute_kr_etf_div_beta
from src.scoring.sell_signals import compute_sell_signals, sell_urgency_label, analyze_followup_sell

logger = logging.getLogger(__name__)


def _get_action_date(market: str = "US") -> str:
    """매매 실행 권장일을 반환한다 (장중이면 오늘, 아니면 다음 거래일).

    exchange_calendars의 date_to_session(direction='next')을 사용하여
    공휴일을 포함한 정확한 거래일을 반환한다.

    Returns:
        "MM/DD(요일)" 형식 문자열 (예: "03/09(월)")
    """
    from datetime import datetime, timedelta, timezone

    _weekday_kr = ["월", "화", "수", "목", "금", "토", "일"]
    cal_code = "XKRX" if market == "KR" else "XNYS"

    try:
        import exchange_calendars as ecals
        cal = ecals.get_calendar(cal_code)
    except Exception as e:
        logger.debug("exchange_calendars 로드 실패, 평일 기준 fallback: %s", e)
        now = datetime.now()
        d = now.date()
        while d.weekday() >= 5:
            d += timedelta(days=1)
        return f"{d.month:02d}/{d.day:02d}({_weekday_kr[d.weekday()]})"

    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()

    # 오늘이 거래일이고 장중이면 → 오늘
    try:
        _is_session = cal.is_session(pd.Timestamp(today))
    except Exception as e_cal:
        logger.debug("거래 세션 확인 실패: %s", e_cal)
        _is_session = False

    if _is_session:
        try:
            _is_open = cal.is_open_on_minute(pd.Timestamp(now_utc))
        except Exception as e_open:
            logger.debug("장중 확인 실패: %s", e_open)
            _is_open = False

        if _is_open:
            d = today
            return f"{d.month:02d}/{d.day:02d}({_weekday_kr[d.weekday()]})"

    # 장 마감 후 또는 비거래일 → 다음 거래일 (공휴일 자동 건너뜀)
    try:
        _tomorrow = today + timedelta(days=1)
        _next = cal.date_to_session(pd.Timestamp(_tomorrow), direction="next")
        d = _next.date()
    except Exception as e_next:
        logger.debug("다음 거래일 탐색 실패: %s", e_next)
        d = today + timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)

    return f"{d.month:02d}/{d.day:02d}({_weekday_kr[d.weekday()]})"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

MAX_MSG_LEN = 4096  # 텔레그램 메시지 최대 길이


def send_error_alert(market: str, error_msg: str) -> bool:
    """파이프라인 실패 시 에러 알림을 전송한다."""
    if not BOT_TOKEN or not CHAT_ID:
        return False
    text = (
        f"⚠️ <b>[{market}] 파이프라인 오류</b>\n\n"
        f"<code>{html_mod.escape(str(error_msg)[:500])}</code>\n\n"
        f"수동 확인이 필요합니다."
    )
    return _send_message(text)


def _send_message(text: str, parse_mode: str = "HTML", _retries: int = 3) -> bool:
    """텔레그램 메시지를 전송한다 (429/5xx 시 재시도)."""
    if not BOT_TOKEN or not CHAT_ID:
        logger.warning("텔레그램 설정 없음 (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": parse_mode,
    }).encode("utf-8")

    for attempt in range(_retries):
        try:
            req = urllib.request.Request(url, data=data)
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read())
                if result.get("ok"):
                    return True
                logger.error("텔레그램 API 오류: %s", result)
                return False
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = min(2 ** attempt * 3, 30)
                # 429 Retry-After 헤더/바디에서 대기 시간 추출
                if e.code == 429:
                    try:
                        body = json.loads(e.read())
                        ra = body.get("parameters", {}).get("retry_after", 0)
                        wait = max(wait, int(ra))
                    except Exception as e_body:
                        logger.debug("Retry-After 바디 파싱 실패: %s", e_body)
                    ra_header = e.headers.get("Retry-After") if e.headers else None
                    if ra_header:
                        try:
                            wait = max(wait, int(ra_header))
                        except (ValueError, TypeError):
                            pass
                logger.warning("텔레그램 HTTP %d — %d초 후 재시도 (%d/%d)",
                               e.code, wait, attempt + 1, _retries)
                time.sleep(wait)
                continue
            logger.error("텔레그램 전송 실패 (HTTP %d): %s", e.code, e)
            return False
        except urllib.error.URLError as e:
            # 네트워크 오류(timeout, DNS 실패 등) — 재시도
            wait = min(2 ** attempt * 3, 30)
            logger.warning("텔레그램 네트워크 오류 — %d초 후 재시도 (%d/%d): %s",
                           wait, attempt + 1, _retries, e)
            time.sleep(wait)
            continue
        except Exception as e:
            logger.error("텔레그램 전송 실패: %s", type(e).__name__)
            return False
    logger.error("텔레그램 전송 실패: %d회 재시도 후 포기", _retries)
    return False


def _split_and_send(text: str) -> bool:
    """긴 메시지를 나눠서 전송한다."""
    if len(text) <= MAX_MSG_LEN:
        return _send_message(text)

    chunks = []
    lines = text.split("\n")
    current = ""
    for line in lines:
        # 단일 라인이 MAX_MSG_LEN을 초과하면 강제 분할
        if len(line) > MAX_MSG_LEN:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(line), MAX_MSG_LEN):
                chunks.append(line[i:i + MAX_MSG_LEN])
        elif len(current) + len(line) + 1 > MAX_MSG_LEN:
            if current:
                chunks.append(current)
            current = line
        else:
            current = current + "\n" + line if current else line
    if current:
        chunks.append(current)

    # HTML 태그 분할 방어: 열린 태그가 닫히지 않으면 자동 보정
    safe_chunks = []
    _html_tags = ["b", "code", "i", "pre"]
    for chunk in chunks:
        for tag in _html_tags:
            open_count = chunk.count(f"<{tag}>") + chunk.count(f"<{tag} ")
            close_count = chunk.count(f"</{tag}>")
            if open_count > close_count:
                chunk += f"</{tag}>" * (open_count - close_count)
            elif close_count > open_count:
                chunk = f"<{tag}>" * (close_count - open_count) + chunk
        safe_chunks.append(chunk)

    success = True
    for i, chunk in enumerate(safe_chunks):
        if i > 0:
            time.sleep(1.5)  # Telegram rate limit 방어 (20 msg/min)
        if not _send_message(chunk):
            success = False
    return success


def _buy_timing_label(ts) -> str:
    """가격 시계열 → 매수 타이밍 라벨 (공유 모듈 위임)."""
    label, _, _, _ = compute_timing_score(ts)
    return label


def _score_etf_timings(
    etf_list: dict[str, str],
    prices: pd.DataFrame,
    div_yield_map: dict[str, float],
    beta_map: dict[str, float | None],
    rate_limit_delay: float = 0.0,
) -> list[tuple[str, str, str]]:
    """ETF 목록에 대해 매수 타이밍 + ETF 점수를 계산하고 순위를 매긴다.

    US/KR 공통 로직을 통합한 내부 헬퍼.

    Args:
        etf_list: {ticker: display_name} 매핑
        prices: 3개월 일별 종가 DataFrame
        div_yield_map: {ticker: 배당수익률(소수)} 매핑
        beta_map: {ticker: 베타값 or None} 매핑
        rate_limit_delay: N건마다 삽입할 대기(초). 0이면 대기 없음.

    Returns:
        [(기업명, 티커, 타이밍)] 리스트 (점수순 내림차순)
    """
    tickers = list(etf_list.keys())
    results = []
    for idx, tk in enumerate(tickers):
        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 20:
            continue

        div_yield = div_yield_map.get(tk, 0)
        beta = beta_map.get(tk, None)
        daily_ret = ts.pct_change(fill_method=None).dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0
        _base_price = float(ts.iloc[0])
        ret_3m = (float(ts.iloc[-1]) / _base_price - 1) * 100 if abs(_base_price) > 1e-10 else 0.0

        etf_score = compute_etf_score(div_yield, vol, ret_3m, beta)
        timing = _buy_timing_label(ts)
        results.append((etf_list[tk], tk, timing, etf_score))

        # rate limit 방어 (US ETF는 info 개별 조회 필요)
        if rate_limit_delay > 0 and (idx + 1) % 5 == 0:
            time.sleep(rate_limit_delay)

    results.sort(key=lambda x: x[3], reverse=True)
    return [(name, tk, timing) for name, tk, timing, _ in results]


def _fetch_etf_timings() -> list[tuple[str, str, str]]:
    """배당 ETF 목록의 매수 타이밍을 계산하여 (기업명, 티커, 타이밍) 리스트를 반환."""
    import yfinance as yf

    etf_path = PROJECT_ROOT / "config" / "us_dividend_etfs.yaml"
    if not etf_path.exists():
        logger.warning("config/us_dividend_etfs.yaml 없음")
        return []
    with open(etf_path, encoding="utf-8") as f:
        etf_cfg = yaml.safe_load(f) or {}
    etf_list = {e["ticker"]: e.get("name", e["ticker"]) for e in etf_cfg.get("etfs", []) if "ticker" in e}

    tickers = list(etf_list.keys())
    if not tickers:
        return []
    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False, timeout=30)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
    except Exception as e:
        logger.warning("US 배당 ETF 가격 수집 실패: %s", e)
        return []

    # US ETF: yfinance info에서 배당수익률/베타 개별 조회
    div_yield_map: dict[str, float] = {}
    beta_map: dict[str, float | None] = {}
    valid_etf_list: dict[str, str] = {}
    for idx, tk in enumerate(tickers):
        try:
            info = yf.Ticker(tk).info or {}
        except Exception as e:
            logger.debug("ETF %s info 조회 실패: %s", tk, e)
            continue
        _dy = info.get("yield")
        div_yield_map[tk] = _dy if _dy is not None else (info.get("dividendYield") or 0)
        _b3 = info.get("beta3Year")
        _b1 = info.get("beta")
        beta_map[tk] = _b3 if _b3 is not None else (_b1 if _b1 is not None else None)
        valid_etf_list[tk] = etf_list[tk]
        if (idx + 1) % 5 == 0:
            time.sleep(0.5)

    return _score_etf_timings(valid_etf_list, prices, div_yield_map, beta_map)


def _fetch_kr_etf_timings() -> list[tuple[str, str, str]]:
    """한국 배당 ETF 목록의 매수 타이밍을 계산하여 (기업명, 티커, 타이밍) 리스트를 반환."""
    import yfinance as yf

    etf_path = PROJECT_ROOT / "config" / "korean_etfs.yaml"
    if not etf_path.exists():
        return []

    with open(etf_path, encoding="utf-8") as f:
        etf_cfg = yaml.safe_load(f) or {}

    etf_list = {e["ticker"]: e.get("name", e["ticker"]) for e in etf_cfg.get("etfs", []) if "ticker" in e}
    tickers = list(etf_list.keys())
    if not tickers:
        return []

    try:
        prices = yf.download(tickers, period="3mo", auto_adjust=True, progress=False, timeout=30)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(tickers[0])
    except Exception as e:
        logger.warning("KR 배당 ETF 가격 수집 실패: %s", e)
        return []

    # KR ETF: 배당수익률 + 베타 직접 계산 (공유 모듈 위임)
    div_yield_map, beta_map = compute_kr_etf_div_beta(tickers, prices)

    return _score_etf_timings(etf_list, prices, div_yield_map, beta_map)


def _holding_score(ts, pnl_pct: float, fund_info: dict) -> int:
    """보유 종목 통합 점수 (공유 모듈 위임)."""
    return compute_holding_score(ts, pnl_pct, fund_info)


def _fetch_holdings_combined(market: str = "US") -> tuple[list[str], list[str], list[dict], list[dict]]:
    """보유 종목 통합 분석 → (적극 추가 매수, _unused, 매도/손절 시그널, 미실행 매도 후속 분석).

    가격 데이터를 1회만 다운로드하여 추가 매수 평가와 매도 시그널을 동시에 분석한다.
    두 번째 반환값(stop_loss_list)은 하위 호환을 위해 빈 리스트로 유지.
    네 번째 반환값: 이전 실행에서 매도 시그널이 발생했으나 미실행된 종목의 후속 분석.
    """
    import yfinance as yf

    holdings_path = PROJECT_ROOT / "config" / "my_holdings.yaml"
    if not holdings_path.exists():
        return [], [], [], []

    _key = "holdings_kr" if market == "KR" else "holdings"
    try:
        with open(holdings_path, encoding="utf-8") as f:
            holdings = (yaml.safe_load(f) or {}).get(_key, [])
    except Exception as e:
        logger.warning("my_holdings.yaml 파싱 실패 — 보유 종목 분석 건너뜀: %s", e)
        return [], [], [], []
    if not holdings:
        return [], [], [], []

    # ── 이전 pending_sells 로드 ──
    _pending_path = PROJECT_ROOT / "output" / f"pending_sells_{market}.json"
    _prev_pending: list[dict] = []
    if _pending_path.exists():
        try:
            with open(_pending_path, encoding="utf-8") as f:
                _prev_pending = json.load(f)
        except Exception as e:
            logger.debug("pending_sells 로드 실패: %s", e)
    _prev_pending_map: dict[str, dict] = {p["ticker"]: p for p in _prev_pending if "ticker" in p}

    # 매도 설정 로드
    settings_path = PROJECT_ROOT / "config" / "settings.yaml"
    sell_cfg = None
    if settings_path.exists():
        with open(settings_path, encoding="utf-8") as f:
            sell_cfg = (yaml.safe_load(f) or {}).get("sell_signals")

    # 레짐별 손절 기준 반영 (meta JSON에서 로드)
    _regime_name = ""
    _meta_path = PROJECT_ROOT / "output" / f"meta_{market}.json"
    if _meta_path.exists():
        try:
            with open(_meta_path, encoding="utf-8") as f:
                _meta = json.load(f)
            _regime_adj = (_meta.get("regime") or {}).get("adjustments") or {}
            _regime_stop = _regime_adj.get("stop_loss_pct")
            if _regime_stop is not None:
                if sell_cfg is None:
                    sell_cfg = {}
                sell_cfg["stop_loss_pct"] = _regime_stop
                logger.debug("레짐 손절 기준 적용: %.1f%%", _regime_stop)
            _regime_name = (_meta.get("regime") or {}).get("regime", "")
        except Exception as e:
            logger.debug("레짐 meta 로드 실패: %s", e)

    tickers = [h.get("ticker", "") for h in holdings if h.get("ticker")]
    if not tickers:
        return [], [], [], []
    try:
        prices = yf.download(tickers, period="1y", auto_adjust=True, progress=False, timeout=30)["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])
    except Exception as e:
        logger.warning("보유종목 가격 다운로드 실패 (%s): %s", market, e)
        return [], [], [], []

    # 건전성 체크리스트용 데이터 로드 (screening, factors, trend)
    _market_code = "KR" if market == "KR" else "US"
    _output_dir = PROJECT_ROOT / "output"
    _screening_tickers: set[str] | None = None
    _factors_map: dict[str, dict] = {}
    _trend_map: dict[str, dict] = {}
    try:
        _scr_files = sorted(_output_dir.glob(f"screening_{_market_code}_*.csv"), reverse=True)
        if _scr_files:
            _scr_df = pd.read_csv(_scr_files[0], encoding="utf-8-sig")
            if _scr_df.columns.empty:
                raise ValueError("screening CSV 컬럼 없음")
            _tcol = "ticker" if "ticker" in _scr_df.columns else _scr_df.columns[0]
            _screening_tickers = set(_scr_df[_tcol].astype(str).tolist())
    except Exception as e:
        logger.debug("체크리스트 screening 로드 실패: %s", e)
    try:
        _fac_files = sorted(_output_dir.glob(f"factors_{_market_code}_*.csv"), reverse=True)
        if _fac_files:
            _fac_df = pd.read_csv(_fac_files[0], encoding="utf-8-sig")
            if _fac_df.columns.empty:
                raise ValueError("factors CSV 컬럼 없음")
            _tcol = "ticker" if "ticker" in _fac_df.columns else _fac_df.columns[0]
            _fac_df[_tcol] = _fac_df[_tcol].astype(str)
            _factors_map = _fac_df.set_index(_tcol).to_dict("index")
    except Exception as e:
        logger.debug("체크리스트 factors 로드 실패: %s", e)
    try:
        _trend_files = sorted(_output_dir.glob(f"trend_analysis_{_market_code}_*.csv"), reverse=True)
        if _trend_files:
            _trend_df = pd.read_csv(_trend_files[0], encoding="utf-8-sig")
            if _trend_df.columns.empty:
                raise ValueError("trend CSV 컬럼 없음")
            _tcol = "ticker" if "ticker" in _trend_df.columns else _trend_df.columns[0]
            _trend_df[_tcol] = _trend_df[_tcol].astype(str)
            _trend_map = _trend_df.set_index(_tcol).to_dict("index")
    except Exception as e:
        logger.debug("체크리스트 trend 로드 실패: %s", e)

    if market == "KR":
        fx = 1.0
    else:
        try:
            fx = float(yf.Ticker("USDKRW=X").history(period="1d", timeout=30)["Close"].iloc[-1])
        except Exception as e:
            logger.warning("USDKRW 환율 조회 실패, 기본값 1450 사용: %s", e)
            fx = 1450.0

    aggressive_buy = []
    sell_alerts = []
    _seen_tickers: set[str] = set()  # sell_alerts 중복 방지

    for h in holdings:
      try:
        tk = h.get("ticker", "")
        if not tk:
            continue
        nm = h.get("name", tk)
        shares = h.get("shares", 0)
        cost_krw = h.get("cost_krw", 0)

        if tk not in prices.columns:
            continue
        ts = prices[tk].dropna()
        if len(ts) < 5:
            continue

        current = float(ts.iloc[-1])
        # 1순위: buy_usd (증권사 평균매수가), 2순위: cost_krw/shares/fx (원화→달러 환산)
        buy_usd = h.get("buy_usd")
        if buy_usd is not None:
            cost_per_share = float(buy_usd)
        elif shares > 0 and fx > 0 and cost_krw > 0:
            cost_per_share = cost_krw / shares / fx
        else:
            cost_per_share = current
        if cost_per_share <= 0:
            pnl_pct = 0.0
        else:
            pnl_pct = round((current / cost_per_share - 1) * 100, 6)

        # 추가 매수 평가
        try:
            fund_info = yf.Ticker(tk).info or {}
        except Exception as e:
            logger.debug("보유종목 %s 펀더멘탈 조회 실패: %s", tk, e)
            fund_info = {}

        # 매도 시그널 분석 (매수 평가보다 먼저 — 매도가 매수에 우선)
        hold_days = 0
        buy_date = h.get("buy_date")
        if buy_date:
            try:
                hold_days = (pd.Timestamp.now() - pd.Timestamp(buy_date)).days
            except Exception as e:
                logger.debug("보유종목 %s buy_date 파싱 실패: %s", tk, e)

        # 건전성 체크리스트 데이터 조립
        _cl_data: dict = {"ticker": tk, "screening_tickers": _screening_tickers}
        _fac_row = _factors_map.get(tk, {})
        _trend_row = _trend_map.get(tk, {})
        _eps_val = _fac_row.get("eps_growth_yoy")
        if _eps_val is not None:
            _cl_data["eps_growth_yoy"] = _eps_val
        _ma200_val = _trend_row.get("above_ma200")
        if _ma200_val is not None:
            _cl_data["above_ma200"] = bool(_ma200_val)
        _ep_val = _fac_row.get("earnings_proximity")
        if _ep_val is not None:
            _cl_data["earnings_proximity"] = _ep_val

        sig = compute_sell_signals(ts, cost_per_share, hold_days=hold_days, config=sell_cfg, checklist_data=_cl_data, regime=_regime_name)
        if sig.urgency >= 5:
            sell_alerts.append({
                "name": nm,
                "ticker": tk,
                "action": sig.action,
                "urgency": sig.urgency,
                "label": sell_urgency_label(sig.urgency),
                "pnl_pct": sig.pnl_pct,
                "reasons": sig.reasons[:3],
                "sell_pct": sig.sell_pct,
            })
            _seen_tickers.add(tk)

        # 추가 매수 평가 (매도 시그널 urgency >= 3이면 매수 추천 억제)
        s = _holding_score(ts, pnl_pct, fund_info)
        if sig.urgency >= 3:
            # 매도 시그널 활성 → 매수 추천 불가, 손절 검토로 전환
            if (s <= -3 or sig.urgency >= 5) and tk not in _seen_tickers:
                sell_alerts.append({
                    "name": nm,
                    "ticker": tk,
                    "action": "손절 검토",
                    "urgency": sig.urgency,
                    "label": sell_urgency_label(sig.urgency),
                    "pnl_pct": sig.pnl_pct,
                    "reasons": sig.reasons[:3],
                })
                _seen_tickers.add(tk)
        elif s >= 5:
            # 매수 타이밍이 "지금 매수"인 경우만 추천
            _buy_timing = _buy_timing_label(ts)
            if _buy_timing == "지금 매수":
                aggressive_buy.append(
                    f"{html_mod.escape(nm)}({html_mod.escape(tk)})"
                )
        elif s <= -3:
            if tk not in _seen_tickers:
                sell_alerts.append({
                    "name": nm,
                    "ticker": tk,
                    "action": "손절 검토",
                    "urgency": max(sig.urgency, 1),
                    "label": "손절 검토",
                    "pnl_pct": pnl_pct,
                    "reasons": sig.reasons[:3] if sig.reasons else ["보유 점수 낮음"],
                })
                _seen_tickers.add(tk)
      except Exception as e:
        _tk = h.get("ticker", "?") if isinstance(h, dict) else "?"
        logger.warning("보유종목 %s 분석 중 오류 (건너뜀): %s", _tk, e)

    sell_alerts.sort(key=lambda x: -x["urgency"])

    # ── 미실행 매도 후속 분석 ──
    # 이전 실행에서 전량 매도 시그널이 발생했으나 아직 보유 중인 종목 분석
    followup_alerts: list[dict] = []
    _current_sell_tickers = {sa["ticker"] for sa in sell_alerts}
    _holding_tickers = {h.get("ticker", "") for h in holdings}

    from datetime import datetime as _dt
    for _prev_tk, _prev_data in _prev_pending_map.items():
        # 아직 보유 중인 종목만 (매도 완료한 종목은 제외)
        if _prev_tk not in _holding_tickers:
            continue
        # 가격 데이터 확인
        if _prev_tk not in prices.columns:
            continue
        _ts = prices[_prev_tk].dropna()
        if len(_ts) < 5:
            continue

        # 원래 보유 종목에서 cost 정보 추출
        _h_match = next((h for h in holdings if h.get("ticker") == _prev_tk), None)
        if not _h_match:
            continue
        _buy_usd = _h_match.get("buy_usd")
        _shares = _h_match.get("shares", 0)
        _cost_krw = _h_match.get("cost_krw", 0)
        if _buy_usd is not None:
            _cost_per = float(_buy_usd)
        elif _shares > 0 and fx > 0 and _cost_krw > 0:
            _cost_per = _cost_krw / _shares / fx
        else:
            _cost_per = float(_ts.iloc[-1])

        _fu = analyze_followup_sell(
            _ts,
            _cost_per,
            prev_signal_date=_prev_data.get("date", ""),
            prev_pnl_pct=float(_prev_data.get("pnl_pct", 0)),
            prev_reasons=_prev_data.get("reasons", []),
            config=sell_cfg,
        )
        followup_alerts.append({
            "ticker": _prev_tk,
            "name": _prev_data.get("name", _prev_tk),
            "prev_date": _prev_data.get("date", ""),
            "prev_action": _prev_data.get("action", "전량 매도"),
            "prev_pnl_pct": _prev_data.get("pnl_pct", 0),
            **_fu,
        })

    # ── 현재 sell_alerts를 pending_sells로 저장 ──
    # 전량 매도 / 손절 검토 등 urgency >= 3인 시그널만 저장
    _today_str = _dt.now().strftime("%Y-%m-%d")
    _new_pending = []
    for sa in sell_alerts:
        if sa.get("urgency", 0) >= 3:
            _new_pending.append({
                "ticker": sa["ticker"],
                "name": sa["name"],
                "action": sa["action"],
                "urgency": sa["urgency"],
                "pnl_pct": sa.get("pnl_pct", 0),
                "reasons": sa.get("reasons", []),
                "date": _today_str,
            })
    # 이전 pending에서 아직 보유 중이고 현재 sell_alerts에 없는 종목도 유지
    for _prev_tk, _prev_data in _prev_pending_map.items():
        if _prev_tk in _holding_tickers and _prev_tk not in _current_sell_tickers:
            _new_pending.append(_prev_data)

    try:
        import tempfile
        _fd, _tmp = tempfile.mkstemp(dir=str(PROJECT_ROOT / "output"), suffix=".json")
        with os.fdopen(_fd, "w", encoding="utf-8") as f:
            json.dump(_new_pending, f, ensure_ascii=False, indent=2)
        os.replace(_tmp, str(_pending_path))
        logger.debug("pending_sells 저장: %d건", len(_new_pending))
    except Exception as e:
        logger.debug("pending_sells 저장 실패: %s", e)

    return aggressive_buy, [], sell_alerts, followup_alerts


def send_screening_alert(market: str = "US") -> bool:
    """파이프라인 완료 후 TOP 30 + 배당 ETF + 보유 종목 알림을 텔레그램으로 전송한다."""
    # 토큰 미설정 시 조기 종료 (불필요한 yfinance 호출 방지)
    if not BOT_TOKEN or not CHAT_ID:
        logger.warning("텔레그램 설정 없음 — 알림 건너뜀")
        return False

    import yfinance as yf

    output_dir = PROJECT_ROOT / "output"

    # 메타 로드 (시장별 파일, US fallback)
    meta_path = output_dir / f"meta_{market}.json"
    if not meta_path.exists() and market == "US":
        meta_path = output_dir / "meta.json"
    if not meta_path.exists():
        logger.info("meta_%s.json 없음 — 알림 건너뜀 (첫 실행 시 정상)", market)
        return False

    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error("meta_%s.json 파싱 실패: %s", market, e)
        return False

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

    try:
        screening = pd.read_csv(csvs[-1], index_col=0, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        logger.error("스크리닝 CSV 파싱 실패: %s", e)
        return False

    # 기업명 매핑
    if market == "KR":
        # KR: factors 파일의 company_name 사용 (한글명)
        factor_csvs = sorted(output_dir.glob(f"factors_{market}_*.csv"))
        kr_names = {}
        if factor_csvs:
            try:
                factors = pd.read_csv(factor_csvs[-1], index_col=0, encoding="utf-8-sig")
                if "company_name" in factors.columns:
                    kr_names = factors["company_name"].to_dict()
            except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
                logger.warning("팩터 CSV 파싱 실패 (기업명 없음): %s", e)
    else:
        # US: korean_names.yaml 사용
        names_path = PROJECT_ROOT / "config" / "korean_names.yaml"
        kr_names = {}
        if names_path.exists():
            with open(names_path, encoding="utf-8") as f:
                kr_names = yaml.safe_load(f) or {}

    # composite_score 컬럼 없으면 알림 불가
    if "composite_score" not in screening.columns:
        logger.error("스크리닝 CSV에 composite_score 컬럼 없음 — 알림 건너뜀")
        return False

    # 전체 분석 결과에서 상승 가능성 '높음' 이상 (composite_score >= 60) 필터
    high_upside = screening[screening["composite_score"] >= 60]
    logger.info("상승 가능성 '높음' 이상: %d종목 → 매수 타이밍 분석 중...", len(high_upside))

    # 해당 종목들의 가격 데이터로 매수 타이밍 계산
    candidates = high_upside.index.tolist()
    if not candidates:
        prices = pd.DataFrame()
    else:
        try:
            prices = yf.download(candidates, period="3mo", auto_adjust=True, progress=False, timeout=30)["Close"]
            if isinstance(prices, pd.Series):
                prices = prices.to_frame(name=candidates[0])
        except Exception as e:
            logger.warning("Top 30 candidate 가격 수집 실패: %s", e)
            prices = pd.DataFrame()

    # '높음 이상' + '지금 매수' 타이밍만 필터 → 점수 높은 순 최대 10개
    top_buy_now = []
    for ticker, row in high_upside.iterrows():
        if not prices.empty and ticker in prices.columns:
            ts = prices[ticker].dropna()
            timing = _buy_timing_label(ts)
            if timing != "지금 매수":
                continue
            name = kr_names.get(ticker, ticker)

            # 투자 스타일 분류
            _fs = {}
            for _fk in ("score_quality", "score_value", "score_momentum", "score_growth", "score_risk"):
                if _fk in row.index and pd.notna(row[_fk]):
                    _fs[_fk] = float(row[_fk])
            style, _ = classify_buy_style(ts, _fs)
            style_tag = f"[{html_mod.escape(style)}]" if style and style != "판단 불가" else ""

            # ML 예측 태그
            pred_tag = ""
            if "pred_signal" in row.index and pd.notna(row.get("pred_signal")):
                _ps = str(row["pred_signal"])
                if _ps == "매수":
                    pred_tag = "🟢"
                elif _ps == "매도":
                    pred_tag = "🔴"
                elif _ps == "중립":
                    pred_tag = "🟡"

            display_name = f"{html_mod.escape(name)} {style_tag}" if style_tag else html_mod.escape(name)
            if pred_tag:
                display_name = f"{pred_tag} {display_name}"
            top_buy_now.append(display_name)
        if len(top_buy_now) >= 10:
            break
    top_filtered = top_buy_now[:10]

    # ── 메시지 구성 ──
    updated = meta.get("last_updated", "알 수 없음")

    # 배당 ETF 중 매수 타이밍 '지금 매수' 종목만 필터
    logger.info("배당 ETF 데이터 수집 중...")
    etf_results = _fetch_kr_etf_timings() if market == "KR" else _fetch_etf_timings()
    etf_filtered = [
        html_mod.escape(name) if market == "KR" else f"{html_mod.escape(name)}({html_mod.escape(tk)})"
        for name, tk, timing in etf_results
        if timing == "지금 매수"
    ][:10]

    market_label = market
    action_date = _get_action_date(market)
    # 데이터 수집률 경고 (50% 미만 시 알림에 표시)
    _coverage_pct = meta.get("universe_coverage_pct", 100.0)
    if not pd.notna(_coverage_pct):
        _coverage_pct = 100.0
    _coverage_warn = f" ⚠️ 데이터 수집률 {_coverage_pct:.0f}%" if _coverage_pct < 50 else ""
    # 레짐/매크로 컨텍스트
    _regime_info = meta.get("regime", {})
    _macro_info = meta.get("macro", {})
    _regime_label = _regime_info.get("label", "")
    _regime_emoji = {"상승장": "🟢", "하락장": "🔴", "횡보장": "🟡"}.get(_regime_label, "")
    _vix_val = _macro_info.get("vix_level", 0)
    _fg_val = _macro_info.get("fear_greed_value", 0)
    _regime_line = ""
    if _regime_label:
        _parts = [f"{_regime_emoji}{_regime_label}"]
        if _vix_val and pd.notna(_vix_val) and abs(float(_vix_val)) < 1e6:
            _parts.append(f"VIX {_vix_val:.1f}")
        if _fg_val and pd.notna(_fg_val) and abs(float(_fg_val)) < 1e6:
            _parts.append(f"F&amp;G {_fg_val:.0f}")
        _breadth_val = meta.get("market_breadth_pct", 0)
        if _breadth_val and pd.notna(_breadth_val) and abs(float(_breadth_val)) < 1e6:
            _parts.append(f"광폭 {_breadth_val:.0f}%")
        _regime_line = f"🌐 {' | '.join(_parts)}"

    lines = [
        f"📊 <b>Quant Screener {market_label}</b>  ({updated}){_coverage_warn}",
        f"📅 <b>실행일: {action_date}</b>",
    ]
    if _regime_line:
        lines.append(_regime_line)
    lines += [
        "",
        f"<b>1. TOP 추천</b> (지금 매수 → {action_date} 실행)",
    ]

    if top_filtered:
        for i, name in enumerate(top_filtered[:10], 1):
            lines.append(f"{i}. {name}")
    else:
        lines.append("해당 종목 없음")

    lines.append("")
    lines.append(f"<b>2. 배당 ETF</b> (지금 매수 → {action_date} 실행)")

    if etf_filtered:
        for j, name in enumerate(etf_filtered[:10], 1):
            lines.append(f"{j}. {name}")
    else:
        lines.append("해당 종목 없음")

    # 보유 종목 통합 분석 (가격 데이터 1회 다운로드)
    logger.info("보유 종목 통합 분석 중...")
    agg_buy, _unused, sell_alerts, followup_alerts = _fetch_holdings_combined(market)
    if agg_buy:
        lines.append("")
        lines.append("🟢 <b>3. 보유 종목</b> (적극 추가 매수)")
        for k, item in enumerate(agg_buy, 1):
            lines.append(f"{k}. {item}")

    if sell_alerts:
        lines.append("")
        lines.append(f"🚨 <b>4. 매도/손절</b> ({action_date} 실행)")
        _sell_display = sell_alerts[:10]
        for sa in _sell_display:
            _esc_name = html_mod.escape(sa["name"])
            _esc_tk = html_mod.escape(sa.get("ticker", ""))
            _pnl_raw = sa.get('pnl_pct', 0)
            _pnl = float(_pnl_raw) if pd.notna(_pnl_raw) and abs(float(_pnl_raw)) < 1e6 else 0.0
            _pnl_tag = "익절" if _pnl > 0 else "손절"
            _action = sa.get("action", "전량 매도")
            _sell_pct = sa.get("sell_pct", 0)
            if _action == "전량 매도":
                _label = f"{_pnl_tag} 전량 매도"
            elif _action == "일부 매도":
                _pct_str = f" {_sell_pct}%" if _sell_pct > 0 else ""
                _label = f"{_pnl_tag} 일부 매도{_pct_str} 권장"
            else:
                _label = _action
            lines.append(
                f"🔴 {_esc_name}({_esc_tk}) — "
                f"<b>{_label}</b> ({_pnl:+.1f}%)"
            )
        if len(sell_alerts) > len(_sell_display):
            lines.append(f"   ... 외 {len(sell_alerts) - len(_sell_display)}건")

    # ── 5. 미실행 매도 후속 분석 ──
    if followup_alerts:
        lines.append("")
        lines.append(f"🔔 <b>5. 미실행 매도 후속 분석</b>")
        for fu in followup_alerts[:10]:
            _esc_name = html_mod.escape(fu["name"])
            _esc_tk = html_mod.escape(fu["ticker"])
            _prev_date = fu.get("prev_date", "")
            _cur_pnl_raw = fu.get("current_pnl_pct", 0)
            _cur_pnl = float(_cur_pnl_raw) if pd.notna(_cur_pnl_raw) and abs(float(_cur_pnl_raw)) < 1e6 else 0.0
            _pnl_chg_raw = fu.get("pnl_change", 0)
            _pnl_chg = float(_pnl_chg_raw) if pd.notna(_pnl_chg_raw) and abs(float(_pnl_chg_raw)) < 1e6 else 0.0
            _advice = fu.get("advice", "즉시 매도")
            _detail = fu.get("advice_detail", "")

            if _advice == "즉시 매도":
                _icon = "🔴"
                _advice_label = "즉시 매도"
            else:
                _icon = "🟡"
                _target = fu.get("rebound_target_date", "")
                _advice_label = f"~{_target} 매도 권장" if _target else "반등 후 매도"

            lines.append(
                f"{_icon} {_esc_name}({_esc_tk}) — "
                f"<b>{_advice_label}</b> ({_cur_pnl:+.1f}%, "
                f"전회 대비 {_pnl_chg:+.1f}pp)"
            )
            if _detail:
                lines.append(f"   → {html_mod.escape(_detail)}")
        if len(followup_alerts) > 10:
            lines.append(f"   ... 외 {len(followup_alerts) - 10}건")

    # ── ML 예측 모델 성능 요약 ──
    _pred_summary_path = output_dir / f"prediction_summary_{market}.txt"
    if _pred_summary_path.exists():
        try:
            _pred_text = _pred_summary_path.read_text(encoding="utf-8").strip()
            if _pred_text:
                lines.append("")
                lines.append(html_mod.escape(_pred_text))
        except OSError:
            pass

    msg = "\n".join(lines)
    logger.info("텔레그램 알림 전송 중... (%d자)", len(msg))
    return _split_and_send(msg)


def send_test_message() -> bool:
    """연결 테스트 메시지를 전송한다."""
    return _send_message("✅ Quant Screener 텔레그램 연동 성공!\n봇이 정상적으로 작동합니다.")
