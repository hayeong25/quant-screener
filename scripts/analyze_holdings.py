"""보유 종목 12개 종합 분석 스크립트."""
from __future__ import annotations

import sys

if sys.stdout is not None:
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr is not None:
    sys.stderr.reconfigure(encoding="utf-8")
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import DEFAULT_FX_RATE_KRW

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent

# 최신 factors/screening 파일 자동 탐색
_factor_files = sorted(ROOT.glob("output/factors_*.csv"), reverse=True)
_screening_files = sorted(ROOT.glob("output/screening_*.csv"), reverse=True)
if not _factor_files or not _screening_files:
    print("output/ 디렉토리에 factors_*.csv / screening_*.csv 파일이 없습니다.")
    sys.exit(1)
factors = pd.read_csv(_factor_files[0], index_col=0, encoding="utf-8-sig", on_bad_lines="skip")
screening = pd.read_csv(_screening_files[0], index_col=0, encoding="utf-8-sig", on_bad_lines="skip")
print(f"데이터: {_factor_files[0].name}, {_screening_files[0].name}")

_holdings_path = ROOT / "config/my_holdings.yaml"
if not _holdings_path.exists():
    print("config/my_holdings.yaml 파일이 없습니다.")
    sys.exit(1)
with open(_holdings_path, encoding="utf-8") as f:
    _yaml_data = yaml.safe_load(f) or {}
    holdings = _yaml_data.get("holdings", [])
if not holdings:
    print("보유 종목이 없습니다 (holdings 키가 비어있음).")
    sys.exit(0)

def _fetch_naver_fx():
    """네이버 금융 매매기준율 스크래핑."""
    import re
    import ssl
    import urllib.request
    try:
        ctx = ssl.create_default_context()
        req = urllib.request.Request(
            "https://finance.naver.com/marketindex/",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=8, context=ctx)
        except ssl.SSLError:
            print("  SSL 인증서 검증 실패 — 비검증 모드 fallback")
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            resp = urllib.request.urlopen(req, timeout=8, context=ctx)
        html = resp.read().decode("euc-kr", errors="replace")
        values = re.findall(r'<span class="value">([0-9,]+\.[0-9]+)</span>', html)
        if values:
            return float(values[0].replace(",", ""))
    except Exception as _e:
        print(f"  네이버 환율 조회 실패: {type(_e).__name__}")
    return None

_fx_raw = yf.download("KRW=X", period="5d", progress=False, timeout=30)
fx = _fx_raw["Close"] if not _fx_raw.empty and "Close" in _fx_raw.columns else pd.Series(dtype=float)
_fx_source = _yaml_data.get("fx_source", "naver")
_fx_manual = _yaml_data.get("fx_manual")
if _fx_source == "manual" and _fx_manual is not None:
    fx_rate = float(_fx_manual)
elif _fx_source == "naver":
    _naver = _fetch_naver_fx()
    if _naver is not None:
        fx_rate = _naver
    elif len(fx) >= 2:
        fx_rate = float(fx.values.flat[-2])
        _fx_source = "prev_close(폴백)"
    else:
        fx_rate = float(fx.values.flat[-1]) if len(fx) > 0 else DEFAULT_FX_RATE_KRW
        _fx_source = "spot(폴백)"
elif _fx_source == "spot":
    fx_rate = float(fx.values.flat[-1]) if len(fx) > 0 else DEFAULT_FX_RATE_KRW
else:  # prev_close
    fx_rate = float(fx.values.flat[-2]) if len(fx) >= 2 else (float(fx.values.flat[-1]) if len(fx) > 0 else DEFAULT_FX_RATE_KRW)
print(f"환율: {fx_rate:.2f}원/$ ({_fx_source})")

def _fetch_naver_stock_prices(tickers_list):
    """네이버 증권 해외주식 API에서 최신 시세를 조회한다."""
    import json as _json
    import ssl
    import urllib.request
    result = {}
    ctx = ssl.create_default_context()
    _ssl_fallback_ctx = ssl.create_default_context()
    _ssl_fallback_ctx.check_hostname = False
    _ssl_fallback_ctx.verify_mode = ssl.CERT_NONE
    headers = {
        "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36",
        "Referer": "https://m.stock.naver.com/",
    }
    for tk in tickers_list:
        for suffix in ("", ".O", ".A"):
            code = tk + suffix
            url = f"https://api.stock.naver.com/stock/{code}/basic"
            try:
                req = urllib.request.Request(url, headers=headers)
                try:
                    resp = urllib.request.urlopen(req, timeout=5, context=ctx)
                except ssl.SSLError:
                    logger.debug("SSL fallback: %s", code)
                    resp = urllib.request.urlopen(req, timeout=5, context=_ssl_fallback_ctx)
                data = _json.loads(resp.read().decode("utf-8"))
                price_str = data.get("closePrice")
                if price_str is not None:
                    price = float(str(price_str).replace(",", ""))
                    if price > 0:
                        result[tk] = price
                        break
            except Exception as e:
                logger.debug("네이버 시세 조회 실패 (%s): %s", code, e)
                continue
    return result

tickers = [h["ticker"] for h in holdings]
if not tickers:
    print("보유 종목이 없습니다. my_holdings.yaml을 확인하세요.")
    sys.exit(0)

# 시세 소스 설정
_price_source = _yaml_data.get("price_source", "yfinance")
_naver_prices = {}
if _price_source in ("naver", "naver_yf"):
    print(f"네이버 증권 시세 조회 중... (소스: {_price_source})")
    _naver_prices = _fetch_naver_stock_prices(tickers)
    if _naver_prices:
        print(f"  네이버 시세: {len(_naver_prices)}/{len(tickers)}종목 완료")
    else:
        print("  네이버 시세 조회 실패, yfinance 폴백")

print("5년 주가 다운로드 중...")
_raw_5y = yf.download(tickers, period="5y", auto_adjust=True, progress=False, timeout=30)
if _raw_5y.empty or "Close" not in (_raw_5y.columns.get_level_values(0) if isinstance(_raw_5y.columns, pd.MultiIndex) else _raw_5y.columns):
    print("주가 데이터 다운로드 실패 (yfinance rate limit 또는 네트워크 오류)")
    import sys; sys.exit(1)
prices_5y = _raw_5y["Close"]
if isinstance(prices_5y, pd.Series):
    prices_5y = prices_5y.to_frame(tickers[0])
print()

summary_rows = []

for h in holdings:
    tk = h["ticker"]
    nm = h["name"]
    shares = h["shares"]
    cost = h["cost_krw"]

    print("=" * 95)
    print(f"  {tk} ({nm})")
    print(f"  보유: {shares}주 | 투자원금: ₩{cost:,}")
    print("=" * 95)

    # 팩터
    if tk in factors.index:
        fi = factors.loc[tk]
        print()
        print("  [ 팩터 데이터 ]")
        items = [
            ("pe_ratio", "P/E"), ("pb_ratio", "P/B"), ("ev_to_ebitda", "EV/EBITDA"),
            ("price_to_sales", "P/S"), ("fcf_yield", "FCF Yield(%)"),
            ("roe", "ROE(%)"), ("roic", "ROIC(%)"),
            ("gross_margin", "매출총이익률(%)"), ("operating_margin", "영업이익률(%)"),
            ("interest_coverage", "이자보상배율"),
            ("revenue_growth_yoy", "매출성장(%)"), ("eps_growth_yoy", "EPS성장(%)"),
            ("revenue_growth_3y_cagr", "3Y CAGR(%)"),
            ("beta", "Beta"), ("volatility_annual", "변동성"),
            ("max_drawdown", "MDD"), ("downside_volatility", "하방변동성"),
            ("rsi_14", "RSI"), ("price_momentum_12_1", "12M모멘텀(%)"),
            ("high_52w_proximity", "52주고가근접"), ("volume_momentum", "거래량모멘텀"),
        ]
        for col, label in items:
            val = fi.get(col)
            if pd.notna(val):
                if col in ("volatility_annual", "max_drawdown", "downside_volatility"):
                    print(f"    {label:<16s}: {val:.1%}")
                elif col in ("beta", "high_52w_proximity", "volume_momentum"):
                    print(f"    {label:<16s}: {val:.2f}")
                else:
                    print(f"    {label:<16s}: {val:.1f}")

    if tk in screening.index:
        s = screening.loc[tk]
        print(f"    종합점수        : {s['composite_score']:.1f} (순위 {int(s['rank'])}/{len(screening)})")
    else:
        print("    (안정형 TOP 50에 미포함)")

    # 주가
    if tk not in prices_5y.columns:
        print("    주가 데이터 없음")
        print()
        continue

    close = prices_5y[tk].dropna()
    if len(close) < 50:
        print("    주가 데이터 부족")
        print()
        continue

    # 현재가: 네이버 시세 > yfinance 종가
    _nv = _naver_prices.get(tk)
    current = _nv if (_nv is not None and pd.notna(_nv)) else float(close.iloc[-1])
    _price_tag = "네이버" if (_nv is not None and pd.notna(_nv)) else "yfinance"
    current_krw = current * fx_rate
    current_val = current * fx_rate * shares
    pnl = current_val - cost
    pnl_pct = (pnl / cost * 100) if cost > 0 else 0

    print()
    print("  [ 투자 손익 ]")
    print(f"    현재가: ${current:.2f} (₩{int(current_krw):,}) [{_price_tag}]")
    print(f"    평가금액: ₩{int(current_val):,}")
    print(f"    손익: ₩{int(pnl):,} ({pnl_pct:+.1f}%)")

    print()
    print("  [ 5년 주가 ]")
    print(f"    5Y 최저: ${close.min():.2f} ({close.idxmin().strftime('%Y-%m-%d')})")
    print(f"    5Y 최고: ${close.max():.2f} ({close.idxmax().strftime('%Y-%m-%d')})")
    _first = float(close.iloc[0])
    if _first > 0 and pd.notna(_first):
        print(f"    5Y 수익률: {(current / _first - 1) * 100:+.0f}%")
    else:
        print("    5Y 수익률: N/A")

    yearly = close.resample("YE").last()
    yr_parts = []
    for i in range(1, len(yearly)):
        yr = yearly.index[i].year
        _prev = float(yearly.iloc[i - 1])
        if _prev > 0 and pd.notna(_prev):
            ret = (yearly.iloc[i] / _prev - 1) * 100
        else:
            ret = float("nan")
        if pd.notna(ret):
            yr_parts.append(f"{yr}:{ret:+.0f}%")
        else:
            yr_parts.append(f"{yr}:N/A")
    print(f"    연도별: {' | '.join(yr_parts)}")

    # 기술적 분석
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else np.nan

    above_50 = "위" if current > ma50 else "아래"
    above_200 = "위" if pd.notna(ma200) and current > ma200 else ("아래" if pd.notna(ma200) else "-")
    gc = "예" if pd.notna(ma200) and ma50 > ma200 else "아니오"

    print()
    print("  [ 기술적 분석 ]")
    if pd.notna(ma200):
        print(f"    50일MA: ${ma50:.2f} ({above_50}) | 200일MA: ${ma200:.2f} ({above_200}) | 골든크로스: {gc}")
    else:
        print(f"    50일MA: ${ma50:.2f} ({above_50})")

    # R²
    r2 = 0
    trend_ret = 0
    ts_1y = close.iloc[-min(252, len(close)):]
    x = np.arange(len(ts_1y))
    y = ts_1y.values
    mask = ~np.isnan(y)
    if mask.sum() > 50:
        x_c, y_c = x[mask], y[mask]
        slope, intercept = np.polyfit(x_c, y_c, 1)
        y_pred = slope * x_c + intercept
        ss_res = np.sum((y_c - y_pred) ** 2)
        ss_tot = np.sum((y_c - np.mean(y_c)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        trend_ret = (slope * 252 / y_c[0]) * 100 if abs(y_c[0]) > 1e-10 else 0.0
        r2_label = "꾸준" if r2 > 0.7 else "보통" if r2 > 0.5 else "불안정"
        print(f"    R²: {r2:.2f} ({r2_label}) | 추세수익: {trend_ret:+.0f}%/년")

    pct_5y = (close <= current).mean() * 100
    print(f"    5년 백분위: {pct_5y:.0f}%")

    # 급락 이력
    cummax = close.cummax()
    dd = (close - cummax) / cummax
    dd_events = []
    in_dd = False
    dd_start = None
    for date, d in dd.items():
        if d < -0.20 and not in_dd:
            in_dd = True
            dd_start = date
        elif d > -0.05 and in_dd:
            peak = cummax.loc[dd_start]
            trough = close.loc[dd_start:date].min()
            dd_events.append(f"{dd_start.strftime('%Y-%m')} ${peak:.0f} -> ${trough:.0f} ({(trough / peak - 1) * 100:.0f}%)")
            in_dd = False
    if dd_events:
        print(f"    20%+ 급락 이력: {' | '.join(dd_events)}")
    else:
        print("    20%+ 급락 이력: 없음")

    # 종합 판단
    signals = 0
    reasons_bull = []
    reasons_bear = []

    if current > ma50:
        signals += 1; reasons_bull.append("50MA 위")
    else:
        signals -= 1; reasons_bear.append("50MA 아래")

    if pd.notna(ma200) and current > ma200:
        signals += 1; reasons_bull.append("200MA 위")
    elif pd.notna(ma200):
        signals -= 1; reasons_bear.append("200MA 아래")

    if pd.notna(ma200) and ma50 > ma200:
        signals += 1; reasons_bull.append("골든크로스")
    elif pd.notna(ma200):
        signals -= 1; reasons_bear.append("데드크로스")

    if mask.sum() > 50:
        if r2 > 0.7 and trend_ret > 0:
            signals += 1; reasons_bull.append(f"꾸준한 상승(R² {r2:.2f})")
        elif r2 < 0.3:
            signals -= 1; reasons_bear.append("추세 불안정")

    if tk in factors.index:
        beta_val = factors.loc[tk, "beta"] if "beta" in factors.columns else np.nan
        vol_val = factors.loc[tk, "volatility_annual"] if "volatility_annual" in factors.columns else np.nan
        if pd.notna(beta_val) and beta_val > 1.5:
            signals -= 1; reasons_bear.append(f"고베타({beta_val:.1f})")
        elif pd.notna(beta_val) and beta_val < 0.8:
            signals += 1; reasons_bull.append(f"저베타({beta_val:.1f})")
        if pd.notna(vol_val) and vol_val > 0.40:
            signals -= 1; reasons_bear.append(f"고변동({vol_val:.0%})")

    if pnl_pct < -15:
        signals -= 1; reasons_bear.append(f"큰 손실({pnl_pct:.1f}%)")
    elif pnl_pct > 10:
        signals += 1; reasons_bull.append(f"수익 중({pnl_pct:+.1f}%)")

    if pct_5y >= 95:
        signals -= 1; reasons_bear.append(f"5년 고점권({pct_5y:.0f}%)")
    elif pct_5y <= 30:
        signals += 1; reasons_bull.append(f"저점권({pct_5y:.0f}%)")

    if len(dd_events) >= 3:
        signals -= 1; reasons_bear.append(f"급락 빈발({len(dd_events)}회)")

    if signals <= -3:
        verdict = "손절 권장"
    elif signals <= -1:
        verdict = "손절 검토"
    elif signals == 0:
        verdict = "관망"
    elif signals <= 2:
        verdict = "존버 (보유)"
    else:
        verdict = "존버 (유망)"

    print()
    print(f"  >>> 종합 판단: {verdict} (신호 점수: {signals:+d})")
    if reasons_bull:
        print(f"      긍정: {' / '.join(reasons_bull)}")
    if reasons_bear:
        print(f"      부정: {' / '.join(reasons_bear)}")
    print()

    summary_rows.append({
        "ticker": tk, "name": nm, "pnl_pct": pnl_pct,
        "verdict": verdict, "signals": signals,
        "bull": ", ".join(reasons_bull), "bear": ", ".join(reasons_bear),
    })

# 총 요약
print()
print("=" * 95)
print("  전체 보유 종목 요약")
print("=" * 95)
print()

total_cost = 0
total_val = 0
_missing_tickers = []
for h in holdings:
    tk = h["ticker"]
    _nv = _naver_prices.get(tk)
    if _nv is not None:
        total_cost += h["cost_krw"]
        total_val += _nv * fx_rate * h["shares"]
        continue
    if tk in prices_5y.columns:
        c = prices_5y[tk].dropna()
        if len(c) > 0:
            total_cost += h["cost_krw"]
            total_val += c.iloc[-1] * fx_rate * h["shares"]
            continue
    # 가격 데이터 없는 종목은 PnL 계산에서 제외
    _missing_tickers.append(tk)
if _missing_tickers:
    print(f"  ※ 가격 데이터 없는 종목 제외: {', '.join(_missing_tickers)}")
total_pnl = total_val - total_cost
total_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0

print(f"  총 투자원금: ₩{int(total_cost):,}")
print(f"  현재 평가액: ₩{int(total_val):,}")
print(f"  총 손익:     ₩{int(total_pnl):,} ({total_pct:+.1f}%)")
print()

print(f"  {'종목':<8s} {'기업명':<20s} {'수익률':>8s}  {'판단':<14s} {'점수':>4s}")
print("  " + "-" * 70)
for r in sorted(summary_rows, key=lambda x: x["signals"]):
    print(f"  {r['ticker']:<8s} {r['name']:<20s} {r['pnl_pct']:>+7.1f}%  {r['verdict']:<14s} {r['signals']:>+3d}")

print()
print("  [ 조치 제안 ]")
for r in summary_rows:
    if "손절" in r["verdict"]:
        print(f"    {r['ticker']} ({r['name']}): {r['verdict']} - {r['bear']}")
    elif "유망" in r["verdict"]:
        print(f"    {r['ticker']} ({r['name']}): {r['verdict']} - {r['bull']}")
print()
