"""자동 스크리닝 스케줄러 — 정기적으로 파이프라인을 실행하고 TOP 30을 갱신한다.

기능:
  1. 매일 지정 시각(미국 장 마감 후)에 전체 파이프라인 자동 실행
  2. 글로벌 시장 뉴스 센티멘트 분석 → 섹터 전망 반영
  3. 추세 품질 분석 (R², 이동평균, 골든크로스)
  4. TOP 30 자동 갱신 + 대시보드 자동 반영
  5. 변동 알림 로그 기록

실행: python scripts/auto_screener.py [--once] [--interval HOURS]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr is not None:
        sys.stderr.reconfigure(encoding="utf-8")


import numpy as np
import pandas as pd
import yaml
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.factors.registry import FactorRegistry
from src.portfolio.constructor import PortfolioConstructor
from src.scoring.composite import CompositeScorer
from src.scoring.predictor import (
    ALT_FEATURE_COLS,
    apply_prediction_filter,
    get_prediction_summary,
    predict_returns,
    train_predictor,
)
from src.utils import atomic_csv_write as _atomic_csv_write
from src.utils import atomic_json_write as _atomic_json_write

logger = logging.getLogger("auto_screener")

# ── universe.yaml 캐시 (파이프라인 내 중복 I/O 방지, mtime 기반 무효화) ──
_universe_cfg_cache: dict[str, tuple[float, dict]] = {}  # key → (mtime, data)


def _load_universe_cfg(path: str | Path) -> dict:
    """universe.yaml을 캐시하여 반환한다 (파일 변경 시 자동 갱신)."""
    key = str(path)
    try:
        current_mtime = os.path.getmtime(key)
    except OSError:
        return _universe_cfg_cache.get(key, (0.0, {}))[1]
    cached = _universe_cfg_cache.get(key)
    if cached and cached[0] >= current_mtime:
        return cached[1]
    try:
        with open(key, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _universe_cfg_cache[key] = (current_mtime, data)
        return data
    except Exception as e:
        logger.debug("universe.yaml 로드 실패 (기본값 사용): %s", e)
        return cached[1] if cached else {}


def _cleanup_old_outputs(output_dir: Path, keep_days: int = 30) -> None:
    """오래된 출력 파일을 정리한다 (기본 30일 이전 파일 삭제)."""
    import re
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=keep_days)
    date_pattern = re.compile(r"_(\d{8})\.")
    removed = 0
    for f in output_dir.glob("*_????????.*"):
        m = date_pattern.search(f.name)
        if not m:
            continue
        try:
            file_date = pd.Timestamp(m.group(1))
        except Exception as e:
            logger.debug("출력 파일 날짜 파싱 실패 (%s): %s", f.name, e)
            continue
        if file_date < cutoff:
            try:
                f.unlink()
                removed += 1
            except OSError as e:
                logger.warning("파일 삭제 실패 %s: %s", f.name, e)
    if removed > 0:
        logger.info("오래된 출력 파일 %d개 정리 (기준: %d일)", removed, keep_days)


class _PipelineLock:
    """파이프라인 동시 실행을 방지하는 파일 락."""

    def __init__(self, lock_dir: Path, market: str):
        lock_dir.mkdir(parents=True, exist_ok=True)
        self._path = lock_dir / f".pipeline_{market}.lock"
        self._acquired = False

    def acquire(self) -> bool:
        """락 획득. 이미 다른 프로세스가 실행 중이면 False."""
        if self._path.exists():
            try:
                with open(self._path, encoding="utf-8") as f:
                    info = json.load(f)
                pid = info.get("pid", 0)
                started = info.get("started", "")
                # 24시간 이상 된 lock은 무조건 stale 처리 (PID 재활용 방어)
                _stale_by_age = False
                if started:
                    try:
                        _age = (datetime.now() - datetime.fromisoformat(started)).total_seconds()
                        _stale_by_age = _age > 86400  # 24시간
                    except (ValueError, TypeError):
                        pass
                # 프로세스가 아직 살아있는지 확인
                # Windows에서 os.kill(pid, 0)은 CTRL_C_EVENT를 전송하므로 사용 금지
                _process_alive = False
                try:
                    import ctypes
                    _h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
                    if _h:
                        ctypes.windll.kernel32.CloseHandle(_h)
                        _process_alive = True
                except (OSError, AttributeError):
                    # non-Windows fallback
                    try:
                        os.kill(pid, 0)
                        _process_alive = True
                    except OSError:
                        pass

                if _process_alive and not _stale_by_age:
                    logger.warning("파이프라인 이미 실행 중 (PID %d) — 건너뜀", pid)
                    return False
                elif _process_alive and _stale_by_age:
                    logger.warning("Lock 파일 24시간 초과 (PID %d, 프로세스 존재) — stale 처리", pid)
                else:
                    logger.info("Stale lock 감지 (PID %d) — 정리 후 계속", pid)
            except (json.JSONDecodeError, OSError, KeyError):
                logger.info("손상된 lock 파일 — 정리 후 계속")

        # stale lock 제거 후 원자적 재생성
        if self._path.exists():
            try:
                self._path.unlink()
            except OSError:
                pass

        lock_data = {"pid": os.getpid(), "started": datetime.now().isoformat()}
        # 원자적 락 생성: O_CREAT|O_EXCL로 TOCTOU 경합 방지
        try:
            fd = os.open(str(self._path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(lock_data, f)
            self._acquired = True
            return True
        except FileExistsError:
            # 다른 프로세스가 먼저 락을 생성한 경우 (경합)
            logger.warning("파이프라인 이미 실행 중 (경합 감지) — 건너뜀")
            return False
        except OSError as e:
            # O_EXCL 미지원 파일시스템 → fallback
            logger.debug("O_EXCL 락 실패 (%s) — fallback", e)
            _atomic_json_write(self._path, lock_data)
            self._acquired = True
            return True

    def release(self) -> None:
        """락 해제."""
        if self._acquired:
            try:
                self._path.unlink(missing_ok=True)
            except OSError:
                pass
            self._acquired = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()


# =========================================================================
# 1. 뉴스 센티멘트 분석 → 섹터 전망
# =========================================================================
def analyze_market_sentiment() -> dict[str, float]:
    """yfinance 시장 데이터로 섹터별 모멘텀과 강도를 분석한다.

    주요 섹터 ETF의 최근 성과를 비교하여 섹터 전망 가중치를 산출.
    """
    sector_etfs = {
        "Technology": "XLK",
        "Healthcare": "XLV",
        "Financial Services": "XLF",
        "Energy": "XLE",
        "Industrials": "XLI",
        "Consumer Defensive": "XLP",
        "Consumer Cyclical": "XLY",
        "Utilities": "XLU",
        "Real Estate": "XLRE",
        "Communication Services": "XLC",
        "Basic Materials": "XLB",
    }

    logger.info("섹터 ETF 모멘텀 분석 중...")
    etf_tickers = list(sector_etfs.values())

    # config에서 센티멘트 가중치 로드 (캐시)
    _sent_cfg = _load_universe_cfg(PROJECT_ROOT / "config" / "universe.yaml").get("sector_sentiment", {})
    _r3w = _sent_cfg.get("ret_3m_weight", 0.40)
    _r1w = _sent_cfg.get("ret_1m_weight", 0.30)
    _maw = _sent_cfg.get("above_ma_weight", 0.05)
    _max_adj = _sent_cfg.get("max_adjustment", 0.15)

    try:
        data = yf.download(etf_tickers, period="6mo", auto_adjust=True, progress=False, timeout=30)["Close"]
    except Exception as e:
        logger.warning("섹터 ETF 다운로드 실패: %s — 기본 가중치 사용", e)
        return {s: 1.0 for s in sector_etfs}

    if isinstance(data, pd.Series):
        data = data.to_frame(etf_tickers[0])

    sector_scores = {}
    for sector, etf in sector_etfs.items():
        if etf not in data.columns:
            sector_scores[sector] = 1.0
            continue

        ts = data[etf].dropna()
        if len(ts) < 60:
            sector_scores[sector] = 1.0
            continue

        # 3개월 수익률
        _base_3m = float(ts.iloc[-63]) if len(ts) >= 63 else 0
        ret_3m = (ts.iloc[-1] / _base_3m - 1) if abs(_base_3m) > 1e-10 else 0
        # 1개월 수익률
        _base_1m = float(ts.iloc[-21]) if len(ts) >= 21 else 0
        ret_1m = (ts.iloc[-1] / _base_1m - 1) if abs(_base_1m) > 1e-10 else 0
        # MA 위/아래 (US: 200일, config에서 조정 가능)
        _ma_period = _sent_cfg.get("ma_period_us", 200)
        _ma_val = ts.rolling(min(_ma_period, len(ts))).mean().iloc[-1]
        above_ma = 1.0 if (pd.notna(_ma_val) and ts.iloc[-1] > _ma_val) else -0.5

        raw_score = ret_3m * _r3w + ret_1m * _r1w + above_ma * _maw
        multiplier = 1.0 + max(-_max_adj, min(_max_adj, raw_score))
        sector_scores[sector] = round(multiplier, 3)

    # 수동 섹터 전망 보정은 사용하지 않음.
    # 섹터 ETF 모멘텀(위 코드)이 데이터 기반으로 자동 산출하므로
    # 하드코딩된 전망은 시간이 지나면 오래된 편향을 주입한다.
    # 보정이 필요하면 config/sector_outlook.yaml에 만료일과 함께 정의할 것.

    logger.info("섹터 전망(ETF 모멘텀 기반): %s", {k: f"{v:.3f}" for k, v in sorted(sector_scores.items(), key=lambda x: -x[1])})
    return sector_scores


def _update_dynamic_benchmarks(factor_df: pd.DataFrame, output_dir: Path, market: str = "US") -> None:
    """유니버스 중앙값으로 동적 벤치마크를 갱신한다. market별 데이터를 병합 저장."""
    if "sector" not in factor_df.columns:
        return

    sector_bench = {}
    for sec in factor_df["sector"].dropna().unique():
        mask = factor_df["sector"] == sec
        sub = factor_df[mask]
        bench = {}
        if "pe_ratio" in sub.columns:
            bench["pe"] = round(float(sub["pe_ratio"].median()), 1) if sub["pe_ratio"].notna().sum() >= 5 else None
        if "roe" in sub.columns:
            bench["roe"] = round(float(sub["roe"].median() / 100), 3) if sub["roe"].notna().sum() >= 5 else None
        if "operating_margin" in sub.columns:
            bench["margin"] = round(float(sub["operating_margin"].median() / 100), 3) if sub["operating_margin"].notna().sum() >= 5 else None
        if "debt_to_equity" in sub.columns:
            bench["de"] = round(float(sub["debt_to_equity"].median()), 1) if sub["debt_to_equity"].notna().sum() >= 5 else None
        if "revenue_growth_yoy" in sub.columns:
            bench["rev_g"] = round(float(sub["revenue_growth_yoy"].median() / 100), 3) if sub["revenue_growth_yoy"].notna().sum() >= 5 else None
        if "eps_growth_yoy" in sub.columns:
            bench["earn_g"] = round(float(sub["eps_growth_yoy"].median() / 100), 3) if sub["eps_growth_yoy"].notna().sum() >= 5 else None
        # None 값 제거
        bench = {k: v for k, v in bench.items() if v is not None}
        if bench:
            sector_bench[sec] = bench

    # 시장 전체 중앙값
    market_default = {}
    if "pe_ratio" in factor_df.columns and factor_df["pe_ratio"].notna().sum() >= 20:
        market_default["pe"] = round(float(factor_df["pe_ratio"].median()), 1)
    if "roe" in factor_df.columns and factor_df["roe"].notna().sum() >= 20:
        market_default["roe"] = round(float(factor_df["roe"].median() / 100), 3)
    if "operating_margin" in factor_df.columns and factor_df["operating_margin"].notna().sum() >= 20:
        market_default["margin"] = round(float(factor_df["operating_margin"].median() / 100), 3)
    if "debt_to_equity" in factor_df.columns and factor_df["debt_to_equity"].notna().sum() >= 20:
        market_default["de"] = round(float(factor_df["debt_to_equity"].median()), 1)
    if "revenue_growth_yoy" in factor_df.columns and factor_df["revenue_growth_yoy"].notna().sum() >= 20:
        market_default["rev_g"] = round(float(factor_df["revenue_growth_yoy"].median() / 100), 3)
    if "eps_growth_yoy" in factor_df.columns and factor_df["eps_growth_yoy"].notna().sum() >= 20:
        market_default["earn_g"] = round(float(factor_df["eps_growth_yoy"].median() / 100), 3)

    dyn_market = {"sector": sector_bench}
    if market_default:
        dyn_market["market_default"] = market_default
    # market_default 손실 방지: 새 계산이 빈 경우 기존 값 보존
    # (데이터 부족 파이프라인 실행 시 이전 벤치마크 유지)

    output_dir.mkdir(exist_ok=True)
    dyn_path = output_dir / "benchmarks_dynamic.json"

    # 파일 락: US/KR 파이프라인이 동시에 같은 파일을 수정하는 것을 방지
    _bench_lock = _PipelineLock(output_dir, "benchmarks")

    # 락 획득 대기 (다른 시장 파이프라인과 동시 수정 방지)
    _acquired = False
    for _lock_attempt in range(4):
        if _bench_lock.acquire():
            _acquired = True
            break
        if _lock_attempt < 3:
            logger.info("동적 벤치마크 락 대기... (%d/4)", _lock_attempt + 1)
            time.sleep(30)
    if not _acquired:
        logger.warning("동적 벤치마크 락 타임아웃 — 이번 갱신 건너뜀")
        return

    try:
        # 기존 파일의 다른 시장 데이터를 보존하면서 현재 시장 데이터만 갱신
        existing = {}
        if dyn_path.exists():
            try:
                with open(dyn_path, encoding="utf-8") as f:
                    existing = json.load(f)
            except (json.JSONDecodeError, OSError):
                existing = {}

        # 하위 호환: 기존 flat 구조를 market 키 구조로 마이그레이션
        if "sector" in existing:
            old_sector = existing.pop("sector", {})
            old_default = existing.pop("market_default", {})
            # 기존 market 키 데이터를 보존하면서 flat 데이터를 현재 시장에 할당
            existing.setdefault(market, {})
            existing[market] = {"sector": old_sector, "market_default": old_default}

        # 기존 market_default 보존 (새 계산이 빈 경우)
        if "market_default" not in dyn_market and market in existing and "market_default" in existing[market]:
            dyn_market["market_default"] = existing[market]["market_default"]
            logger.debug("동적 벤치마크 market_default 보존 (새 계산 없음)")
        existing[market] = dyn_market
        _atomic_json_write(dyn_path, existing)
    finally:
        _bench_lock.release()
    logger.info("동적 벤치마크 갱신 완료 (%s): %d섹터", market, len(sector_bench))


def analyze_kr_market_sentiment() -> dict[str, float]:
    """KRX 업종별 ETF 모멘텀으로 한국 섹터 센티멘트를 분석한다."""
    _cfg_path = PROJECT_ROOT / "config" / "korean_sector_etfs.yaml"
    if not _cfg_path.exists():
        logger.debug("korean_sector_etfs.yaml 없음 — KR 센티먼트 건너뜀")
        return {}

    try:
        with open(_cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("korean_sector_etfs.yaml 파싱 실패: %s", e)
        return {}

    sectors = cfg.get("sectors", {})
    if not sectors:
        return {}

    etf_map = {name: info["etf"] for name, info in sectors.items() if "etf" in info}
    etf_tickers = list(etf_map.values())

    logger.info("KR 섹터 ETF 모멘텀 분석 중... (%d섹터)", len(etf_tickers))

    # 센티멘트 가중치 로드 (캐시)
    _sent_cfg = _load_universe_cfg(PROJECT_ROOT / "config" / "universe.yaml").get("sector_sentiment", {})
    _r3w = _sent_cfg.get("ret_3m_weight", 0.40)
    _r1w = _sent_cfg.get("ret_1m_weight", 0.30)
    _maw = _sent_cfg.get("above_ma_weight", 0.05)
    _max_adj = _sent_cfg.get("max_adjustment", 0.15)

    try:
        data = yf.download(etf_tickers, period="6mo", auto_adjust=True, progress=False, timeout=30)["Close"]
    except Exception as e:
        logger.warning("KR 섹터 ETF 다운로드 실패: %s", e)
        return {}

    if isinstance(data, pd.Series):
        data = data.to_frame(etf_tickers[0])

    sector_scores = {}
    for sector_name, etf_ticker in etf_map.items():
        if etf_ticker not in data.columns:
            sector_scores[sector_name] = 1.0
            continue

        ts = data[etf_ticker].dropna()
        if len(ts) < 60:
            sector_scores[sector_name] = 1.0
            continue

        _base_3m = float(ts.iloc[-63]) if len(ts) >= 63 else 0
        ret_3m = (ts.iloc[-1] / _base_3m - 1) if abs(_base_3m) > 1e-10 else 0
        _base_1m = float(ts.iloc[-21]) if len(ts) >= 21 else 0
        ret_1m = (ts.iloc[-1] / _base_1m - 1) if abs(_base_1m) > 1e-10 else 0
        _ma_period_kr = _sent_cfg.get("ma_period_kr", 120)
        ma_len = min(_ma_period_kr, len(ts))
        ma = ts.rolling(ma_len).mean().iloc[-1]
        above_ma = 1.0 if (pd.notna(ma) and ts.iloc[-1] > ma) else -0.5

        raw_score = ret_3m * _r3w + ret_1m * _r1w + above_ma * _maw
        multiplier = 1.0 + max(-_max_adj, min(_max_adj, raw_score))
        sector_scores[sector_name] = round(multiplier, 3)

    # KRX 업종명으로 역매핑 — factor_df["sector"]는 KRX 업종 분류를 사용하므로
    # ETF 섹터 점수를 KRX 업종명으로도 등록해야 sector_mult가 적용된다.
    for sector_name, info in sectors.items():
        if sector_name in sector_scores:
            for krx_sector in info.get("krx_sectors", []):
                if krx_sector not in sector_scores:
                    sector_scores[krx_sector] = sector_scores[sector_name]

    logger.info("KR 섹터 전망: %s", {k: f"{v:.3f}" for k, v in sorted(sector_scores.items(), key=lambda x: -x[1])})
    return sector_scores


# =========================================================================
# 2. 유니버스 수집 — run_screener.py의 fetch_universe()를 재사용
# =========================================================================
def fetch_universe() -> tuple[list[str], dict[str, str]]:
    """S&P 1500 + NASDAQ-100 유니버스를 수집한다 (run_screener 위임)."""
    from scripts.run_screener import fetch_universe as _fetch
    return _fetch()


# =========================================================================
# 3. 추세 품질 분석
# =========================================================================
def analyze_trend_quality(prices: pd.DataFrame) -> pd.DataFrame:
    """가격 데이터로부터 추세 품질 지표를 계산한다 (벡터화 최적화)."""
    logger.info("추세 품질 분석 중...")

    if prices.empty or len(prices) == 0:
        logger.info("추세 분석 완료: 0종목 (빈 가격 데이터)")
        return pd.DataFrame()

    # 벡터화된 MA 사전계산
    _ma50_all = prices.rolling(50).mean().iloc[-1]
    _ma200_all = prices.rolling(200).mean().iloc[-1]
    _last_all = prices.iloc[-1]

    # 유효 종목 필터: 252일 이상 비-NaN 데이터
    _valid_counts = prices.notna().sum()
    _candidates = _valid_counts[_valid_counts >= 252].index.tolist()

    if not _candidates:
        logger.info("추세 분석 완료: 0종목 (조건 충족 종목 없음)")
        return pd.DataFrame()

    # 1Y 슬라이스 (마지막 252일) — 벡터화 회귀 준비
    _prices_1y = prices[_candidates].iloc[-252:]
    _n = len(_prices_1y)
    _x = np.arange(_n, dtype=np.float64)

    # 벡터화 선형 회귀: 전 종목 동시 계산
    _vals = _prices_1y.values  # shape (252, n_tickers)
    _nan_mask = np.isnan(_vals)
    _valid_per_col = (~_nan_mask).sum(axis=0)

    # 100개 미만 유효 데이터 종목 제외
    _enough = _valid_per_col >= 100
    _candidates_arr = np.array(_candidates)
    _valid_tickers = _candidates_arr[_enough].tolist()
    _vals = _vals[:, _enough]
    _nan_mask = _nan_mask[:, _enough]

    if not _valid_tickers:
        logger.info("추세 분석 완료: 0종목 (유효 데이터 부족)")
        return pd.DataFrame()

    # NaN을 0으로 채운 후 마스크 기반 회귀 (종목별 polyfit — numpy 벡터화)
    n_tickers = len(_valid_tickers)
    r_squared_arr = np.zeros(n_tickers)
    trend_return_arr = np.zeros(n_tickers)
    smoothness_arr = np.full(n_tickers, 200.0)
    pos_months_arr = np.zeros(n_tickers, dtype=int)

    # 벡터화 일간 수익률 (전 종목 동시)
    _daily_ret_all = _prices_1y[_valid_tickers].pct_change(fill_method=None)

    # 벡터화 월간 수익률 (전 종목 동시)
    _monthly_all = _prices_1y[_valid_tickers].resample("ME").last().pct_change(fill_method=None)
    _pos_months_vec = (_monthly_all > 0).sum()

    # ── 벡터화 선형 회귀 (전 종목 동시 — 개별 polyfit 루프 제거) ──
    _valid_mask = ~_nan_mask  # (252, n_tickers)
    _x_col = _x[:, None]  # (252, 1)
    _x_masked = np.where(_valid_mask, _x_col, 0.0)
    _y_masked = np.where(_valid_mask, _vals, 0.0)
    _n_valid_f = _valid_mask.sum(axis=0).astype(float)  # (n_tickers,)

    _sum_x = _x_masked.sum(axis=0)
    _sum_y = _y_masked.sum(axis=0)
    _sum_xy = (_x_masked * _y_masked).sum(axis=0)
    _sum_x2 = (_x_masked ** 2).sum(axis=0)

    _denom = _n_valid_f * _sum_x2 - _sum_x ** 2
    _safe_denom = np.where(np.abs(_denom) > 1e-10, _denom, np.nan)
    _slope = (_n_valid_f * _sum_xy - _sum_x * _sum_y) / _safe_denom
    _intercept = (_sum_y - _slope * _sum_x) / np.where(_n_valid_f > 0, _n_valid_f, 1)

    # R² 벡터화
    _y_pred = _slope[None, :] * _x_col + _intercept[None, :]
    _y_mean = np.where(_n_valid_f > 0, _sum_y / _n_valid_f, 0)[None, :]
    _ss_res = np.where(_valid_mask, (_vals - _y_pred) ** 2, 0).sum(axis=0)
    _ss_tot = np.where(_valid_mask, (_vals - _y_mean) ** 2, 0).sum(axis=0)
    _safe_ss_tot = np.where(_ss_tot > 0, _ss_tot, 1.0)  # 0 방지
    r_squared_arr = np.where(_ss_tot > 0, 1 - _ss_res / _safe_ss_tot, 0.0)
    r_squared_arr = np.nan_to_num(r_squared_arr, nan=0.0)

    # trend_return: slope * 252 / first_valid_price * 100
    _first_valid = np.zeros(n_tickers)
    for _ti in range(n_tickers):
        _fv_idx = np.argmax(_valid_mask[:, _ti])
        _first_valid[_ti] = _vals[_fv_idx, _ti] if _valid_mask[_fv_idx, _ti] else 0
    _safe_first = np.where(np.abs(_first_valid) > 1e-10, _first_valid, np.nan)
    trend_return_arr = np.nan_to_num(_slope * 252 / _safe_first * 100, nan=0.0)

    # smoothness 벡터화
    _dr_std = _daily_ret_all[_valid_tickers].std()
    _dr_mean_abs = _daily_ret_all[_valid_tickers].mean().abs()
    _dr_counts = _daily_ret_all[_valid_tickers].count()
    smoothness_arr = np.where(
        (_dr_mean_abs > 1e-10) & (_dr_counts >= 10),
        np.minimum(_dr_std / _dr_mean_abs, 200.0),
        200.0
    )

    pos_months_arr = _pos_months_vec.reindex(_valid_tickers).fillna(0).astype(int).values

    # 결과 DataFrame 조립
    _ma50_valid = _ma50_all.reindex(_valid_tickers)
    _ma200_valid = _ma200_all.reindex(_valid_tickers)
    _last_valid = _last_all.reindex(_valid_tickers)

    df = pd.DataFrame({
        "r_squared": r_squared_arr,
        "trend_return": trend_return_arr,
        "smoothness": smoothness_arr,
        "pos_months": pos_months_arr,
        "above_ma200": (_last_valid.values > _ma200_valid.values) & pd.notna(_ma200_valid).values,
        "golden_cross": (_ma50_valid.values > _ma200_valid.values) & pd.notna(_ma200_valid).values,
    }, index=_valid_tickers)
    df.index.name = "ticker"
    logger.info("추세 분석 완료: %d종목", len(df))
    return df


# =========================================================================
# 4. 종합 스코어링 (팩터 + 추세 + 섹터 전망)
# =========================================================================
def comprehensive_scoring(
    factors: pd.DataFrame,
    trend: pd.DataFrame,
    sector_outlook: dict[str, float],
    config_dir: str,
    top_n: int = 30,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """팩터, 추세, 섹터 전망을 종합하여 최종 TOP N을 선별한다."""
    logger.info("종합 스코어링 시작...")

    _mkt = kwargs.get("market", "US")

    # 안정형 팩터 스코어 (최적화 가중치 override 포함)
    # KR 시장은 수급 팩터 포함 전용 설정, US는 안정형 설정
    _factor_cfg = "factors_kr.yaml" if _mkt == "KR" else "factors_conservative.yaml"
    _factor_path = Path(config_dir) / _factor_cfg
    if not _factor_path.exists():
        _factor_path = Path(config_dir) / "factors_conservative.yaml"
    registry = FactorRegistry(str(_factor_path))

    # 자가개선 시스템: 최적화된 가중치가 있으면 override
    adj_path = Path(config_dir).parent / "output" / "feedback" / f"weight_adjustments_{_mkt}.json"
    # config에서 스코어링 파라미터 로드 (캐시)
    _uni_cfg_path = Path(config_dir) / "universe.yaml"
    _uni_all = _load_universe_cfg(_uni_cfg_path)
    _scoring_cfg = _uni_all.get("scoring", {})
    _trend_bonus_cfg = _uni_all.get("trend_bonuses", {})
    factor_w = _scoring_cfg.get("factor_weight", 0.55)
    trend_w = _scoring_cfg.get("trend_weight", 0.25)
    _uptrend_ratio = _scoring_cfg.get("uptrend_ratio", 0.65)
    if adj_path.exists():
        try:
            with open(adj_path, encoding="utf-8") as f:
                adj = json.load(f)
            current = adj.get("current_weights", {})
            cat_w = current.get("category_weights", {})
            if cat_w:
                for cat in registry.categories:
                    if cat.name in cat_w:
                        cat.weight = float(cat_w[cat.name])
                logger.info("최적화 가중치 적용: %s", cat_w)
            blend = current.get("scoring_blend", {})
            if blend:
                factor_w = blend.get("factor_weight", 0.55)
                trend_w = blend.get("trend_weight", 0.25)
        except Exception as e:
            logger.warning("최적화 가중치 로드 실패 (기본값 사용): %s", e)

    # scoring blend 가중치 합 검증 (비정상 시 경고 + 정규화)
    _blend_sum = factor_w + trend_w
    if abs(_blend_sum) < 1e-10:
        logger.warning("scoring blend 합 0 — 기본값(0.55/0.25) 복원")
        factor_w, trend_w = 0.55, 0.25
    elif abs(_blend_sum - 0.80) > 0.05:
        logger.warning("scoring blend 합 %.2f (기대 0.80) — 비율 유지하며 0.80으로 정규화", _blend_sum)
        factor_w = factor_w / _blend_sum * 0.80
        trend_w = trend_w / _blend_sum * 0.80

    # 시장 레짐에 따라 팩터 카테고리 가중치 동적 조정
    _regime = kwargs.get("regime")
    if _regime is not None:
        adj = _regime.adjustments
        _mom_boost = adj.get("momentum_boost", 1.0)
        _risk_mult = adj.get("risk_weight", 1.0)
        _val_boost = adj.get("value_boost", 1.0)
        _need_adjust = (abs(_mom_boost - 1.0) > 1e-10
                        or abs(_risk_mult - 1.0) > 1e-10
                        or abs(_val_boost - 1.0) > 1e-10)
        if _need_adjust:
            for cat in registry.categories:
                if cat.name == "momentum":
                    cat.weight *= _mom_boost
                elif cat.name == "risk":
                    cat.weight *= _risk_mult
                elif cat.name == "value":
                    cat.weight *= _val_boost
            # 카테고리 가중치 합계 재정규화 (1.0으로)
            _cat_total = sum(c.weight for c in registry.categories)
            if _cat_total > 0:
                for cat in registry.categories:
                    cat.weight /= _cat_total
            logger.info("레짐 가중치 조정: momentum×%.1f, risk×%.1f, value×%.1f (%s)",
                        _mom_boost, _risk_mult, _val_boost, _regime.label)

    scorer = CompositeScorer(registry)
    scoring_names = registry.all_factor_names()
    scoring_cols = [c for c in scoring_names if c in factors.columns]
    scoring_input = factors[scoring_cols].copy()
    # 한국 시장은 yfinance 재무 데이터 누락이 많으므로 임계값 완화
    # sector 컬럼은 메타데이터이므로 임계값 계산에서 제외
    _thresh_ratio = 0.35 if _mkt == "KR" else 0.5
    _thresh = len(scoring_input.columns) * _thresh_ratio
    scoring_input = scoring_input.dropna(thresh=int(_thresh) + (1 if _thresh % 1 else 0))
    # sector 컬럼은 dropna 후에 추가 (sector_neutral 정규화용)
    if "sector" in factors.columns:
        scoring_input["sector"] = factors["sector"].reindex(scoring_input.index)
    scored = scorer.score(scoring_input)

    # ── ML 예측 모델 적용 ──
    _prediction_summary = ""
    try:
        _pred_models = train_predictor(PROJECT_ROOT / "output", market=_mkt)
        if _pred_models:
            _macro = kwargs.get("macro_signals")
            _regime_label = _regime.label if _regime is not None else None
            # 기술적 지표를 scored에 추가 (ML 피처 엔지니어링용)
            _enrich_cols = ["rsi_14", "ma20_distance_pct", "adx_14", "bb_width_pct", "macd_histogram", "rsi_divergence", "momentum_acceleration", "price_position_60d"] + [
                c for c in ALT_FEATURE_COLS if c in factors.columns
            ]
            for _ec in _enrich_cols:
                if _ec in factors.columns and _ec not in scored.columns:
                    scored[_ec] = factors[_ec].reindex(scored.index)
            _predictions = predict_returns(
                _pred_models, scored,
                macro_signals=_macro, regime_name=_regime_label,
            )
            # CV TOP20 승률을 모델 신뢰도로 활용 (적응적 가중치)
            _cv_winrates = [
                d["metrics"].get("top20_winrate", 50.0) / 100.0
                for d in _pred_models.values() if "metrics" in d
            ]
            _model_conf = sum(_cv_winrates) / len(_cv_winrates) if _cv_winrates else None
            scored = apply_prediction_filter(
                scored, _predictions, top_n=top_n, model_confidence=_model_conf,
            )
            _prediction_summary = get_prediction_summary(_pred_models)
            logger.info("ML 예측 필터 적용 완료: %d종목", len(scored))
            # 예측 요약을 파일로 저장 (텔레그램 메시지에서 로드) — 원자적 쓰기
            try:
                _pred_path = PROJECT_ROOT / "output" / f"prediction_summary_{_mkt}.txt"
                import tempfile as _tmpmod
                _fd, _tmp = _tmpmod.mkstemp(dir=str(_pred_path.parent), suffix=".tmp")
                with os.fdopen(_fd, "w", encoding="utf-8") as _fw:
                    _fw.write(_prediction_summary)
                os.replace(_tmp, str(_pred_path))
            except OSError as _pred_err:
                logger.warning("예측 요약 파일 쓰기 실패 (%s): %s", _pred_path, _pred_err)
        else:
            logger.info("ML 예측 모델 학습 건너뜀 (데이터 부족)")
    except Exception as e:
        logger.warning("ML 예측 모듈 오류 (무시): %s", e, exc_info=True)

    # 공통 인덱스
    common = scored.index.intersection(trend.index)
    combined = pd.DataFrame(index=common)
    combined["factor_score"] = scored.loc[common, "composite_score"].fillna(0)
    combined["r_squared"] = trend.loc[common, "r_squared"]
    combined["trend_return"] = trend.loc[common, "trend_return"]
    combined["smoothness"] = trend.loc[common, "smoothness"]
    combined["pos_months"] = trend.loc[common, "pos_months"]
    combined["above_ma200"] = trend.loc[common, "above_ma200"]
    combined["golden_cross"] = trend.loc[common, "golden_cross"]
    combined["sector"] = factors.loc[common, "sector"] if "sector" in factors.columns else "Unknown"
    combined["sector_mult"] = combined["sector"].map(sector_outlook).fillna(1.0)

    # 추세 품질 점수 (NaN 방어: fillna(0) 후 rank)
    combined["trend_score"] = (
        combined["r_squared"].fillna(0).rank(pct=True) * 40
        + combined["trend_return"].fillna(0).rank(pct=True) * 25
        + (1 - combined["smoothness"].fillna(1).rank(pct=True)) * 20
        + combined["pos_months"].fillna(0).rank(pct=True) * 15
    )

    # 최종 종합 점수 — 추세 상태에 따라 보너스/감점 (하드 필터 X)
    combined["final_score"] = (
        combined["factor_score"] * factor_w + combined["trend_score"] * trend_w
    ) * combined["sector_mult"]

    # 상승 추세 보너스 / 하락 추세 감점 (config에서 로드)
    _tb_ma200 = _trend_bonus_cfg.get("above_ma200", 3.0)
    _tb_penalty = _trend_bonus_cfg.get("above_ma200_penalty", 1.5)
    _tb_gc = _trend_bonus_cfg.get("golden_cross", 1.0)
    _tb_mom = _trend_bonus_cfg.get("momentum_positive", 2.0)
    _tb_mom_base = _trend_bonus_cfg.get("momentum_baseline", 1.0)
    combined["final_score"] += combined["above_ma200"].astype(float) * _tb_ma200 - _tb_penalty
    combined["final_score"] += combined["golden_cross"].astype(float) * _tb_gc
    momentum = factors.loc[combined.index, "price_momentum_12_1"] if "price_momentum_12_1" in factors.columns else pd.Series(0, index=combined.index)
    combined["final_score"] += (momentum.fillna(0) > 0).astype(float) * _tb_mom - _tb_mom_base

    # 추세 일관성 보너스: R² 높은 종목 = 더 예측 가능한 움직임 → 보너스
    _r2 = combined["r_squared"].fillna(0)
    # R²=0.8 → +2, R²=0.6 → +1, R²=0.2 → -1, R²=0 → -2 (불안정 추세 감점)
    combined["final_score"] += (_r2 - 0.4).clip(lower=-0.4, upper=0.4) * 5

    # 거래량-모멘텀 확인 보너스: 가격 상승 + 거래량 증가 = 건전한 상승세
    if "volume_momentum" in factors.columns and "price_momentum_6_1" in factors.columns:
        _vm = factors.loc[common, "volume_momentum"].fillna(1.0)
        _pm = factors.loc[common, "price_momentum_6_1"].fillna(0)
        # 가격↑ + 거래량↑ → 건전한 상승 (보너스 +1)
        _confirmed_up = (_pm > 5) & (_vm > 1.2)
        combined.loc[_confirmed_up, "final_score"] += 1.0
        # 가격↑ + 거래량↓ → 허약한 상승 (감점 -0.5)
        _weak_up = (_pm > 10) & (_vm < 0.7)
        combined.loc[_weak_up, "final_score"] -= 0.5

    # 리스크-퀄리티 복합 보너스: 저위험(score_risk 상위) + 고품질 → 안전한 고성과 종목
    if "score_risk" in scored.columns and "score_quality" in scored.columns:
        _sr = scored.loc[common, "score_risk"].fillna(50)
        _sq = scored.loc[common, "score_quality"].fillna(50)
        # 리스크>65 & 퀄리티>65 → +1.5 보너스
        _rq_mask = (_sr > 65) & (_sq > 65)
        combined.loc[_rq_mask, "final_score"] += 1.5
        # 리스크<35 → -1.0 감점 (고위험 종목 추가 페널티)
        combined.loc[_sr < 35, "final_score"] -= 1.0

        # 하락장 방어 보너스: 저변동성 + 고품질 종목 우대
        if _regime is not None and _regime.regime == "bear":
            _defense_score = (_sr + _sq) / 2
            # 방어 점수 75+ → +3, 65~75 → +1.5
            combined.loc[_defense_score >= 75, "final_score"] += 3.0
            combined.loc[(_defense_score >= 65) & (_defense_score < 75), "final_score"] += 1.5
            logger.info("하락장 방어 보너스 적용: 75+점 %d종목, 65~75점 %d종목",
                        (_defense_score >= 75).sum(),
                        ((_defense_score >= 65) & (_defense_score < 75)).sum())

    # 안정성 필터 (이미 로드된 universe.yaml에서 추출)
    _stab = _uni_all.get("stability_filter", {})
    _max_beta = _stab.get("max_beta", 1.5)
    _max_vol = _stab.get("max_volatility", 0.42)
    _max_mdd = _stab.get("max_drawdown", -0.45)
    _min_r2 = _stab.get("min_r_squared", 0.15)
    _max_smooth = _stab.get("max_smoothness", 40)
    _max_rsi = _stab.get("max_rsi", 85)

    beta = factors["beta"].reindex(combined.index) if "beta" in factors.columns else pd.Series(1.0, index=combined.index)
    vol = factors["volatility_annual"].reindex(combined.index) if "volatility_annual" in factors.columns else pd.Series(0.3, index=combined.index)
    mdd = factors["max_drawdown"].reindex(combined.index) if "max_drawdown" in factors.columns else pd.Series(-0.2, index=combined.index)
    rsi = factors["rsi_14"].reindex(combined.index) if "rsi_14" in factors.columns else pd.Series(50.0, index=combined.index)

    _stability_mask = (
        (beta.fillna(99) <= _max_beta)
        & (vol.fillna(99) <= _max_vol)
        & (mdd.fillna(-99) >= _max_mdd)
        & (combined["r_squared"] >= _min_r2)
        & (combined["smoothness"] < _max_smooth)
        & (rsi.fillna(50) <= _max_rsi)
    )
    mask = _stability_mask.copy()

    # 컨빅션 필터: N개 이상의 카테고리에서 상위 50%인 종목만 통과
    _conv_cfg = _uni_all.get("conviction", {})
    _min_conviction = _conv_cfg.get("min_categories_above_median", 2)
    if _regime is not None:
        _min_conviction = _regime.adjustments.get("min_conviction", _min_conviction)
    _score_cols_for_conv = [c for c in scored.columns if c.startswith("score_")]
    if _score_cols_for_conv and _min_conviction > 1:
        _conv_count = pd.Series(0, index=combined.index)
        _conv_strength = pd.Series(0.0, index=combined.index)  # 소프트 컨빅션 점수
        for sc in _score_cols_for_conv:
            _sc_vals = scored.loc[combined.index, sc]
            if _sc_vals.isna().all():
                continue
            _sc_median = _sc_vals.median()
            _above = _sc_vals >= _sc_median
            _conv_count += _above.astype(int)
            # 소프트 점수: 중앙값 대비 얼마나 위인지 (0~1 스케일)
            _sc_range = _sc_vals.max() - _sc_median
            if _sc_range > 1e-10:
                _conv_strength += ((_sc_vals - _sc_median) / _sc_range).clip(lower=0, upper=1).fillna(0)
        combined["conviction_count"] = _conv_count
        combined["conviction_strength"] = _conv_strength
        # 소프트 컨빅션 보너스: 강한 합의일수록 final_score 추가 (최대 +2)
        combined["final_score"] += (_conv_strength / len(_score_cols_for_conv) * 2).clip(upper=2)
        mask = mask & (_conv_count >= _min_conviction)
        _n_pass = mask.sum()
        logger.info("컨빅션 필터: 최소 %d개 카테고리 상위 50%% → %d종목 통과",
                     _min_conviction, _n_pass)
        # 안전망: 통과 종목이 top_n 미만이면 conviction 단계적 완화
        # 안정성 필터는 유지 (고위험 종목 재진입 방지)
        _relaxed = _min_conviction
        _min_floor = max(1, _min_conviction - 2)  # 최대 2단계 완화 (bull:2→1, sideways:3→1, bear:4→2)
        while _n_pass < top_n and _relaxed > _min_floor:
            _relaxed -= 1
            mask = mask | (_stability_mask & (_conv_count >= _relaxed))
            _n_pass = mask.sum()
            logger.info("컨빅션 완화: %d → %d (통과 %d종목)", _relaxed + 1, _relaxed, _n_pass)

    # 데이터 완전성 보정: 팩터 NaN이 많은 종목은 신뢰도 낮음 → 소폭 감점
    _factor_cols = [c for c in scored.columns if c.startswith("score_")]
    if _factor_cols:
        _nan_rate = scored.loc[combined.index, _factor_cols].isna().mean(axis=1)
        # NaN 50% 이상 → 최대 -2점, 0% → 보정 없음
        combined["final_score"] -= (_nan_rate * 4).clip(upper=2)
        _high_nan = (_nan_rate > 0.5).sum()
        if _high_nan > 0:
            logger.info("데이터 불완전 감점: NaN >50%% %d종목", _high_nan)

    # 보조 키(ticker)로 동점 시 결정론적 순서 보장 (비결정적 리밸런싱 방지)
    combined["_tk"] = combined.index
    filtered = combined[mask].sort_values(["final_score", "_tk"], ascending=[False, True])
    filtered = filtered.drop(columns=["_tk"])
    combined = combined.drop(columns=["_tk"])

    # TOP N 선별 — 상승 추세 + 하락 중 반등 전망 혼합
    # 상위: 상승 추세 종목 (200MA 위 + 골든크로스)
    uptrend = filtered[filtered["above_ma200"] & filtered["golden_cross"]]
    n_uptrend = int(top_n * _uptrend_ratio)

    # 하위 20%: 하락 중이지만 펀더멘털 강한 종목 (200MA 아래 or 골든크로스 아님)
    # factor_score 기준으로 선별 (추세 무관 순수 펀더멘털 상위)
    dip_buy = filtered[~(filtered["above_ma200"] & filtered["golden_cross"])].copy()
    dip_buy["_tk"] = dip_buy.index
    dip_buy = dip_buy.sort_values(["factor_score", "_tk"], ascending=[False, True]).drop(columns=["_tk"])
    n_dip = top_n - min(n_uptrend, len(uptrend))

    top = pd.concat([uptrend.head(n_uptrend), dip_buy.head(n_dip)])
    # 포트폴리오 부족분 보충: dip_buy가 비어서 top_n 미달 시 uptrend에서 추가 선발
    if len(top) < top_n and len(uptrend) > n_uptrend:
        _fill_from_uptrend = uptrend.iloc[n_uptrend:].head(top_n - len(top))
        top = pd.concat([top, _fill_from_uptrend])
        logger.info("uptrend 보충: %d종목 추가 (dip_buy 부족)", len(_fill_from_uptrend))
    if top.empty:
        logger.warning("필터 통과 종목 없음 — 빈 결과 반환")
        empty = pd.DataFrame(columns=["composite_score", "rank"])
        return empty, pd.DataFrame(columns=["weight", "composite_score"])
    # 최종 점수순 재정렬 (동점 시 ticker 알파벳순 — 결정론적)
    top["_tk"] = top.index
    top = top.sort_values(["final_score", "_tk"], ascending=[False, True]).drop(columns=["_tk"])

    logger.info("  상승 추세: %d종목, 하락 중 반등 전망: %d종목",
                min(n_uptrend, len(uptrend)), min(n_dip, len(dip_buy)))

    # 섹터 집중도 제한: 단일 섹터 최대 40% (초과 시 차순위 종목으로 대체)
    _max_sector_pct = _uni_all.get("scoring", {}).get("max_sector_pct", 0.40)
    if "sector" in top.columns and len(top) >= 10:
        _max_per_sector = max(3, int(len(top) * _max_sector_pct))
        _sec_counts = top["sector"].value_counts()
        _over_sectors = _sec_counts[_sec_counts > _max_per_sector]
        if not _over_sectors.empty:
            _to_remove = []
            for _sec_name, _sec_cnt in _over_sectors.items():
                _excess = _sec_cnt - _max_per_sector
                _sec_tickers = top[top["sector"] == _sec_name].index
                # 해당 섹터 내 점수 낮은 종목부터 제외
                _sec_sub = top.loc[_sec_tickers].copy()
                _sec_sub["_tk"] = _sec_sub.index
                _sec_ranked = _sec_sub.sort_values(["final_score", "_tk"], ascending=[True, True]).drop(columns=["_tk"])
                _to_remove.extend(_sec_ranked.index[:_excess].tolist())
                logger.info("섹터 집중 제한: %s %d→%d종목 (초과 %d종목 제외)",
                            _sec_name, _sec_cnt, _max_per_sector, _excess)
            if _to_remove:
                top = top.drop(index=_to_remove)
                # 제외한 만큼 다른 섹터에서 보충 (한도 도달 섹터 전부 제외)
                # 기존 초과 섹터 + 이미 한도에 도달한 섹터 모두 제외
                _post_counts = top["sector"].value_counts() if "sector" in top.columns else pd.Series(dtype=int)
                _at_limit_sectors = set(_post_counts[_post_counts >= _max_per_sector].index)
                _candidates = filtered[~filtered.index.isin(top.index)].copy()
                if "sector" in _candidates.columns:
                    _candidates = _candidates[~_candidates["sector"].isin(_at_limit_sectors)]
                if not _candidates.empty:
                    _n_fill = len(_to_remove)
                    _candidates["_tk"] = _candidates.index
                    _fill = _candidates.sort_values(["final_score", "_tk"], ascending=[False, True]).drop(columns=["_tk"]).head(_n_fill)
                    top = pd.concat([top, _fill])
                    top["_tk"] = top.index
                    top = top.sort_values(["final_score", "_tk"], ascending=[False, True]).drop(columns=["_tk"])
                    logger.info("섹터 분산 보충: %d종목 추가", len(_fill))

    # 섹터 분포 로그
    if "sector" in top.columns:
        _sec_counts = top["sector"].value_counts()
        if len(_sec_counts) > 0:
            logger.info("TOP %d 섹터 분포: %s", len(top),
                       ", ".join(f"{s} {c}" for s, c in _sec_counts.head(5).items()))

    # scored 형식으로 변환
    score_cols = [c for c in scored.columns if c.startswith("score_")]
    result = top.copy()
    for sc in score_cols:
        result[sc] = scored.loc[result.index, sc]
    result["composite_score"] = result["final_score"]
    # 방어: composite_score NaN 방지 (scored의 원본 composite_score로 fallback)
    _nan_cs = result["composite_score"].isna()
    if _nan_cs.any():
        _nan_tickers = result.index[_nan_cs].tolist()
        # 원인 진단: final_score가 NaN인 이유 로깅
        for _ntk in _nan_tickers[:3]:
            _fs = top.loc[_ntk, "final_score"] if _ntk in top.index else "NOT_IN_TOP"
            _in_combined = _ntk in combined.index
            logger.warning("  NaN 진단 %s: final_score=%s, in_combined=%s", _ntk, _fs, _in_combined)
        _fallback = scored.loc[result.index[_nan_cs], "composite_score"]
        result.loc[_nan_cs, "composite_score"] = _fallback
        _still_nan = result["composite_score"].isna().sum()
        if _still_nan > 0:
            # 최종 fallback: score_* 컬럼 평균으로 대체
            _sc_mean = result.loc[result["composite_score"].isna(), score_cols].mean(axis=1)
            result.loc[result["composite_score"].isna(), "composite_score"] = _sc_mean
        logger.warning("composite_score NaN %d건 복구 (scored fallback): %s",
                        int(_nan_cs.sum()), _nan_tickers[:5])
    result["rank"] = range(1, len(result) + 1)

    # 예측 관련 컬럼 포함
    _pred_cols = [c for c in result.columns if c.startswith("pred_")]
    save_cols = score_cols + ["composite_score", "rank"] + _pred_cols
    if "composite_score_original" in result.columns:
        save_cols.insert(-len(_pred_cols) - 1, "composite_score_original")

    # 시장 레짐 반영 (TOP N 축소 — _regime은 위에서 추출됨)
    if _regime is not None:
        adj = _regime.adjustments
        # 하락장: TOP N 축소, 현금 비중 확보
        effective_top_n = max(5, int(top_n * adj.get("top_n_multiplier", 1.0)))
        if effective_top_n != top_n:
            top = top.head(effective_top_n)
            result = result.loc[top.index]
            result["rank"] = range(1, len(result) + 1)
            logger.info("레짐 조정: TOP %d → %d (%s)", top_n, effective_top_n, _regime.label)
    else:
        effective_top_n = top_n

    # 포트폴리오 구성
    constructor = PortfolioConstructor(str(Path(config_dir) / "universe.yaml"))
    constructor._top_n = len(top)
    portfolio = constructor.equal_weight(result[save_cols].loc[top.index])
    _port_cfg = _uni_all.get("portfolio", {})
    _max_pos = _port_cfg.get("max_position", round(1.0 / effective_top_n + 0.005, 3))
    _max_sec = _port_cfg.get("max_sector_weight", 0.25)
    _sec_map = factors["sector"] if "sector" in factors.columns else None
    portfolio = constructor.apply_constraints(
        portfolio, max_position=_max_pos,
        max_sector_weight=_max_sec, sector_map=_sec_map,
    )

    # 레짐 기반 현금 비중 적용: 하락장에서는 전체 비중을 축소하여 현금 확보
    if _regime is not None:
        _cash_ratio = adj.get("cash_ratio", 0.0)
        if _cash_ratio > 0:
            _invest_ratio = 1.0 - _cash_ratio
            portfolio["weight"] = portfolio["weight"] * _invest_ratio
            logger.info("레짐 현금 비중: %.0f%% 현금 확보 (투자 비중 %.0f%%)",
                        _cash_ratio * 100, _invest_ratio * 100)

    logger.info("종합 스코어링 완료: TOP %d 선별 (필터 통과 %d종목 중)", len(top), len(filtered))
    # save_cols 중 result에 실제 존재하는 컬럼만 선택
    save_cols = [c for c in save_cols if c in result.columns]
    return result[save_cols], portfolio


# =========================================================================
# 5. 전체 파이프라인 1회 실행
# =========================================================================
def run_pipeline(
    config_dir: str, top_n: int = 30, market: str = "US",
    max_retries: int = 5, retry_delay: float = 120,
) -> bool:
    """전체 파이프라인을 실행한다. 실패 시 성공할 때까지 재시도한다.

    Args:
        max_retries: 최대 재시도 횟수 (기본 5회).
        retry_delay: 재시도 간격 초 (기본 120초). 시도마다 1.5배 증가.

    Returns:
        True if pipeline succeeded, False otherwise.
    """
    _last_error = ""
    for attempt in range(1, max_retries + 1):
        _universe_cfg_cache.clear()  # 매 실행마다 config 변경 반영
        output_dir = Path(config_dir).parent / "output"
        lock = _PipelineLock(output_dir, market)
        if not lock.acquire():
            return False
        try:
            success = _run_pipeline_inner(config_dir, top_n, market)
        except Exception as e:
            _last_error = f"{type(e).__name__}: {e}"
            logger.error("[%s] 파이프라인 예외 (시도 %d/%d): %s", market, attempt, max_retries, e, exc_info=True)
            success = False
        finally:
            lock.release()

        if success:
            return True

        if attempt < max_retries:
            delay = retry_delay * (1.5 ** (attempt - 1))
            logger.warning(
                "[%s] 파이프라인 실패 (시도 %d/%d) — %.0f초 후 재시도",
                market, attempt, max_retries, delay,
            )
            time.sleep(delay)
        else:
            logger.error("[%s] 파이프라인 %d회 시도 모두 실패", market, max_retries)
            _err_detail = f" 마지막 오류: {_last_error}" if _last_error else ""
            logger.error("[%s] 파이프라인 %s회 연속 실패. 수동 확인 필요.%s", market, max_retries, _err_detail)

    return False




def _download_prices_with_retry(
    tickers: list[str], period: str = "2y", max_retries: int = 3, retry_delay: float = 30,
) -> pd.DataFrame:
    """가격 데이터를 다운로드한다 (배치 분할 + 재시도).

    500종목씩 배치 분할하여 yfinance rate limit으로 인한 NaN 비율을 줄인다.

    Returns:
        yfinance raw DataFrame (Close, Volume 등). 실패 시 빈 DataFrame.
    """
    logger.info("가격 데이터 다운로드 (%d종목)...", len(tickers))

    # 500종목 이하: 단일 다운로드
    if len(tickers) <= 500:
        for attempt in range(max_retries):
            try:
                raw = yf.download(tickers, period=period, auto_adjust=True, progress=False, timeout=30)
                if not raw.empty:
                    return raw
            except Exception as e:
                logger.warning("가격 다운로드 시도 %d/%d 실패: %s", attempt + 1, max_retries, e)
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        logger.error("가격 데이터 다운로드 실패 (%d회 시도)", max_retries)
        return pd.DataFrame()

    # 500종목 초과: 배치 분할 후 병합 (NaN 비율 감소)
    batch_size = 500
    all_dfs = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (len(tickers) + batch_size - 1) // batch_size
        logger.info("  가격 배치 %d/%d (%d종목)...", batch_num, total_batches, len(batch))
        for attempt in range(max_retries):
            try:
                raw = yf.download(batch, period=period, auto_adjust=True, progress=False, timeout=30)
                if not raw.empty:
                    all_dfs.append(raw)
                    break
            except Exception as e:
                logger.warning("가격 배치 %d 시도 %d/%d 실패: %s", batch_num, attempt + 1, max_retries, e)
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        time.sleep(1.0)  # 배치 간 rate limit 방어

    if not all_dfs:
        logger.error("가격 데이터 다운로드 실패 (모든 배치)")
        return pd.DataFrame()

    # 배치 결과 병합
    if len(all_dfs) == 1:
        return all_dfs[0]
    # MultiIndex 컬럼 병합: (Close, AAPL), (Close, MSFT), ...
    combined = pd.concat(all_dfs, axis=1)
    # 중복 컬럼 제거 (동일 날짜의 동일 티커가 여러 배치에 포함된 경우)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    logger.info("가격 데이터 병합 완료: %d일 × %d종목", *combined.shape if len(combined.shape) == 2 else (len(combined), 1))
    return combined


def _fetch_fundamentals_with_rate_limit_wait(
    tickers: list[str], market: str,
) -> pd.DataFrame:
    """재무 데이터를 수집한다. rate limit 시 1분 간격으로 재시도 (최대 2시간).

    KR 시장인 경우 DART OpenAPI로 재무데이터를 보완한다.

    Raises:
        RuntimeError: rate limit 대기 시간 초과 시
    """
    from scripts.run_screener import fetch_fundamentals
    fundamentals = fetch_fundamentals(tickers)

    # KR 시장: DART OpenAPI로 재무데이터 보완
    if market == "KR":
        try:
            from src.data.fetcher_dart import DartFetcher, merge_dart_fundamentals
            dart = DartFetcher()
            if dart.available:
                dart_df = dart.fetch_all_kr_fundamentals(tickers)
                if not dart_df.empty:
                    fundamentals = merge_dart_fundamentals(fundamentals, dart_df)
                    logger.info("DART 재무데이터 보완 완료: %d종목", len(dart_df))
            else:
                logger.info("DART API 키 미설정 — yfinance 단독 사용")
        except Exception as e:
            logger.warning("DART 연동 오류 (yfinance fallback): %s", e)

    _coverage = len(fundamentals) / max(len(tickers), 1) if not fundamentals.empty else 0.0

    if _coverage < 0.3:
        _msg = "0건" if fundamentals.empty else f"{len(fundamentals)}건 (수집률 {_coverage:.0%})"
        logger.warning("재무 데이터 %s — yfinance rate limit 감지. 1분 간격으로 해제 대기 시작...", _msg)
        attempt = 0
        max_wait_attempts = 120  # 최대 2시간
        while _coverage < 0.3 and attempt < max_wait_attempts:
            attempt += 1
            time.sleep(60)
            try:
                _test = yf.Ticker("AAPL").info
                if _test and _test.get("symbol"):
                    logger.info("rate limit 해제 확인 (%d분 후) — 30초 추가 대기 후 재시도", attempt)
                    time.sleep(30)
                    fundamentals = fetch_fundamentals(tickers)
                    _coverage = len(fundamentals) / max(len(tickers), 1) if not fundamentals.empty else 0.0
                    if _coverage >= 0.3:
                        break
                    logger.warning("재시도 후 수집률 %.0f%% — 계속 대기...", _coverage * 100)
                else:
                    logger.info("rate limit 아직 유지 중... (%d분 경과)", attempt)
            except Exception as e_probe:
                logger.info("rate limit 아직 유지 중... (%d분 경과, %s)", attempt, e_probe)

        if _coverage < 0.3:
            logger.error("rate limit 대기 시간 초과 (%d분) — 파이프라인 중단", max_wait_attempts)
            raise RuntimeError("yfinance rate limit 미해제 — 스크리닝 불가")

    return fundamentals


def _validate_and_save_results(
    screening: pd.DataFrame,
    portfolio: pd.DataFrame,
    factor_df: pd.DataFrame,
    trend: pd.DataFrame,
    output_dir: Path,
    suffix: str,
    meta: dict,
    market: str,
) -> bool:
    """결과 품질을 검증하고 파일에 저장한다.

    Returns:
        True: 저장 성공, False: 빈/저품질 결과로 저장 건너뜀
    """
    # 빈/저품질 결과 보호: 이전 결과를 덮어쓰지 않음
    if screening.empty or portfolio.empty:
        logger.error("포트폴리오 결과가 비어있습니다! "
                     "(필터 통과 종목 0개 — 시장 폭락 또는 데이터 부재 확인 필요)")
        logger.warning("기존 결과 보호를 위해 파일 저장을 건너뜁니다.")
        return False

    # 결과 품질 검증
    if "composite_score" in screening.columns:
        _score_std = screening["composite_score"].std()
        if pd.isna(_score_std):
            logger.error("composite_score 전체 NaN — 스코어링 실패. 저장 건너뜀.")
            return False
        if _score_std < 1e-6:
            logger.error("모든 종목 동일 점수 (std=%.2e) — degenerate scoring 감지. 저장 건너뜀.", _score_std)
            return False
    if "weight" in portfolio.columns:
        _wsum = portfolio["weight"].sum()
        _cash_ratio_meta = meta.get("regime", {}).get("adjustments", {}).get("cash_ratio", 0)
        _expected_sum = 1.0 - _cash_ratio_meta
        if abs(_wsum - _expected_sum) > 0.05:
            logger.warning("포트폴리오 비중 합 %.4f != %.4f (차이 %.1f%%, 섹터 캡 보존으로 인한 미투자분)",
                           _wsum, _expected_sum, (_expected_sum - _wsum) * 100)

    try:
        _atomic_csv_write(output_dir / f"screening_{suffix}.csv", screening, index=True, encoding="utf-8-sig")
        _atomic_csv_write(output_dir / f"portfolio_{suffix}.csv", portfolio, index=True, encoding="utf-8-sig")
        _atomic_csv_write(output_dir / f"factors_{suffix}.csv", factor_df, index=True, encoding="utf-8-sig")
        _atomic_csv_write(output_dir / f"trend_analysis_{suffix}.csv", trend, index=True, encoding="utf-8-sig")
    except OSError as e:
        logger.error("CSV 저장 실패: %s — 파이프라인 중단", e)
        raise

    # 메타 정보 저장 (대시보드에서 표시용)
    try:
        _atomic_json_write(output_dir / f"meta_{market}.json", meta)
    except OSError as e:
        logger.error("메타 정보 저장 실패: %s", e)

    return True


def _run_feedback_loop(
    screening: pd.DataFrame,
    factor_df: pd.DataFrame,
    trend: pd.DataFrame,
    sector_outlook: dict[str, float],
    close: pd.DataFrame,
    spy: pd.Series,
    output_dir: Path,
    config_dir: str,
    today: str,
    market: str,
    regime: str = "",
    volume: pd.DataFrame | None = None,
) -> None:
    """추천 이력 저장 → 적중률 평가 → 가중치 자동 조정 → 텔레그램 알림."""
    # 추천 이력 저장
    try:
        from src.feedback.history import save_recommendations
        save_recommendations(
            screening=screening, factors=factor_df, trend=trend,
            sector_outlook=sector_outlook, prices=close, spy=spy,
            output_dir=output_dir, date=today, market=market, regime=regime,
            volume=volume,
        )
    except Exception as e:
        logger.warning("[%s] 추천 이력 저장 오류 (무시): %s", market, e)

    # 적중률 평가
    try:
        from src.feedback.accuracy import evaluate_accuracy
        evaluate_accuracy(prices=close, spy_prices=spy, output_dir=output_dir, market=market)
    except Exception as e:
        logger.warning("[%s] 적중률 평가 오류 (무시): %s", market, e)

    # 가중치 자동 조정
    try:
        from src.feedback.optimizer import maybe_optimize_weights
        maybe_optimize_weights(output_dir=output_dir, config_dir=config_dir, market=market)
    except Exception as e:
        logger.warning("[%s] 가중치 자동 조정 오류 (무시): %s", market, e)

    # 매도 시그널 생성 (보유 종목 분석)
    try:
        _generate_sell_signals(
            screening=screening, factor_df=factor_df, trend=trend,
            close=close, output_dir=output_dir, config_dir=config_dir,
            market=market, regime=regime,
        )
    except Exception as e:
        logger.warning("[%s] 매도 시그널 생성 오류 (무시): %s", market, e)


def _generate_sell_signals(
    screening: pd.DataFrame,
    factor_df: pd.DataFrame,
    trend: pd.DataFrame,
    close: pd.DataFrame,
    output_dir: Path,
    config_dir: str,
    market: str,
    regime: str = "",
) -> None:
    """보유 종목에 대한 매도 시그널을 생성하여 pending_sells_{market}.json에 저장한다."""
    import json
    import yaml
    from src.scoring.sell_signals import compute_sell_signals

    holdings_path = Path(config_dir) / "my_holdings.yaml"
    if not holdings_path.exists():
        return

    with open(holdings_path, encoding="utf-8") as f:
        hcfg = yaml.safe_load(f) or {}

    key = "holdings_kr" if market == "KR" else "holdings"
    holdings = hcfg.get(key) or []
    if not holdings:
        # 보유 종목 없으면 빈 파일 저장
        _atomic_json_write(output_dir / f"pending_sells_{market}.json", [])
        logger.info("[%s] 보유 종목 없음 — 매도 시그널 스킵", market)
        return

    screening_tickers = list(screening.index) if screening is not None else []
    sell_signals: list[dict] = []

    for h in holdings:
        ticker = h.get("ticker", "")
        if not ticker:
            continue

        # 가격 시계열
        if ticker not in close.columns:
            logger.debug("[%s] %s: 가격 데이터 없음, 스킵", market, ticker)
            continue
        ts = close[ticker].dropna()
        if len(ts) < 5:
            continue

        cost_price = h.get("buy_usd", 0)
        buy_date = h.get("buy_date", "")
        if buy_date:
            hold_days = (pd.Timestamp.now() - pd.Timestamp(buy_date)).days
        else:
            hold_days = 90

        # 건전성 체크리스트 데이터 구성
        checklist: dict = {"ticker": ticker, "screening_tickers": screening_tickers}
        if factor_df is not None and ticker in factor_df.index:
            row = factor_df.loc[ticker]
            if "eps_growth_yoy" in row and pd.notna(row.get("eps_growth_yoy")):
                checklist["eps_growth_yoy"] = float(row["eps_growth_yoy"])
            if "above_ma200" in row and pd.notna(row.get("above_ma200")):
                checklist["above_ma200"] = bool(row["above_ma200"])
        if trend is not None and ticker in trend.index:
            trow = trend.loc[ticker]
            if "above_ma200" not in checklist and "above_ma200" in trow and pd.notna(trow.get("above_ma200")):
                checklist["above_ma200"] = bool(trow["above_ma200"])

        sig = compute_sell_signals(
            ts, cost_price, hold_days=hold_days,
            checklist_data=checklist, regime=regime,
        )

        current_price = float(ts.iloc[-1])
        pnl_pct = ((current_price / cost_price) - 1) * 100 if cost_price > 0 else 0.0

        logger.info("[%s] 매도 시그널 %s: urgency=%d, pnl=%+.1f%%, %s",
                     market, ticker, sig.urgency, pnl_pct, sig.action)

        if sig.urgency > 0:
            sell_signals.append({
                "ticker": ticker,
                "name": h.get("name", ticker),
                "action": sig.action,
                "urgency": sig.urgency,
                "pnl_pct": round(pnl_pct, 2),
                "sell_pct": sig.sell_pct,
                "reasons": sig.reasons,
                "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
            })

    sell_signals.sort(key=lambda x: x["urgency"], reverse=True)
    _atomic_json_write(output_dir / f"pending_sells_{market}.json", sell_signals)
    logger.info("[%s] 매도 시그널 갱신 완료: %d건", market, len(sell_signals))


def _run_pipeline_inner(config_dir: str, top_n: int = 30, market: str = "US") -> bool:
    """파이프라인 내부 구현 (락 획득 후 호출). 성공 시 True 반환."""
    from scripts.run_screener import apply_universe_filter, calculate_factors

    start = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    logger.info("=== 파이프라인 시작: %s [%s] ===", timestamp, market)

    # 1~4) 독립 단계 병렬 실행: 섹터 전망 + 유니버스 → 가격/벤치마크/재무 동시
    from concurrent.futures import ThreadPoolExecutor

    kr_sector_map = {}

    # --- Phase 1: 섹터 전망 + 유니버스 (동시) ---
    def _task_sector():
        if market == "KR":
            outlook = analyze_kr_market_sentiment()
            return outlook if outlook else {}
        return analyze_market_sentiment()

    def _task_universe():
        if market == "KR":
            from src.data.fetcher_kr import fetch_korean_universe
            return fetch_korean_universe()
        t, n = fetch_universe()
        return t, n, {}

    with ThreadPoolExecutor(max_workers=2) as ex:
        _f_sector = ex.submit(_task_sector)
        _f_universe = ex.submit(_task_universe)
        sector_outlook = _f_sector.result()
        _uni_result = _f_universe.result()
    if market == "KR":
        tickers, name_map, kr_sector_map = _uni_result
    else:
        tickers, name_map, _ = _uni_result

    if not tickers:
        logger.error("유니버스 0종목 — 파이프라인 중단 (데이터 소스 미준비 가능)")
        return False

    # --- Phase 2: 가격 + 벤치마크 + 재무 (동시) ---
    benchmark_ticker = "^KS11" if market == "KR" else "SPY"

    def _task_prices():
        return _download_prices_with_retry(tickers)

    def _task_benchmark():
        try:
            _bm_raw = yf.download(benchmark_ticker, period="2y", auto_adjust=True, progress=False, timeout=30)
            return _bm_raw
        except Exception as e:
            logger.error("벤치마크(%s) 다운로드 실패: %s", benchmark_ticker, e)
            return pd.DataFrame()

    def _task_fundamentals():
        return _fetch_fundamentals_with_rate_limit_wait(tickers, market)

    with ThreadPoolExecutor(max_workers=3) as ex:
        _f_prices = ex.submit(_task_prices)
        _f_bm = ex.submit(_task_benchmark)
        _f_fund = ex.submit(_task_fundamentals)
        _raw = _f_prices.result()
    if _raw.empty or "Close" not in _raw.columns.get_level_values(0):
        logger.error("가격 데이터 구조 이상 (Close 컬럼 부재) — 파이프라인 중단")
        return False
    close = _raw["Close"]
    volume = _raw["Volume"] if "Volume" in _raw.columns.get_level_values(0) else pd.DataFrame(index=_raw.index)
    # 단일 ticker → Series 반환 시 DataFrame으로 변환
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    if isinstance(volume, pd.Series):
        volume = volume.to_frame(name=tickers[0])

    # all-NaN 종목 제거 (상장폐지/데이터 부재)
    _all_nan = close.isna().all()
    if _all_nan.any():
        bad = _all_nan[_all_nan].index.tolist()
        logger.warning("가격 데이터 전체 NaN 종목 %d개 제거: %s", len(bad), bad[:10])
        close = close.drop(columns=bad)
        _vol_bad = [c for c in bad if c in volume.columns]
        volume = volume.drop(columns=_vol_bad)
        tickers = [t for t in tickers if t not in bad]

    if close.empty:
        logger.error("유효한 가격 데이터 0종목 — 파이프라인 중단")
        return False

    # 데이터 품질 검증: NaN 비율이 과도하면 부분 다운로드 의심
    _nan_ratio = close.isna().mean().mean()
    if _nan_ratio > 0.5:
        logger.error("가격 데이터 NaN 비율 %.1f%% (50%% 초과) — 네트워크 이상 의심, 파이프라인 중단", _nan_ratio * 100)
        return False
    elif _nan_ratio > 0.3:
        logger.warning("가격 데이터 NaN 비율 %.1f%% — 부분 데이터 품질 저하 가능", _nan_ratio * 100)

    # 음수/0 가격 방어: NaN으로 치환 (데이터 오류 방지)
    _neg_mask = close <= 0
    if _neg_mask.any().any():
        _neg_count = _neg_mask.sum().sum()
        logger.warning("음수/0 가격 %d건 → NaN 치환", _neg_count)
        close = close.where(~_neg_mask)

    # 데이터 신선도 검증
    _last_date = close.index[-1]
    if _last_date.tz is not None:
        _last_date = _last_date.tz_convert(None)
    _data_age = (pd.Timestamp.now() - _last_date).days
    if _data_age > 3:
        logger.warning("가격 데이터가 %d일 전 기준 (마지막: %s) — yfinance 응답 확인 필요",
                        _data_age, _last_date.strftime("%Y-%m-%d"))

    logger.info("가격 데이터: %d일 × %d종목", *close.shape)

    _bm_raw = _f_bm.result()
    if _bm_raw.empty or "Close" not in _bm_raw.columns.get_level_values(0) if hasattr(_bm_raw.columns, 'get_level_values') else "Close" not in _bm_raw.columns:
        logger.error("벤치마크(%s) 다운로드 실패 또는 구조 이상", benchmark_ticker)
        return False
    spy = _bm_raw["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0] if spy.shape[1] > 0 else pd.Series(dtype=float)

    # 4) 재무 데이터
    fundamentals = _f_fund.result()

    # KR 외국인/기관 수급 데이터
    kr_flow_df = pd.DataFrame()
    if market == "KR":
        try:
            from src.data.fetcher_kr import fetch_kr_investor_flow
            kr_flow_df = fetch_kr_investor_flow(tickers, days=20)
        except Exception as e:
            logger.warning("KR 수급 데이터 수집 오류 (%d종목, 무시): %s", len(tickers), e)

    # 유니버스 수집률 검증
    _coverage = len(fundamentals) / max(len(tickers), 1)
    if _coverage < 0.3 or fundamentals.empty:
        logger.error("유니버스 수집률 %.0f%% (%d/%d) — 결과 신뢰도 부족, 파이프라인 중단",
                     _coverage * 100, len(fundamentals), len(tickers))
        raise RuntimeError(f"유니버스 수집률 {_coverage:.0%} — 스크리닝 불가")

    # 5) 팩터 계산
    factor_df = calculate_factors(fundamentals, close, spy, volume)
    factor_df.insert(0, "company_name", factor_df.index.map(lambda t: name_map.get(t, "")))
    factor_df = apply_universe_filter(factor_df, fundamentals, close, str(Path(config_dir) / "universe.yaml"), market=market)

    # KR 수급 팩터 추가
    if market == "KR" and not kr_flow_df.empty:
        for col in ["foreign_net_flow", "inst_net_flow"]:
            if col in kr_flow_df.columns:
                factor_df[col] = kr_flow_df[col].reindex(factor_df.index)
        logger.info("KR 수급 팩터 추가: %d종목", kr_flow_df.index.isin(factor_df.index).sum())
    elif market == "KR":
        logger.warning("KR 수급 데이터 없음 — foreign_net_flow/inst_net_flow 제외 (모멘텀 가중치 자동 재분배)")

    # KR 섹터 보완: yfinance 누락분을 FDR 데이터로 채움
    if market == "KR" and kr_sector_map and "sector" in factor_df.columns:
        missing_sector = factor_df["sector"].isna() | (factor_df["sector"] == "")
        filled = 0
        for tk in factor_df.index[missing_sector]:
            if tk in kr_sector_map:
                factor_df.loc[tk, "sector"] = kr_sector_map[tk]
                filled += 1
        if filled:
            logger.info("KR 섹터 보완: %d종목 (FDR)", filled)

    # 5-1) 대안 데이터 수집 (센티먼트 팩터: 내부자/공매도/어닝/기관)
    # 시간 절약: 기본 팩터 상위 300종목만 대상으로 수집 (전체 1500+ → 300)
    macro_signals = {}
    try:
        from src.data.fetcher_alt import fetch_all_alternative_data
        # 사전 필터: value/quality 팩터 기반 상위 300종목 선별
        _pre_score_cols = ["fcf_yield", "roic", "roe", "gross_margin"]
        _available_pre = [c for c in _pre_score_cols if c in factor_df.columns]
        if _available_pre:
            _pre_rank = factor_df[_available_pre].rank(pct=True, na_option="bottom").mean(axis=1)
            _alt_candidates = _pre_rank.nlargest(min(300, len(factor_df))).index.tolist()
        else:
            _alt_candidates = factor_df.index.tolist()[:300]
        logger.info("대안 데이터 수집 대상: %d/%d종목 (사전 필터)", len(_alt_candidates), len(factor_df))

        alt_df, macro_signals = fetch_all_alternative_data(
            _alt_candidates, market=market,
        )
        if not alt_df.empty:
            for col in alt_df.columns:
                factor_df[col] = alt_df[col].reindex(factor_df.index)
            logger.info("대안 데이터 팩터 추가: %s", list(alt_df.columns))
    except Exception as e:
        logger.warning("대안 데이터 수집 오류 (무시): %s", e)

    # 6) 추세 분석
    _trend_fallback_cols = ["r_squared", "trend_return", "smoothness",
                            "pos_months", "above_ma200", "golden_cross"]
    try:
        trend = analyze_trend_quality(close)
    except Exception as e:
        logger.warning("추세 분석 오류 (기본값 사용): %s", e)
        trend = pd.DataFrame(
            {"r_squared": 0.5, "trend_return": 0.0, "smoothness": 10.0,
             "pos_months": 6, "above_ma200": False, "golden_cross": False},
            index=close.columns,
        )
    # 빈 결과(종목 없음)도 fallback으로 대체 — comprehensive_scoring의 KeyError 방지
    if trend.empty or not all(c in trend.columns for c in _trend_fallback_cols):
        logger.warning("추세 분석 결과 없음 (조건 미충족 종목) — 기본값 사용")
        trend = pd.DataFrame(
            {"r_squared": 0.5, "trend_return": 0.0, "smoothness": 10.0,
             "pos_months": 6, "above_ma200": False, "golden_cross": False},
            index=close.columns,
        )

    # 6-1) 시장 레짐 감지 (매크로 시그널 포함)
    regime_info = None
    try:
        from src.scoring.regime import detect_regime, fetch_vix
        _vix = fetch_vix("1y") if market == "US" else None
        regime_info = detect_regime(spy, _vix, macro_signals=macro_signals)
        logger.info("시장 레짐: %s (확신도 %.0f%%)", regime_info.label, regime_info.confidence * 100)
        for _rk, _rv in regime_info.signals.items():
            logger.info("  %s: %s", _rk, _rv)
    except Exception as e:
        logger.warning("시장 레짐 감지 오류 (무시): %s", e)

    # 7) 종합 스코어링
    screening, portfolio = comprehensive_scoring(
        factor_df, trend, sector_outlook, config_dir, top_n=top_n, market=market,
        regime=regime_info, macro_signals=macro_signals,
    )

    # 동적 벤치마크 갱신 (유니버스 중앙값 → benchmarks_dynamic.json)
    try:
        _update_dynamic_benchmarks(factor_df, output_dir=PROJECT_ROOT / "output", market=market)
    except Exception as e:
        logger.warning("동적 벤치마크 갱신 오류 (무시): %s", e)

    # 8) 저장
    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(exist_ok=True)
    today = pd.Timestamp.now().strftime("%Y%m%d")
    suffix = f"{market}_{today}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")  # 저장 시점 기준으로 갱신

    # 시장 광폭 지표: MA200 위 종목 비율
    _breadth_pct = 0.0
    if "above_ma200" in trend.columns:
        _n_above = trend["above_ma200"].sum()
        _n_total = len(trend)
        _breadth_pct = round(_n_above / max(_n_total, 1) * 100, 1)
        logger.info("시장 광폭: MA200 위 %.1f%% (%d/%d)", _breadth_pct, _n_above, _n_total)

    meta = {
        "last_updated": timestamp,
        "market": market,
        "universe_size": len(factor_df),
        "universe_coverage_pct": round(len(fundamentals) / max(len(tickers), 1) * 100, 1),
        "top_n": top_n,
        "selected_count": len(screening),
        "sector_outlook": sector_outlook,
        "pipeline_duration_sec": round(time.time() - start, 1),
        "market_breadth_pct": _breadth_pct,
    }
    # 스코어링 분포 요약
    _score_cats = [c for c in screening.columns if c.startswith("score_")]
    if _score_cats and "composite_score" in screening.columns and len(screening) >= 2:
        def _safe_round(val, n=1):
            return round(float(val), n) if pd.notna(val) and np.isfinite(val) else 0.0
        meta["score_summary"] = {
            "composite_mean": _safe_round(screening["composite_score"].mean()),
            "composite_std": _safe_round(screening["composite_score"].std()),
            "composite_min": _safe_round(screening["composite_score"].min()),
            "composite_max": _safe_round(screening["composite_score"].max()),
        }

    if regime_info is not None:
        meta["regime"] = {
            "label": regime_info.label,
            "regime": regime_info.regime,
            "confidence": round(regime_info.confidence, 3),
            "signals": regime_info.signals,
            "adjustments": regime_info.adjustments,
        }
    if macro_signals:
        meta["macro"] = {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in macro_signals.items()
            if not (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))
        }

    if not _validate_and_save_results(screening, portfolio, factor_df, trend,
                                       output_dir, suffix, meta, market):
        return False

    # 9) 피드백 루프 (이력 저장 → 적중률 → 가중치 → 텔레그램)
    elapsed = time.time() - start
    logger.info("=== 파이프라인 완료 [%s]: %.1f분 소요 ===", market, elapsed / 60)
    logger.info("TOP %d 저장 완료: output/ [%s]", top_n, market)

    _regime_str = regime_info.regime if regime_info is not None else ""
    _run_feedback_loop(
        screening, factor_df, trend, sector_outlook,
        close, spy, output_dir, config_dir, today, market, regime=_regime_str,
        volume=volume,
    )

    # 오래된 출력 파일 정리 (30일 이전)
    try:
        _cleanup_old_outputs(output_dir, keep_days=30)
    except Exception as e:
        logger.debug("출력 파일 정리 오류 (무시): %s", e)

    return True


# =========================================================================
# 6. 스케줄러
# =========================================================================
def run_scheduler(config_dir: str, interval_hours: float, top_n: int, market: str = "US") -> None:
    """지정 간격으로 파이프라인을 반복 실행한다."""
    logger.info("자동 스크리너 스케줄러 시작 (간격: %.1f시간, 시장: %s)", interval_hours, market)

    while True:
        _loop_start = time.time()
        run_pipeline(config_dir, top_n=top_n, market=market)

        # 실행 시간을 감안하여 남은 시간만 sleep (드리프트 방지)
        _elapsed = time.time() - _loop_start
        _remaining = interval_hours * 3600 - _elapsed
        if _remaining > 0:
            next_run = datetime.now() + timedelta(seconds=_remaining)
            logger.info("다음 실행: %s", next_run.strftime("%Y-%m-%d %H:%M"))
            time.sleep(_remaining)
        else:
            logger.info("실행 시간(%.0f초)이 간격(%.0f초)을 초과 — 60초 후 재실행", _elapsed, interval_hours * 3600)
            time.sleep(60)


# =========================================================================
# 7. 장중 1시간 / 장후 2시간 간격 파이프라인 실행 (US/KR 공용)
# =========================================================================
def _resolve_session_date(calendar_code: str) -> pd.Timestamp:
    """거래소 코드에 맞는 오늘 날짜를 반환한다.

    US(XNYS)는 KST 22:30 시작이므로 ET 날짜를 사용하고,
    KR(XKRX)는 로컬 시각 기준 날짜를 사용한다.
    """
    if calendar_code == "XNYS":
        return pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)
    return pd.Timestamp.now(tz="Asia/Seoul").normalize().tz_localize(None)


def _run_pipeline_with_timeout(
    config_dir: str, top_n: int, market: str, timeout: int,
) -> bool:
    """파이프라인을 별도 스레드에서 실행하고 timeout 초과 시 강제 종료한다."""
    import threading

    result: list[bool] = [False]
    exc_holder: list[Exception | None] = [None]

    def _target():
        try:
            result[0] = run_pipeline(config_dir, top_n=top_n, market=market, max_retries=5)
        except Exception as e:
            exc_holder[0] = e

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        logger.error("[%s] 파이프라인 타임아웃 (%d초 초과) — 이번 실행 건너뜀", market, timeout)
        # daemon 스레드이므로 다음 반복에서 새 파이프라인 시작 가능
        return False

    if exc_holder[0]:
        logger.error("[%s] 파이프라인 스레드 예외: %s", market, exc_holder[0])
        return False

    return result[0]


def _run_hourly_loop(
    config_dir: str,
    top_n: int,
    market: str,
    calendar_code: str,
) -> None:
    """장중 1시간 / 장 마감 후 2시간 간격으로 전체 파이프라인+텔레그램을 실행한다.

    휴장일이면 즉시 종료 (무한 대기 방지).
    장 마감 후에는 2시간 간격으로 계속 실행하며, 다음 개장 시 1시간 간격으로 복귀.

    Args:
        config_dir: 설정 파일 디렉토리 경로
        top_n: 포트폴리오 종목 수
        market: 시장 코드 ("US" 또는 "KR")
        calendar_code: exchange_calendars 거래소 코드 ("XNYS" 또는 "XKRX")
    """
    import exchange_calendars as ecals

    INTERVAL_OPEN = 3600       # 장중 1시간
    INTERVAL_CLOSED = 7200     # 장 마감 후 2시간
    PIPELINE_TIMEOUT = 3000    # 파이프라인 최대 50분 (1시간 간격 내 완료 보장)

    cal = ecals.get_calendar(calendar_code)
    logger.info("%s 파이프라인 스케줄러 시작 (%s, 장중 1시간 / 장후 2시간 간격)",
                market, calendar_code)

    # 휴장일 조기 종료
    _session_date = _resolve_session_date(calendar_code)
    try:
        if not cal.is_session(_session_date):
            logger.info("오늘(%s)은 %s 휴장일 — 스케줄러 즉시 종료",
                        _session_date.strftime("%Y-%m-%d"), calendar_code)
            return
    except Exception as _cal_err:
        logger.warning("%s 캘린더 조회 오류: %s — 계속 시도", calendar_code, _cal_err)

    # 장 개장 전 / 장중 / 장 마감 후 판별 (세션 open/close 시각 기반)
    _now_utc = datetime.now(timezone.utc)
    try:
        _currently_open = cal.is_open_on_minute(_now_utc)
    except Exception as e_cal:
        logger.debug("장중 확인 실패: %s", e_cal)
        _currently_open = False

    # 장 개장 전(pre-market) vs 장 마감 후(post-market) 정확히 구분
    was_open = False
    if _currently_open:
        was_open = True  # 장중 시작
    elif not _currently_open:
        # 세션 open/close 시각으로 개장 전 vs 마감 후 판별
        try:
            _sess_open = cal.session_open(_session_date)
            if _now_utc >= _sess_open:
                was_open = True  # 오늘 개장 시각이 지났으면 → 장 마감 후
            else:
                was_open = False  # 아직 개장 전 → pre-market 대기
        except Exception as e_sess:
            logger.debug("세션 시각 확인 실패: %s", e_sess)
            was_open = False  # 불확실하면 개장 전으로 간주 (안전)

    run_count = 0
    fail_count = 0
    _cal_errors = 0  # 연속 캘린더 오류 횟수
    _max_wait = 8 * 3600  # 최대 8시간 대기 (안전 가드 — 개장 전 대기 한정)
    _max_after_hours = 12 * 3600  # 장 마감 후 최대 12시간 운영
    _wait_start = time.time()
    _close_time: float | None = None  # 장 마감 시점 기록

    if was_open and not _currently_open:
        _close_time = time.time()  # 이미 마감된 상태에서 시작 → 즉시 마감 타이머 시작
        logger.info("%s 장 마감 상태에서 시작 — 2시간 간격 모드 즉시 활성화", market)
    elif not was_open and not _currently_open:
        logger.info("%s 개장 전 대기 모드 — 개장 시 자동 전환", market)

    while True:
        now_utc = datetime.now(timezone.utc)
        try:
            _is_open = cal.is_open_on_minute(now_utc)
            _cal_errors = 0  # 성공 시 리셋
        except Exception as _cal_err:
            _cal_errors += 1
            logger.warning("캘린더 체크 오류 (#%d) — 장 열린 것으로 간주: %s", _cal_errors, _cal_err)
            if _cal_errors >= 10:
                logger.error("캘린더 연속 오류 %d회 — 스케줄러 종료", _cal_errors)
                break
            _is_open = True

        if _is_open:
            was_open = True
            _close_time = None  # 장 재개 시 리셋
            run_count += 1
            _start = time.time()
            success = _run_pipeline_with_timeout(config_dir, top_n, market, PIPELINE_TIMEOUT)
            _elapsed = time.time() - _start
            if success:
                logger.info("%s 장중 파이프라인 완료 (실행 #%d, %.1f초)", market, run_count, _elapsed)
            else:
                fail_count += 1
                logger.error("%s 장중 파이프라인 실패 (#%d, 실패 %d회, %.1f초)",
                             market, run_count, fail_count, _elapsed)
            _remaining = INTERVAL_OPEN - (time.time() - _start)
            _sleep = max(60, _remaining)  # 최소 60초 보장 (rate limit 폭주 방지)
            logger.info("다음 실행: %.0f초 후 (장중)", _sleep)
            time.sleep(_sleep)
        else:
            if was_open:
                # 장 마감 후 2시간 간격으로 계속 실행
                if _close_time is None:
                    _close_time = time.time()
                    logger.info("%s 장 마감 — 2시간 간격 모드로 전환 (실행 %d회, 실패 %d회)",
                                market, run_count, fail_count)

                # 장 마감 후 최대 운영 시간 초과 시 종료
                if time.time() - _close_time > _max_after_hours:
                    logger.info("%s 장 마감 후 %d시간 초과 — 스케줄러 종료 (총 실행 %d회, 실패 %d회)",
                                market, _max_after_hours // 3600, run_count, fail_count)
                    break

                run_count += 1
                _start = time.time()
                success = _run_pipeline_with_timeout(config_dir, top_n, market, PIPELINE_TIMEOUT)
                _elapsed = time.time() - _start
                if success:
                    logger.info("%s 장후 파이프라인 완료 (실행 #%d, %.1f초)", market, run_count, _elapsed)
                else:
                    fail_count += 1
                    logger.error("%s 장후 파이프라인 실패 (#%d, 실패 %d회, %.1f초)",
                                 market, run_count, fail_count, _elapsed)
                _remaining = INTERVAL_CLOSED - (time.time() - _start)
                _sleep = max(60, _remaining)
                logger.info("다음 실행: %.0f초 후 (장후 2시간 간격)", _sleep)
                time.sleep(_sleep)
            else:
                # 장 개장 전 대기 — 최대 대기 시간 초과 시 종료 (안전 가드)
                if time.time() - _wait_start > _max_wait:
                    logger.warning("%s 개장 대기 %d시간 초과 — 스케줄러 종료",
                                   market, _max_wait // 3600)
                    break
                time.sleep(60)


def run_kr_hourly(config_dir: str, top_n: int = 30) -> None:
    """KRX 장중 1시간 / 장후 2시간 간격으로 파이프라인+텔레그램을 실행한다."""
    _run_hourly_loop(config_dir, top_n, market="KR", calendar_code="XKRX")


def run_us_hourly(config_dir: str, top_n: int = 30) -> None:
    """NYSE 장중 1시간 / 장후 2시간 간격으로 파이프라인+텔레그램을 실행한다."""
    _run_hourly_loop(config_dir, top_n, market="US", calendar_code="XNYS")


# =========================================================================
# 메인
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="자동 스크리닝 스케줄러")
    parser.add_argument("--once", action="store_true", help="1회만 실행 후 종료")
    parser.add_argument("--market", choices=["US", "KR"], default="US", help="시장 선택 (US/KR)")
    parser.add_argument("--kr-hourly", action="store_true", help="KRX 장중 1시간/장후 2시간 간격 파이프라인 실행")
    parser.add_argument("--us-hourly", action="store_true", help="NYSE 장중 1시간/장후 2시간 간격 파이프라인 실행")
    parser.add_argument("--interval", type=float, default=24.0, help="실행 간격 (시간, 기본 24)")
    parser.add_argument("--top-n", type=int, default=30, help="TOP N 종목 수 (기본 30, 최소 5)")
    parser.add_argument("--config-dir", default=str(PROJECT_ROOT / "config"))
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    args = parser.parse_args()
    if args.top_n < 5:
        parser.error(f"--top-n은 5 이상이어야 합니다 (입력값: {args.top_n})")
    if args.interval <= 0:
        parser.error(f"--interval은 양수여야 합니다 (입력값: {args.interval})")

    (PROJECT_ROOT / "output").mkdir(parents=True, exist_ok=True)
    from logging.handlers import RotatingFileHandler
    _handlers: list[logging.Handler] = [
        RotatingFileHandler(
            PROJECT_ROOT / "output" / "auto_screener.log",
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=3,
            encoding="utf-8",
        ),
    ]
    # pythonw.exe에서는 sys.stderr=None이므로 StreamHandler 추가 시 크래시 방지
    if sys.stderr is not None:
        _handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        handlers=_handlers,
    )

    # yfinance/peewee 내부 로그 노이즈 억제 (JSON parse 에러 등)
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("peewee").setLevel(logging.WARNING)

    if args.kr_hourly:
        run_kr_hourly(args.config_dir, top_n=args.top_n)
    elif args.us_hourly:
        run_us_hourly(args.config_dir, top_n=args.top_n)
    elif args.once:
        run_pipeline(args.config_dir, top_n=args.top_n, market=args.market)
    else:
        run_scheduler(args.config_dir, args.interval, args.top_n, args.market)


if __name__ == "__main__":
    main()
