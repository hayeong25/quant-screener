# Quant Screener

미국(US) 및 한국(KR) 주식을 자동으로 분석하여 투자 유망 종목을 선별하는 다중 팩터 퀀트 스크리닝 시스템.

섹터 중립 스코어링, 추세 품질 분석, 매수 타이밍 판단, 배당 ETF 순위, 보유 종목 평가, 텔레그램 알림까지 End-to-End 자동화.

## 주요 기능

- **다중 팩터 스코어링** — 가치(PER, PBR, FCF Yield), 퀄리티(ROIC, 영업이익률), 모멘텀(12-1M), 성장(3Y CAGR), 리스크(변동성, 베타) 총 24개 팩터
- **섹터 중립 정규화** — 섹터 내 상대 비교로 섹터 편향 제거
- **추세 품질 분석** — 선형회귀 R², 연환산 수익률, 이동평균 정배열 종합 평가
- **섹터 ETF 모멘텀** — 11개 SPDR 섹터 ETF의 단기/장기 모멘텀으로 섹터 전망 가중치 산출
- **매수 타이밍** — RSI(14일), 20일 이동평균, 최근 추세 기반 진입 시점 판단
- **배당 ETF 순위** — 배당수익률 + 변동성 + 베타 + 수익률 종합 스코어링 (US/KR)
- **보유 종목 평가** — 산업/섹터 벤치마크 대비 상대 평가 + 추가매수/손절 알림
- **적중률 피드백** — 과거 추천 vs 실제 수익률 추적, 가중치 자동 최적화
- **텔레그램 알림** — 스크리닝 결과 자동 전송 (US 1일 2회, KR 장중 1시간 간격)
- **Streamlit 대시보드** — TOP 30, 배당 ETF, 보유 종목, 적중률 시각화

## 설치

```bash
pip install -e ".[dev]"
```

### 요구사항

- Python >= 3.11
- 주요 의존성: pandas, numpy, scipy, yfinance, streamlit, plotly, duckdb, pyyaml, finance-datareader

## 실행

### 스크리너 (1회 실행)

```bash
# US 시장
python scripts/auto_screener.py --market US --once

# KR 시장
python scripts/auto_screener.py --market KR --once
```

### 대시보드

```bash
streamlit run src/reporting/dashboard.py
```

### 자동 스케줄링 (Windows Task Scheduler)

```bash
# 관리자 권한으로 실행
python scripts/register_tasks.py
```

| 작업 | 시간 | 설명 |
|------|------|------|
| QuantScreener_US_AM | 매일 09:00 | US 스크리닝 (오전) |
| QuantScreener_US_PM | 매일 20:00 | US 스크리닝 (오후) |
| QuantScreener_KR | 매일 08:00 | KR 스크리닝 |
| QuantScreener_KR_Hourly | 매일 08:50 | KR 장중 1시간 알림 |

## 프로젝트 구조

```
config/
├── settings.yaml            # 텔레그램 봇 토큰, 채팅 ID
├── universe.yaml            # 유니버스 설정 (종목 수, 필터 기준)
├── factors.yaml             # 팩터 정의 및 카테고리별 가중치
├── factors_conservative.yaml# 보수적 팩터 가중치
├── my_holdings.yaml         # 보유 종목 (US: holdings, KR: holdings_kr)
├── korean_names.yaml        # US 종목 한국어 이름 매핑
└── korean_etfs.yaml         # KR 배당 ETF 목록

scripts/
├── auto_screener.py         # 메인 파이프라인 (스케줄러 + 1회 실행)
├── run_screener.py          # 팩터 계산, 재무 데이터 수집, 유니버스 필터링
├── run_backtest.py          # 백테스트 실행
├── analyze_holdings.py      # 보유 종목 분석
├── register_tasks.py        # Windows Task Scheduler 등록
├── run_scheduled.bat        # US 스케줄 실행 래퍼
├── run_scheduled_kr.bat     # KR 스케줄 실행 래퍼
└── run_kr_hourly.bat        # KR 장중 1시간 알림 래퍼

src/
├── data/                    # 데이터 수집
│   ├── fetcher.py           #   yfinance 기반 US 데이터
│   ├── fetcher_kr.py        #   FDR 기반 KR 유니버스 + 섹터 매핑
│   ├── cleanser.py          #   데이터 정제
│   └── storage.py           #   DuckDB 저장
├── factors/                 # 팩터 계산
│   ├── registry.py          #   팩터 레지스트리 (YAML 기반 동적 로드)
│   ├── value.py             #   PER, PBR, FCF Yield, EV/EBITDA
│   ├── momentum.py          #   12-1M 모멘텀, 52주 고점 비율
│   ├── quality.py           #   ROIC, 영업이익률, Piotroski F-Score
│   ├── growth.py            #   매출/EPS 성장률, 3Y CAGR
│   └── risk.py              #   변동성, 베타, 최대낙폭
├── scoring/                 # 스코어링
│   ├── normalizer.py        #   Z-score, 백분위, Min-Max 정규화
│   └── composite.py         #   섹터 중립 종합 점수 산출
├── backtest/                # 백테스트
│   ├── engine.py            #   리밸런싱 시뮬레이션 엔진
│   └── metrics.py           #   CAGR, Sharpe, MDD 등 성과 지표
├── portfolio/               # 포트폴리오
│   ├── constructor.py       #   동일비중 / 점수비례 가중 구성
│   └── rebalancer.py        #   리밸런싱 로직
├── feedback/                # 피드백 루프
│   ├── history.py           #   추천 이력 기록
│   ├── accuracy.py          #   적중률 평가 (7/14/30/60/90/180일)
│   └── optimizer.py         #   가중치 자동 최적화
├── notification/            # 알림
│   └── telegram.py          #   텔레그램 봇 알림 (TOP 30 + ETF + 보유종목)
└── reporting/               # 시각화
    └── dashboard.py         #   Streamlit 대시보드

output/                      # 실행 결과
├── screening_{market}_{date}.csv   # 스크리닝 결과
├── factors_{market}_{date}.csv     # 팩터 원시값
├── portfolio_{market}_{date}.csv   # 포트폴리오 가중치
├── trend_analysis_{market}_{date}.csv # 추세 분석
├── meta_{market}.json              # 최근 실행 메타데이터
└── feedback/                       # 피드백 데이터
    ├── recommendation_history_{market}.csv  # 추천 이력
    └── accuracy_report_{market}.csv         # 적중률 리포트
```

## 파이프라인 흐름

```
유니버스 수집 (S&P 500/400/600 또는 KOSPI/KOSDAQ)
    ↓
가격 데이터 다운로드 (yfinance, 2년)
    ↓
재무 데이터 수집 (yfinance, 배치 80종목)
    ↓
팩터 계산 (24개 팩터, 5개 카테고리)
    ↓
유니버스 필터링 (최소 주가, 상장일, 거래대금)
    ↓
추세 품질 분석 (R², 이동평균 정배열)
    ↓
섹터 중립 종합 스코어링
    ↓
TOP 30 선별 (상승추세 + 반등전망)
    ↓
포트폴리오 구성 (동일비중)
    ↓
결과 저장 (CSV + JSON)
    ↓
피드백 루프 (이력 저장 → 적중률 평가 → 가중치 최적화)
    ↓
텔레그램 알림 전송
```

## 설정

### 텔레그램 알림

`config/settings.yaml`에 봇 토큰과 채팅 ID 설정:

```yaml
telegram:
  bot_token: "YOUR_BOT_TOKEN"
  chat_id: "YOUR_CHAT_ID"
```

### 보유 종목

`config/my_holdings.yaml`에 보유 종목 등록:

```yaml
holdings:       # US 보유 종목
  - ticker: AAPL
    name: 애플
    shares: 10
    cost_krw: 3000000

holdings_kr:    # KR 보유 종목
  - ticker: 005930.KS
    name: 삼성전자
    shares: 50
    cost_krw: 3500000
```
