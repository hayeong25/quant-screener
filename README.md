# Quant Screener

미국 주식을 자동으로 분석하여 투자 유망 종목을 선별하는 다중 팩터 퀀트 스크리닝 시스템.

## 설치

```bash
pip install -e ".[dev]"
```

## 실행

```bash
python scripts/run_screener.py
```

## 구조

```
src/
├── data/        # 데이터 수집, 저장, 정제
├── factors/     # 팩터 계산 (가치, 모멘텀, 퀄리티, 성장, 리스크)
├── scoring/     # 정규화 + 복합 점수 산출
├── backtest/    # 백테스팅 엔진
├── portfolio/   # 포트폴리오 구성 + 리밸런싱
└── reporting/   # 대시보드 및 시각화
```
