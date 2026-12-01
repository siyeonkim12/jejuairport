# 공공데이터를 이용한 제주공항 여객기 결항 예측

대학원 데이터마이닝 수업 프로젝트 (2026년 1학기, 2인 팀)

## 개요
- **문제**: 제주공항은 강풍·폭설 영향으로 국내에서 결항이 가장 잦은 공항입니다. 같은 기상에서도 항공사·기종에 따라 결과가 달라진다는 점에 착안해, **일반 사용자도 볼 수 있는 공항 기상예보(TAF)** 와 항공사·기종 정보로 항공편의 `출발 / 지연 / 취소`를 예측했습니다.
- **데이터**: 2021–2025 제주공항 출발 국내선 여객편 약 40만 편 (출발 78.3% / 지연 20.7% / **취소 0.9%**)
- **핵심 결과** (리드타임 18–24h, Random Forest, 5-Fold CV)
  - 결항률 0.9%의 불균형 문제에서 취소 threshold 최적화, 변수 선택, SMOTE로 **취소 F1 약 0.36 → 0.64**
  - 예보 리드타임 0–24h 사이 성능 차이가 거의 없어 **전날 예보로도 예측 가능**

## 폴더 구조
```
airport_data/
├── data/                      # (.gitignore) 용량이 커서 업로드하지 않음
│   ├── raw/
│   │   ├── airport0.csv           # 항공정보포털 운항 이력 (1차 정제)
│   │   ├── dffinal2025.csv        # 운항 이력 + 기종·좌석수 (02_*.Rmd 입력)
│   │   ├── crawling/              # 편명별 기종·좌석수 크롤링 결과
│   │   └── taf/taf_features_extract.csv   # 파싱된 TAF 예보 변수 (약 26만 행)
│   └── processed/
│       ├── ml{0,6,12,18}all.csv       # 리드타임별 마스터 데이터 (지연시간_분 포함)
│       ├── ml{0,6,12,18}all.f.csv     # ↑ 모델링용 (지연시간_분 제거) ← 메인 모델링 입력
│       ├── df.ml*all(f).csv           # 이전 버전 마스터 데이터
│       └── final*.csv                 # 강수량 예보 파생변수 실험 데이터 (2021.07~)
├── notebooks/
│   ├── 01_crawling/           # Python·Selenium 기종/좌석수 크롤링, 운항 중단 확인 (결과는 data/raw/crawling/에 저장)
│   ├── 02_preprocessing_R/    # R 전처리·예보 매칭·EDA
│   │   ├── 01_운항데이터_정제.Rmd
│   │   ├── 02_결측보정_예보매칭.Rmd       # 결측 보정 → 예보 매칭 → 리드타임별 데이터셋 생성
│   │   └── 03_EDA.Rmd
│   ├── 03_modeling/
│   │   ├── 데마프로젝트2021-2025.ipynb   # 메인: 8개 모델 × 4 리드타임, threshold 최적화, 튜닝, 변수 중요도
│   │   ├── 데마프로젝트_모델링.ipynb      # 모델별 실험 (ExtraTrees, Balanced RF, MLP 등)
│   │   └── 04_SMOTE_변수선택.ipynb       # 계획시간 제거 + SMOTE 실험 (재작성본)
│   └── archive/               # 이전 버전 노트북 (크롤링 초기버전, 모델링 이전버전: SHAP·4-class 실험 포함)
├── models/                    # (.gitignore) 학습된 모델 pkl, RF는 개당 1.6~1.9GB
├── results/                   # 변수 중요도 csv, 그래프
│   └── figures/eda/           # README용 EDA 그림
└── trash/                     # (.gitignore) 이전 버전 데이터·무관 파일 (삭제 전 임시 보관)
```

## 파이프라인
| 단계 | 내용 | 코드 |
|---|---|---|
| 1. 운항 데이터 정제 | 시간 오타 수정, 상태–시간 모순 제거, 날짜 넘김 보정, 국내선 추출 | `02_preprocessing_R/01_*.Rmd` |
| 2. 기종·좌석수 수집 | 편명으로 구글·FlightAware 검색 크롤링 → 표기 통일, 항공사·기종 규칙으로 결측 보정 | `01_crawling/`, `02_*.Rmd` |
| 3. 반응변수 정의 | 출발/지연 지연시간 분포의 분위수 분석 → **30분 초과 = 지연**, 출발시간 없음 = 취소 | `01_*.Rmd`, `02_*.Rmd` |
| 4. TAF 파싱 | Ogimet TAF 원문 → BASE/BECMG/TEMPO 중 최악 기상을 `eff_*` 변수로 통합 | (파싱 코드 미보관, 결과만 `data/raw/taf/`) |
| 5. 예보–항공편 매칭 | 정시 기준 매칭, **예보 발표시각 < 계획 출발시각**만 사용(정보 누수 방지), 리드타임 4구간별로 최신 예보 1건 | `02_*.Rmd` |
| 6. EDA | 계절성, 풍속·돌풍·시정·운고·기온, 항공사·기종별 운항 상태 | `03_EDA.Rmd` |
| 7. 모델링 | RF·LightGBM·XGBoost·CatBoost·로지스틱·LDA·KNN·GBM, Stratified 5-Fold | `03_modeling/` |
| 8. 성능 개선 | 취소 threshold 최적화, XGBoost 튜닝, 계획시간 제거, SMOTE, 강수량 파생변수(미채택) | `03_modeling/` |

## EDA
코드: `notebooks/02_preprocessing_R/03_EDA.Rmd` (R ggplot2)

| | |
|:---:|:---:|
| <img src="results/figures/eda/01_status_ratio.png" width="380"> | <img src="results/figures/eda/02_monthly_cancel_rate.png" width="420"> |
| 운항 상태 비율 — 취소는 0.9%에 불과한 **극단적 불균형** | 월별 취소율 — **12~2월 겨울철**에 집중 (1월 2.47%, 12월 2.27%) |
| <img src="results/figures/eda/03_wind_speed.png" width="420"> | <img src="results/figures/eda/04_gust.png" width="420"> |
| 풍속 구간별 — 26kt부터 취소 급증, **36kt 이상은 전부 취소** | 돌풍 구간별 — 46kt 이상 취소 과반, **56kt 이상은 전부 취소** |
| <img src="results/figures/eda/05_weather_severity.png" width="420"> | <img src="results/figures/eda/06_temp_max.png" width="420"> |
| 기상 위험도별 — **눈(5)** 예보 시 취소 비율이 가장 높음 | 최고기온 0℃ 이하일 때 **취소가 약 70%** |

## 주요 결과 (리드타임 18–24h, 취소 클래스)
| 단계 | 취소 F1 |
|---|---|
| XGBoost 기본 | 0.356 |
| XGBoost + 취소 threshold 최적화 | 0.600 |
| XGBoost 튜닝 | 0.620 |
| RF + 계획시간 제거 + SMOTE | 0.642 |
| + 활주로 기준 정풍·횡풍 파생변수 | 0.647 (AUC 0.943) |

## 재현 시 참고
- 패키지: Python (pandas, scikit-learn, imbalanced-learn, xgboost, lightgbm, catboost, selenium, undetected-chromedriver), R (dplyr, lubridate, ggplot2, ggchicklet, patchwork)
- 기존 노트북과 Rmd는 원래 모든 파일이 한 폴더에 있던 상태에서 작성되었습니다. 다시 실행하려면 `read_csv("ml18all.f.csv")`를 `"../../data/processed/ml18all.f.csv"`처럼 경로를 바꿔 주세요. `04_SMOTE_변수선택.ipynb`는 새 구조 기준으로 작성되어 있습니다.
- `02_결측보정_예보매칭.Rmd`는 작업 기록을 정리한 버전으로, 다시 실행하면 기존 모델링 입력(`ml*all.f.csv`)과 같은 결과가 나오는 것을 확인했습니다. 강수량 파생변수 실험과 추가 탐색은 `archive/02_결측보정_예보매칭_강수실험_작업기록.Rmd`에 있습니다.
- 다음 원본은 보관되어 있지 않습니다: 항공정보포털 원본(`airport2022.csv`, `airport2325.csv`), 중간 산출물(`flightf.csv`), 기상청 강수 예보 원본, TAF 파싱 코드
