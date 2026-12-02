# 확률로 알 수 있는 항공편 실제 도착 시각

기계학습기초(AAI332) 2026-2학기 6조 프로젝트 저장소

예약 시점에 알 수 있는 정보로 항공편 도착 지연의 확률분포를 예측하고, 80% 확률로 지켜지는 최대 지연 시간(보장 지연)을 제시한다.

---

## 1. 프로젝트 개요

미국 교통통계국(BTS)의 2022~2026년 여름(6·7·8월) 국내선 운항 자료로 도착 지연을 10개 클래스(지연 9구간과 미도착)로 예측한다. 예약 시점에는 운항 당일 공항의 상황을 알 수 없으므로, 출발 공항과 도착 공항에 다섯 가지 유형(정상일, 항공사귀책일, 연결편붕괴일, 공역혼잡일, 날씨일)을 각각 대입한 25개 조합마다 보장 지연을 계산한다.

| 구분 | 내용 |
|---|---|
| 입력 | 13개 변수 (기존 변수 9개, 파생 변수 2개, 유형 변수 2개) |
| 출력 | 10개 클래스 확률 → 누적확률이 처음 0.80 이상이 되는 경계 = 보장 지연 |
| 모델 | 다항 로지스틱 회귀, MLP, XGBoost 비교 후 MLP 채택, Isotonic Regression 확률 보정 |
| 평가 | 2026년 평가 구간에서 약속 이행률, 평균 보장 지연, 보장 불가 비율 |

### 팀 구성

| 학번 | 이름 |
|---|---|
| 202220236 | 신재웅 (팀장) |
| 202127984 | 방연 |
| 202222210 | NGUYEN LUONG TRUNG HIEU |
| 202221360 | 박서현 |

---

## 2. 실행 환경

| 항목 | 내용 |
|---|---|
| 운영체제 | Windows (GPU 불필요, CPU만 사용) |
| Python | 3.15.2 |
| 저장 공간 | 원자료와 중간 산출물(`data/`) 약 1GB |
| 한글 폰트 | 그림 스크립트는 맑은 고딕(Malgun Gothic, Windows 기본 폰트)을 사용 |

라이브러리 버전은 `requirements.txt`에 고정되어 있다.

| 라이브러리 | 버전 |
|---|---|
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| torch | 2.15.0+cpu |
| matplotlib | 3.11.2 |
| pyarrow | 26.0.0 |
| joblib | 1.6.0 |

Windows 이외의 운영체제에서는 맑은 고딕이 없으므로, 그림 스크립트의 `plt.rcParams["font.family"]` 값을 설치된 한글 폰트로 바꾸어 실행한다. 폰트는 그림의 글꼴에만 영향을 주며 수치 결과에는 영향이 없다.

---

## 3. 설치

```
git clone https://github.com/2026-2nd/26-2-Team-6.git
cd 26-2-Team-6
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`에 PyTorch CPU 저장소 주소가 포함되어 있어 위 명령 한 번으로 `torch==2.15.0+cpu`까지 설치된다.

---

## 4. 실행 방법

### 4.1 전체 재현

```
python run_all.py
```

원자료 다운로드부터 보고서 그림·표 생성까지 순서대로 실행한다. 전체 소요 시간은 약 4시간이며, 대부분은 모델 학습(step06, step06b)이다. 각 단계의 출력은 화면과 `outputs/logs/`에 함께 기록된다.

### 4.2 단계 목록

`python run_all.py --list`로 확인할 수 있다.

| 키 | 스크립트 | 내용 | 예상 시간 |
|---|---|---|---|
| 0 | `src/01_data/step00_download_bts.py` | BTS 원자료 다운로드 (이미 있으면 건너뜀) | 약 10분 |
| 1 | `src/01_data/step01_make_labels.py` | 정제와 10구간 정답 생성 | 약 3분 |
| 2 | `src/01_data/step02_make_derived_features.py` | 파생 변수 2개 생성 | 약 2분 |
| 3 | `src/01_data/step03_make_day_types.py` | 출발지·도착지 유형 생성, 라벨 불가 행 제거 | 약 4분 |
| 4 | `src/02_eda/step04_eda_airports_causes.py` | EDA, 공항 목록 결정 | 약 2분 |
| 5 | `src/03_preprocess/step05_build_design_matrices.py` | 설계행렬 생성 (트리용, 선형·MLP용) | 약 3분 |
| 6 | `src/04_train/step06_train_three_models.py` | 세 모델 학습·튜닝 (계열별로 세 번 실행) | 약 2시간 |
| 6b | `src/04_train/step06b_xgb_learning_curve.py` | XGBoost 라운드별 학습곡선 | 약 100분 |
| 7 | `src/05_select_calibrate/step07_select_model.py` | 검증 Log Loss로 모델 선정 | 약 1분 |
| 8 | `src/05_select_calibrate/step08_calibrate_probs.py` | 확률 보정 | 약 1분 |
| 9 | `src/06_service/step09_evaluate_service.py` | 평가 구간 서비스 검증 (전체, 25개 조합) | 약 5분 |
| fig | `report_figures/` 아래 스크립트 9개 | 보고서 그림·표 생성 | 약 10분 |

---

## 5. 데이터

| 항목 | 내용 |
|---|---|
| 출처 | 미국 교통통계국(Bureau of Transportation Statistics), Reporting Carrier On-Time Performance (1987-present) |
| 주소 | https://www.transtats.bts.gov/ (월별 파일: `https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{연도}_{월}.zip`) |
| 라이선스 | 미국 연방 정부 저작물, 퍼블릭 도메인 |
| 다운로드 날짜 | 2026년 11월 13일 (월별 기록은 `step00` 실행 시 `data/raw/download_log.csv`에 남는다) |
| 범위 | 2022~2026년 6·7·8월, 미국 국내선 전체 |
| 규모 | 원자료 9,102,252편 중 출발지·도착지 유형을 모두 부여할 수 있는 7,990,969편을 분석 |

연도 단위로 분할한다. 같은 날짜와 공항을 공유하는 항공편이 학습과 평가에 함께 들어가지 않도록 하기 위해서이며, 테스트 구간은 최종 평가에만 사용한다.

| 구분 | 연도 | 항공편 수 | 용도 |
|---|---|---|---|
| 학습 | 2022~2024 | 4,737,994 | 전처리 기준 적합, 모델 학습 |
| 검증 | 2025 | 1,628,703 | 하이퍼파라미터 비교, 모델 선정, 확률 보정 |
| 테스트 | 2026 | 1,624,272 | 최종 서비스 평가 |

원자료와 중간 산출물, 모델 파일은 약 1GB이므로 저장소에 넣지 않는다(`.gitignore`의 `data/`). `step00`부터 실행하면 다시 만들어진다.

---

## 6. 재현성과 시드 관리

- 모든 난수는 `src/shared/config.py`의 `SEED = 42` 하나에서 나온다.
- 각 스크립트는 시작할 때 `config.set_seeds()`를 호출해 Python `random`, NumPy, PyTorch의 난수를 고정하고, PyTorch의 결정론적 연산을 사용하도록 설정한다.
- XGBoost는 `seed=SEED`, scikit-learn은 `random_state=SEED`, MLP의 미니배치 셔플은 `np.random.default_rng(SEED)`를 사용한다.
- `run_all.py`는 각 스크립트를 실행하기 전에 `PYTHONHASHSEED`를 같은 값으로 지정한다.
- 경계값, 연도, 탐색 범위 등 모든 상수는 `src/shared/config.py`에 모여 있다.

---

## 7. 저장소 구조

```
26-2-Team-6/
├── README.md
├── requirements.txt                    라이브러리 버전
├── run_all.py                          전체 재현 실행기
├── src/                                실험 파이프라인
│   ├── shared/                         모든 단계가 함께 쓰는 모듈
│   │   ├── config.py                   경로, 상수, SEED, set_seeds()
│   │   ├── common.py                   데이터 읽기, 예측, 지표, 보장 지연 계산
│   │   └── plotting.py                 그림 공통 설정
│   ├── 01_data/                        데이터 수집, 정답, 변수 생성 (step00~03)
│   ├── 02_eda/                         EDA, 공항 목록 결정 (step04)
│   ├── 03_preprocess/                  설계행렬 생성 (step05)
│   ├── 04_train/                       세 모델 학습, XGBoost 학습곡선 (step06, step06b)
│   ├── 05_select_calibrate/            모델 선정, 확률 보정 (step07, step08)
│   └── 06_service/                     서비스 검증 (step09)
├── report_figures/                     보고서 그림·표와 생성 코드 (보고서 절 번호별)
│   ├── 3.2_eda/
│   ├── 6.1_model_comparison/
│   ├── 6.2_calibration/
│   ├── 6.4_service_example/
│   └── 7.2_analysis/
├── outputs/
│   ├── results/                        단계별 수치 (csv, json)
│   └── logs/                           단계별 실행 로그
└── data/                               원자료, 중간 산출물, 모델 (저장소 미포함, 실행 시 생성)
```

---

## 8. 보고서 그림·표와 생성 코드

| 보고서 | 내용 | 생성 코드 | 파일 |
|---|---|---|---|
| 3.2.1 | 도착 지연 클래스 분포 | `report_figures/3.2_eda/make_eda_figures.py` | `fig3_2_1_delay_distribution.png` |
| 3.2.2 | 원인별 누적 지연 시간 비중 | `src/02_eda/step04_eda_airports_causes.py` | `report_figures/3.2_eda/fig3_2_2_cause_share.png` |
| 3.2.3 | 예정 출발 시간대별 15분 이내 도착률 | `report_figures/3.2_eda/make_eda_figures.py` | `fig3_2_3_hour_ontime.png` |
| 3.2.4 | 25개 조합의 편 수, 날짜 수 | `report_figures/3.2_eda/make_eda_figures.py` | `fig3_2_4_cell_flights.png`, `fig3_2_4_cell_airport_days.png` |
| 3.2.5 | 공항별 운항 기록 (본문 수치) | `report_figures/3.2_eda/make_eda_figures.py` | `table3_2_5_airport_summary.csv` |
| 3.2.6 | 입력 변수별 도착 지연 10구간 Cramér's V | `report_figures/3.2_eda/make_eda_figures.py` | `fig3_2_6_feature_target.png`, `table3_2_6_feature_target.csv` |
| 6.1 | 로지스틱 회귀, MLP, XGBoost 학습곡선 | `report_figures/6.1_model_comparison/learning_curves.py` | `fig6_1_curve_logistic.png`, `fig6_1_curve_mlp.png`, `fig6_1_curve_xgboost.png` |
| 6.1 | 모델별 검증 Log Loss | `report_figures/6.1_model_comparison/val_logloss_bar.py` | `fig6_1_val_logloss.png` |
| 6.2 | 검증 구간 경계별 예측과 실제 차이 | `report_figures/6.2_calibration/calibration_figure.py` | `fig6_2_calibration_error_by_edge_before_after.png` |
| 6.2 | 보정 전후 비교 표 (검증 2025) | `report_figures/6.2_calibration/calibration_val_table.py` | `val_calibration.csv` |
| 6.2 | 보정 전후 비교 표 (평가 2026) | `src/06_service/step09_evaluate_service.py` | `outputs/results/step09_calibration_test.csv` |
| 6.3 | 전체 결과, 조합별 이행률, 평균 보장 지연·보장 불가 비율 | `src/06_service/step09_evaluate_service.py` | `outputs/results/step09_overall.csv`, `step09_cell_rate.csv`, `step09_cell_delay.csv` |
| 6.4 | 서비스 예시 항공편과 누적확률 | `report_figures/6.4_service_example/find_example.py`, `save_example.py`, `example_cdf_figure.py` | `example_flight.csv`, `fig6_4_example_cdf.png` |
| 7.2.2 | 연도별 지연 추세와 예측-실제 차이 | `report_figures/7.2_analysis/year_and_cell_analysis.py` | `year_summary.csv` |
| 7.2.3 | 보장 경계 누적확률, 칸별 올려 잡기 초과분과 확률-이행률 차이 | `report_figures/7.2_analysis/year_and_cell_analysis.py` | `test_reached_prob.csv`, `test_cell_promise_gap.csv` |

---

## 9. 주요 결과

| 항목 | 값 | 근거 파일 |
|---|---|---|
| 검증 Log Loss (MLP / XGBoost / 로지스틱 회귀) | 1.351091 / 1.351794 / 1.373743 | `outputs/results/step06_best.csv` |
| 평가 CDF 신뢰도 오차 (보정 전 → 후) | 0.015704 → 0.011507 | `outputs/results/step09_calibration_test.csv` |
| 평가 약속 이행률 (목표 0.80) | 0.8310 | `outputs/results/step09_overall.csv` |
| 평균 보장 지연 | 41.48분 | `outputs/results/step09_overall.csv` |
| 보장 불가 비율 | 0.0131 | `outputs/results/step09_overall.csv` |

25개 조합 중 23개 조합에서 약속 이행률 0.80 이상을 달성했으며, 출발지 날씨일·도착지 날씨일(0.7496)과 출발지 날씨일·도착지 공역혼잡일(0.7843) 두 조합은 목표에 미달했다.
