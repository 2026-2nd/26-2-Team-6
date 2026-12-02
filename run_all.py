"""전체 재현 실행기 — 원자료 다운로드부터 보고서 그림·표까지 순서대로 돌린다.

    python run_all.py               처음부터 끝까지 (step00 ~ 보고서 그림)
    python run_all.py --from 7      7단계부터 끝까지
    python run_all.py --only fig    보고서 그림·표만 다시 만들기
    python run_all.py --list        단계 목록만 보기

각 단계의 출력은 화면과 outputs/logs/<로그 이름>.log 에 함께 남긴다.
6.1 MLP 학습곡선 그림은 outputs/logs/step06_mlp.log 를 읽는다.

재현성: 모든 스크립트는 src/shared/config.py 의 SEED(42) 로 난수를 고정하고,
여기서도 자식 프로세스의 PYTHONHASHSEED 를 같은 값으로 지정한다.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "shared"))
import config  # noqa: E402

FIG = "report_figures"

# (키, 스크립트, 추가 인자, 로그 이름, 하는 일, 예상 시간)
STEPS = [
    ("0", "src/01_data/step00_download_bts.py", [], "step00_download_bts",
     "BTS 원자료 다운로드 (있으면 건너뜀)", "~10분"),
    ("1", "src/01_data/step01_make_labels.py", [], "step01_make_labels",
     "정제 + 10구간 정답", "~3분"),
    ("2", "src/01_data/step02_make_derived_features.py", [], "step02_make_derived_features",
     "파생 변수 2개", "~2분"),
    ("3", "src/01_data/step03_make_day_types.py", [], "step03_make_day_types",
     "출발지·도착지 유형 + 라벨 불가 행 제거", "~4분"),
    ("4", "src/02_eda/step04_eda_airports_causes.py", [], "step04_eda_airports_causes",
     "EDA, 공항 목록 결정 (보고서 그림 2)", "~2분"),
    ("5", "src/03_preprocess/step05_build_design_matrices.py", [], "step05_build_design_matrices",
     "설계행렬 두 벌", "~3분"),
    # step06 은 원래 실험과 같게 계열별로 따로 돌린다 (로그도 계열별)
    ("6", "src/04_train/step06_train_three_models.py", ["--only", "logistic"], "step06_logistic",
     "로지스틱 회귀 학습·튜닝", "~12분"),
    ("6", "src/04_train/step06_train_three_models.py", ["--only", "xgboost"], "step06_xgboost",
     "XGBoost 학습·튜닝", "~75분"),
    ("6", "src/04_train/step06_train_three_models.py", ["--only", "mlp"], "step06_mlp",
     "MLP 학습·튜닝", "~25분"),
    ("6b", "src/04_train/step06b_xgb_learning_curve.py", [], "step06b_xgb_learning_curve",
     "XGBoost 라운드별 곡선 (6.1 그림 입력)", "~100분"),
    ("7", "src/05_select_calibrate/step07_select_model.py", [], "step07_select_model",
     "모델 1개 선정", "~1분"),
    ("8", "src/05_select_calibrate/step08_calibrate_probs.py", [], "step08_calibrate_probs",
     "확률 보정", "~1분"),
    ("9", "src/06_service/step09_evaluate_service.py", [], "step09_evaluate_service",
     "서비스 검증 (전체 + 25칸)", "~5분"),
    # 보고서 그림·표 (보고서 절 순서)
    ("fig", f"{FIG}/3.2_eda/make_eda_figures.py", [], "fig_3.2_make_eda_figures",
     "3.2 EDA 그림·표", "~2분"),
    ("fig", f"{FIG}/6.1_model_comparison/learning_curves.py", [], "fig_6.1_learning_curves",
     "6.1 학습곡선 3장", "~1분"),
    ("fig", f"{FIG}/6.1_model_comparison/val_logloss_bar.py", [], "fig_6.1_val_logloss_bar",
     "6.1 모델별 검증 Log Loss", "~1분"),
    ("fig", f"{FIG}/6.2_calibration/calibration_val_table.py", [], "fig_6.2_calibration_val_table",
     "6.2 검증 구간 보정 전후 표", "~1분"),
    ("fig", f"{FIG}/6.2_calibration/calibration_figure.py", [], "fig_6.2_calibration_figure",
     "6.2 경계별 보정 전후 그림", "~1분"),
    ("fig", f"{FIG}/6.4_service_example/find_example.py", [], "fig_6.4_find_example",
     "6.4 예시 편 후보 찾기", "~1분"),
    ("fig", f"{FIG}/6.4_service_example/save_example.py", [], "fig_6.4_save_example",
     "6.4 예시 편 표 저장", "~1분"),
    ("fig", f"{FIG}/6.4_service_example/example_cdf_figure.py", [], "fig_6.4_example_cdf_figure",
     "6.4 예시 편 누적확률 그림", "~1분"),
    ("fig", f"{FIG}/7.2_analysis/year_and_cell_analysis.py", [], "fig_7.2_year_and_cell_analysis",
     "7.2 연도별·칸별 분석 수치", "~2분"),
]
KEYS = list(dict.fromkeys(step[0] for step in STEPS))   # 0 1 2 3 4 5 6 6b 7 8 9 fig


def run(script: str, extra: list[str], log_name: str) -> int:
    """스크립트 하나를 실행하고 출력을 화면과 로그 파일에 같이 남긴다."""
    env = {**os.environ,
           "PYTHONHASHSEED": str(config.SEED),   # 해시 난수 고정
           "PYTHONIOENCODING": "utf-8"}          # 한글 로그가 깨지지 않게
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.LOG_DIR / f"{log_name}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(ROOT / script), *extra],
                                cwd=ROOT, env=env, text=True, encoding="utf-8",
                                errors="replace", stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", choices=KEYS, default="0")
    parser.add_argument("--only", choices=KEYS)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for key, script, extra, _, what, span in STEPS:
            print(f"  {key:>3}  {script + ' ' + ' '.join(extra):<62} {what}  ({span})")
        return 0

    if args.only:
        todo = [s for s in STEPS if s[0] == args.only]
    else:
        todo = [s for s in STEPS if KEYS.index(s[0]) >= KEYS.index(args.start)]

    started = time.time()
    for key, script, extra, log_name, what, _ in todo:
        print(f"\n{'=' * 70}\n[{key}] {script} {' '.join(extra)} — {what}\n{'=' * 70}",
              flush=True)
        step_started = time.time()
        code = run(script, extra, log_name)
        if code != 0:
            print(f"\n[{key}] {script} 실패 (코드 {code})", file=sys.stderr)
            return code
        print(f"\n[{key}] 완료 — {(time.time() - step_started) / 60:.1f}분", flush=True)

    print(f"\n전체 완료 — {(time.time() - started) / 60:.0f}분")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
