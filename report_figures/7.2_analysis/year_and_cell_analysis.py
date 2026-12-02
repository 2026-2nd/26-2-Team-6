"""7.2 해당 성능이 나온 이유 — 보고서 7.2.2·7.2.3 의 수치를 만든다.

읽기  data/prep/, data/model/ (MLP·보정기)
쓰기  year_summary.csv            7.2.2 연도별 정답 분포와 예측-실제 차이
      test_cell_calibration.csv   평가 2026 칸별 보정 후 오차
      test_reached_prob.csv       7.2.3 보장 경계에서의 누적확률 평균 (0.8505)
      test_cell_promise_gap.csv   7.2.3 칸별 올려 잡기 초과분과 확률-이행률 차이
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUT = Path(__file__).parent
SRC = OUT.parents[1] / "src" / "shared"
sys.path.insert(0, str(SRC))

import common  # noqa: E402
import config  # noqa: E402

config.set_seeds()  # 난수 고정 (SEED=42)

NAMES = config.SCENARIO_NAMES
cal = joblib.load(config.MODEL_DIR / "calibrator.joblib")


def edge_errors(curve, y, delay):
    arrived = y < config.NOARRIVE
    return [curve[:, i].mean() - (arrived & (delay <= e)).mean()
            for i, e in enumerate(config.EDGES)]


# 1) 연도별 정답 분포 + MLP 보정 전 예측 평균 vs 실제
year_rows = []
for split in ("train", "val", "test"):
    y = common.load_y(split)
    meta = common.load_meta(split)
    delay = meta["arr_delay_min"].to_numpy("float64")
    year = pd.to_datetime(meta["FlightDate"]).dt.year.to_numpy()
    curve = common.cdf(common.predict_split("mlp", split))
    for yr in np.unique(year):
        m = year == yr
        errs = edge_errors(curve[m], y[m], delay[m])
        so = meta["scen_origin"].to_numpy()[m]
        year_rows.append({
            "연도": yr, "분할": split, "편수": int(m.sum()),
            "정시(≤0분)": round(float((y[m] == 0).mean()), 4),
            "15분 이내": round(float((y[m] <= 1).mean()), 4),
            "60분 초과 도착": round(float(((y[m] >= 4) & (y[m] < config.NOARRIVE)).mean()), 4),
            "미도착": round(float((y[m] == config.NOARRIVE).mean()), 4),
            "출발지 날씨일 비율": round(float((so == 4).mean()), 4),
            "15분 경계 예측-실제": round(float(errs[1]), 6),
            "30분 경계 예측-실제": round(float(errs[2]), 6),
            "8경계 평균 예측-실제": round(float(np.mean(errs)), 6),
            "CDF 보정오차": round(float(np.mean(np.abs(errs))), 6),
        })
pd.DataFrame(year_rows).to_csv(OUT / "year_summary.csv", index=False, encoding="utf-8-sig")

# 2) 평가 2026 칸별 보정 후 오차 (검산: 전체 CDF 보정오차 = 0.011507)
y = common.load_y("test")
meta = common.load_meta("test")
delay = meta["arr_delay_min"].to_numpy("float64")
curve = cal.transform(common.predict_split("mlp", "test"))
total = np.mean(np.abs(edge_errors(curve, y, delay)))
print(f"검산 전체 CDF 보정오차 (보정 후, 2026) = {total:.6f}")
so, sd = meta["scen_origin"].to_numpy(), meta["scen_dest"].to_numpy()
rows = []
for o in range(5):
    for d in range(5):
        m = (so == o) & (sd == d)
        errs = edge_errors(curve[m], y[m], delay[m])
        rows.append({"출발지 유형": NAMES[o], "도착지 유형": NAMES[d], "편수": int(m.sum()),
                     "8경계 평균 예측-실제": round(float(np.mean(errs)), 6),
                     "CDF 보정오차": round(float(np.mean(np.abs(errs))), 6),
                     "낙관 경계 수": int(sum(e > 0 for e in errs)),
                     "60분 경계 예측-실제": round(float(errs[3]), 6)})
pd.DataFrame(rows).to_csv(OUT / "test_cell_calibration.csv", index=False, encoding="utf-8-sig")

# 3) 보장 경계에서의 보정 누적확률 (0.80 을 얼마나 넘겨서 닿는가), 평가 2026
y = common.load_y("test")
meta = common.load_meta("test")
curve = cal.transform(common.predict_split("mlp", "test"))
guaranteed, has = common.guarantee(curve)
idx = np.searchsorted(config.EDGES, guaranteed)
reached = curve[np.arange(len(curve)), idx][has]
pd.DataFrame([{
    "약속 가능 편수": int(has.sum()),
    "보장 경계에서 누적확률 평균": round(float(reached.mean()), 4),
    "중앙값": round(float(np.median(reached)), 4),
    "0.85 이상 비율": round(float((reached >= 0.85).mean()), 4),
}]).to_csv(OUT / "test_reached_prob.csv", index=False, encoding="utf-8-sig")
print(open(OUT / "test_reached_prob.csv", encoding="utf-8-sig").read())

# 4) 7.2.3 칸별 '올려 잡기 초과분'과 '모델이 말한 확률 - 실제 이행률', 평가 2026
#    올려 잡기 초과분 = 보장 경계에서의 보정 누적확률 평균 - 0.80
#    말한 확률 - 실제 = 보장 경계에서의 보정 누적확률 평균 - 실제 이행률 (step09 와 같은 판정)
reached_all = curve[np.arange(len(curve)), idx]
delay = meta["arr_delay_min"].to_numpy("float64")
kept = (y < config.NOARRIVE) & (delay <= guaranteed)
so, sd = meta["scen_origin"].to_numpy(), meta["scen_dest"].to_numpy()
rows = []
for name_o, name_d, m in ([("전체", "전체", has)] +
                          [(NAMES[o], NAMES[d], (so == o) & (sd == d) & has)
                           for o in range(5) for d in range(5)]):
    said, actual = float(reached_all[m].mean()), float(kept[m].mean())
    rows.append({"출발지 유형": name_o, "도착지 유형": name_d, "약속 가능 편수": int(m.sum()),
                 "보장 경계 누적확률 평균": round(said, 4), "실제 이행률": round(actual, 4),
                 "올려 잡기 초과분": round(said - config.CONFIDENCE, 4),
                 "말한 확률 - 실제 이행률": round(said - actual, 4)})
pd.DataFrame(rows).to_csv(OUT / "test_cell_promise_gap.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).to_string(index=False))
