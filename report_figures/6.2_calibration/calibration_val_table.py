"""6.2 검증 2025 보정 전후 표 (val_calibration.csv).

step09_evaluate_service.py 와 같은 함수(common.log_loss, cdf_calibration_error, promise_table)를
같은 보정기(calibrator.joblib)로 2025 에 적용한다.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT.parents[1] / "src" / "shared"))
import common  # noqa: E402
import config  # noqa: E402

config.set_seeds()  # 난수 고정 (SEED=42)

cal = joblib.load(config.MODEL_DIR / "calibrator.joblib")


def load(split):
    y = common.load_y(split)
    delay = common.load_meta(split)["arr_delay_min"].to_numpy("float64")
    raw = common.predict_split("mlp", split)
    return y, delay, raw


# 검증 2025 보정 전후
y, delay, raw = load("val")
rows = []
for stage, probs, curve in (("보정 전", raw, common.cdf(raw)),
                            ("보정 후", cal.transform_probs(raw), cal.transform(raw))):
    rows.append({"단계": stage,
                 "log_loss": round(common.log_loss(probs, y), 6),
                 "cdf_보정오차": round(common.cdf_calibration_error(curve, y, delay), 6),
                 **common.promise_table(curve, y, delay)})
pd.DataFrame(rows).to_csv(OUT / "val_calibration.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).to_string())

