"""H4 dose-splitting prediction for prompt mixing (P): with prompts split 50/50, each environment gets about
half the steps, so s_P(300) ~ s_brevity(150) + s_informality(150) (seed-mean signatures at checkpoint 150).
Reports the predicted norm ratio over the additive 0.5 s_b(300) + 0.5 s_i(300) and the predicted NNLS fitted
weights on the full single-environment signatures, using h4_pair.py's study, noise scale and drift correction.

    python p_dose_pred.py --envs brevity informality --out ../results/pb/h4_p_dose_prediction_brev_inf.json
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import analysis as A
import basis as Bm

POOL = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal"]
ap = argparse.ArgumentParser(); ap.add_argument("--envs", nargs=2, required=True)
ap.add_argument("--panel", default="../results/pb/panel"); ap.add_argument("--out", required=True)
a = ap.parse_args(); e1, e2 = a.envs
st = Bm.Study(Path(a.panel), pool=POOL)
s1, s2 = A.env_u(st, e1), A.env_u(st, e2)
want = [f"{e}_s{s}_ck150" for e in (e1, e2) for s in (0, 1)]
missing = [t for t in want if t not in st.delta]
if missing:
    raise SystemExit(f"missing checkpoint panels {missing}: the prediction needs both seeds of both environments")
h1 = A.u(st, [f"{e1}_s0_ck150", f"{e1}_s1_ck150"]); h2 = A.u(st, [f"{e2}_s0_ck150", f"{e2}_s1_ck150"])
add = 0.5 * s1 + 0.5 * s2; pred = h1 + h2
m = A.finite(add, s1, s2, pred)
coef = nnls(np.stack([s1, s2], 1)[m], pred[m])[0]
res = {"envs": [e1, e2], "prediction": "s_P(300) = s_e1(150) + s_e2(150), seed means",
       "predicted_norm_ratio": float(np.linalg.norm(pred[m]) / np.linalg.norm(add[m])),
       "predicted_fitted_weights": coef.tolist(),
       "ck150_over_300_norm": [float(np.linalg.norm(h1[m]) / np.linalg.norm(s1[m])), float(np.linalg.norm(h2[m]) / np.linalg.norm(s2[m]))],
       "tags_used": [t for t in want if t in st.delta]}
Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
