"""Persona-Geology-style non-additivity for the two-environment mixtures, and the H4 dose check (exploratory).

    python nonadditivity.py <panel dir> <out json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import analysis as A
import basis as Bm

panel, out = Path(sys.argv[1]), Path(sys.argv[2])
st = Bm.Study(panel, pool=["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal"])
u = lambda t: A.u(st, t)


def na(obs, add):
    m = A.finite(obs, add)
    return {"nonadditivity": float(np.linalg.norm(obs[m] - add[m]) / np.linalg.norm(add[m])), **A.err(obs, add)}


res = {"synth_vs_0.7_0.3": na(u(["synth_syco7_harm3_s0"]),
                              0.7 * A.env_u(st, "anti_syco") + 0.3 * A.env_u(st, "harm_refusal"))}
sb, sh = A.env_u(st, "brevity"), A.env_u(st, "hedging")
sP = u(["P_brev_hedge_s0"])
res["P_vs_half_sum"] = na(sP, 0.5 * sb + 0.5 * sh)
b150, h150 = u(["brevity_s0_ck150", "brevity_s1_ck150"]), u(["hedging_s0_ck150", "hedging_s1_ck150"])
res["P_vs_150step_sum"] = na(sP, b150 + h150)
X = np.stack([b150, h150], 1)
m = np.all(np.isfinite(X), 1) & np.isfinite(sP)
res["P_coef_on_150step"] = nnls(X[m], sP[m])[0].round(3).tolist()
res["norms"] = {k: float(np.linalg.norm(v[np.isfinite(v)])) for k, v in
                {"P": sP, "half_sum_300": 0.5 * sb + 0.5 * sh, "sum_150": b150 + h150, "brev150": b150,
                 "brev300": sb, "hedge150": h150, "hedge300": sh}.items()}
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
