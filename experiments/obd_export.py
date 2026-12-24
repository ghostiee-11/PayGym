"""Open Bandit Dataset reproduction, step 1 (runs in .venv-obp, where obp 0.5.7 lives).

    uv venv --python 3.10 .venv-obp   # obp pins torch 1.12 (Python <= 3.10) and numpy 1.23.5
    uv pip install --python .venv-obp/bin/python obp==0.5.7 "matplotlib<3.9"
    .venv-obp/bin/python experiments/obd_export.py [campaign]

The OBP protocol (Saito et al. 2021): estimate the value of the Bernoulli TS policy from
the uniform-random policy's log, against BTS's on-policy mean click as ground truth. Uses the
small sample bundled with obp. Writes out/obd/<campaign>.npz (arrays for PayGym's
estimators) and out/obd/<campaign>_obp.json (obp's own estimates on the same inputs).
Step 2 is experiments/obd_compare.py in the project venv.
"""

import json
import sys
from pathlib import Path

import numpy as np
from obp.dataset import OpenBanditDataset
from obp.ope import (
    DirectMethod,
    DoublyRobust,
    DoublyRobustWithShrinkage,
    InverseProbabilityWeighting,
    RegressionModel,
    SelfNormalizedInverseProbabilityWeighting,
    SwitchDoublyRobust,
)
from obp.policy import BernoulliTS
from sklearn.linear_model import LogisticRegression

SEED = 12345
FIXED = {"switch_dr": 50.0, "dr_shrinkage": 500.0}  # thresholds for the agreement check

if __name__ == "__main__":
    campaign = sys.argv[1] if len(sys.argv) > 1 else "all"
    obd = OpenBanditDataset(behavior_policy="random", campaign=campaign)
    fb = obd.obtain_batch_bandit_feedback()
    bts = BernoulliTS(
        n_actions=obd.n_actions,
        len_list=obd.len_list,
        is_zozotown_prior=True,
        campaign=campaign,
        random_state=SEED,
    )
    action_dist = bts.compute_batch_action_dist(n_sim=100_000, n_rounds=fb["n_rounds"])
    truth = OpenBanditDataset.calc_on_policy_policy_value_estimate(
        behavior_policy="bts", campaign=campaign
    )
    reg = RegressionModel(
        n_actions=obd.n_actions,
        len_list=obd.len_list,
        action_context=obd.action_context,
        base_model=LogisticRegression(max_iter=10_000, C=100, random_state=SEED),
    )
    q_hat = reg.fit_predict(
        context=fb["context"],
        action=fb["action"],
        reward=fb["reward"],
        position=fb["position"],
        pscore=fb["pscore"],
        n_folds=3,
        random_state=SEED,
    )
    kw = {
        "reward": fb["reward"],
        "action": fb["action"],
        "position": fb["position"],
        "pscore": fb["pscore"],
        "action_dist": action_dist,
        "estimated_rewards_by_reg_model": q_hat,
    }
    ests = {
        "ips": InverseProbabilityWeighting(),
        "snips": SelfNormalizedInverseProbabilityWeighting(),
        "dm": DirectMethod(),
        "dr": DoublyRobust(),
        "switch_dr": SwitchDoublyRobust(lambda_=FIXED["switch_dr"]),
        "dr_shrinkage": DoublyRobustWithShrinkage(lambda_=FIXED["dr_shrinkage"]),
    }
    obp_values = {}
    for name, est in ests.items():
        args = {k: v for k, v in kw.items() if k in est.estimate_policy_value.__code__.co_varnames}
        obp_values[name] = float(est.estimate_policy_value(**args))
    out = Path("out/obd")
    out.mkdir(parents=True, exist_ok=True)
    n, pos = fb["n_rounds"], fb["position"]
    np.savez_compressed(
        out / f"{campaign}.npz",
        action=fb["action"],
        reward=fb["reward"].astype(float),
        pscore=fb["pscore"],
        target=action_dist[np.arange(n), :, pos],  # pi_e(. | x_i) at the logged position
        q_hat=q_hat[np.arange(n), :, pos],
    )
    meta = {
        "campaign": campaign,
        "n_rounds": int(n),
        "n_actions": int(obd.n_actions),
        "truth_bts_on_policy": float(truth),
        "random_on_policy": float(fb["reward"].mean()),
        "fixed_thresholds": FIXED,
        "obp": obp_values,
    }
    (out / f"{campaign}_obp.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
