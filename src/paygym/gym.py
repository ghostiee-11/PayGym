"""Gymnasium wrapper: one step routes one transaction (optional extra: paygym[gym]).

Reward is the number of successes whose feedback matured since the last step, so delayed
UPI outcomes arrive late, as they do in production. `info["feedback"]` carries the
matured FeedbackBatch objects for agents that attribute rewards to transactions. Logged
propensities are one-hot: a Gymnasium agent does not report its action probabilities.
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from paygym.core.types import ContextBatch, Decision, InvalidDecisionError
from paygym.env.engine import RunResult, simulate
from paygym.scenarios import make


class PayGymEnv(gymnasium.Env):
    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, scenario_id: str, **overrides: Any) -> None:
        self.world = make(scenario_id, **overrides)
        w = self.world
        g = w.n_gateways
        self.action_space = spaces.Discrete(g)
        self.observation_space = spaces.Dict(
            {
                "issuer": spaces.Discrete(w.n_issuers),
                "method": spaces.Discrete(w.n_methods),
                "attempt_no": spaces.Discrete(w.max_attempts + 1),
                "amount": spaces.Box(0.0, np.inf, (1,), np.float64),
                "ts": spaces.Box(0.0, w.horizon_s, (1,), np.float64),
                "eligible": spaces.MultiBinary(g),
            }
        )
        self.result: RunResult | None = None
        self._ctx: ContextBatch | None = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        run_seed = seed if seed is not None else int(self.np_random.integers(2**31))
        self._sim = simulate(self.world, run_seed, "gym")
        self.result, self._fb, self._reward = None, [], 0.0
        self._advance(None)  # the first send must be None
        return self._obs(), {}

    def step(self, action: int):
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("episode is over; call reset()")
        if not ctx.eligible[self._i, action]:
            raise InvalidDecisionError(f"gateway {action} is not eligible for this transaction")
        self._actions[self._i] = action
        self._i += 1
        if self._i == len(ctx):
            prop = np.zeros(ctx.eligible.shape)
            prop[np.arange(len(ctx)), self._actions] = 1.0
            self._advance(Decision(self._actions, prop))
        reward, info = self._reward, {"feedback": self._fb}
        self._reward, self._fb = 0.0, []
        return self._obs(), reward, self.result is not None, False, info

    def _advance(self, reply: Decision | None) -> None:
        """Send a reply, then answer engine requests until it asks for actions, or ends."""
        try:
            msg = self._sim.send(reply)
            while msg[0] != "act":
                if msg[0] == "update":
                    self._fb.append(msg[1])
                    self._reward += float(msg[1].outcome.sum())
                msg = self._sim.send(None)
        except StopIteration as stop:
            self.result, self._ctx = stop.value, None
            return
        self._ctx, self._i = msg[1], 0
        self._actions = np.empty(len(msg[1]), np.int64)

    def _obs(self) -> dict[str, Any]:
        c, i = self._ctx, self._i
        if c is None:
            g = self.world.n_gateways
            z = np.zeros(1)
            return {
                "issuer": 0,
                "method": 0,
                "attempt_no": 0,
                "amount": z,
                "ts": z,
                "eligible": np.zeros(g, np.int8),
            }
        return {
            "issuer": int(c.issuer[i]),
            "method": int(c.method[i]),
            "attempt_no": int(c.attempt_no[i]),
            "amount": np.array([c.amount[i]]),
            "ts": np.array([c.ts[i]]),
            "eligible": c.eligible[i].astype(np.int8),
        }
