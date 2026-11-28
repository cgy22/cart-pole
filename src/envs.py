"""CartPole environment factories.

We do not re-implement the physics: the benchmark is Gymnasium's CartPole-v1 and
the observation / termination semantics quoted in the report are read straight
from the upstream environment.  What we add is the ability to run the *same*
dynamics under a different time limit, because the standard 500-step cap hides
whether the agent can balance indefinitely.

MDP (mirrored in ``MDP_SPEC`` for the report):

    S : s = (x, dx/dt, theta, dtheta/dt) in R^4, continuous
    A : {0: push left, 1: push right}, |A| = 2
    P : deterministic; semi-implicit Euler with tau = 0.02 s
    R : +1 per surviving step (Gymnasium default)
        Sutton-Barto variant: 0 on survival, -1 on failure
    g : gamma = 0.99
    termination: |theta| > 12 deg (0.2095 rad) or |x| > 2.4
"""

from __future__ import annotations

import gymnasium as gym

_ENTRY_POINT = "gymnasium.envs.classic_control.cartpole:CartPoleEnv"

# (env_id, max_episode_steps, sutton_barto_reward)
_CUSTOM_ENVS = (
    ("CartPole-Long2000-v1", 2000, False),
    ("CartPole-Unbounded-v1", None, False),
    ("CartPole-SuttonBarto-v1", 500, True),
)

_HORIZON_TO_ID = {
    500: "CartPole-v1",
    2000: "CartPole-Long2000-v1",
    None: "CartPole-Unbounded-v1",
}


def register_custom_envs() -> None:
    """Register the horizon variants once (idempotent)."""
    for env_id, limit, sutton in _CUSTOM_ENVS:
        try:
            gym.spec(env_id)
        except gym.error.Error:
            gym.register(
                id=env_id,
                entry_point=_ENTRY_POINT,
                max_episode_steps=limit,
                kwargs={"sutton_barto_reward": sutton},
                disable_env_checker=True,
            )


register_custom_envs()


def normalize_horizon(horizon) -> int | None:
    """Accept 500 / 2000 / None / "none" / "inf" and return an int or None."""
    if horizon is None:
        return None
    if isinstance(horizon, str):
        text = horizon.strip().lower()
        if text in ("none", "null", "inf", "infinite", "-1"):
            return None
        return int(text)
    value = int(horizon)
    return None if value < 0 else value


def make_env(
    horizon=500,
    sutton_barto_reward: bool = False,
    render_mode: str | None = None,
):
    h = normalize_horizon(horizon)
    if sutton_barto_reward:
        env_id = "CartPole-SuttonBarto-v1"
    else:
        if h not in _HORIZON_TO_ID:
            raise ValueError(
                f"unsupported horizon {h!r}; use 500, 2000 or None "
                f"(registered: {sorted(k for k in _HORIZON_TO_ID if k)})"
            )
        env_id = _HORIZON_TO_ID[h]
    return gym.make(env_id, render_mode=render_mode)


# --------------------------------------------------------------------------
# MDP description -- imported by the report generator, never hard-coded twice
# --------------------------------------------------------------------------
MDP_SPEC = {
    "state": {
        "symbol": "S = {(x, x_dot, theta, theta_dot)}  subset of R^4, continuous",
        "components": [
            ("x", "小车位置 (m)", "观测界 [-4.8, 4.8]；|x| > 2.4 即回合终止"),
            ("x_dot", "小车速度 (m/s)", "理论上无界，实测约 ±3"),
            ("theta", "杆与竖直方向夹角 (rad)", "观测界 [-0.418, 0.418] (±24°)；|theta| > 12° 即终止"),
            ("theta_dot", "杆角速度 (rad/s)", "理论上无界，实测约 ±3"),
        ],
        "initial": "s0 ~ U(-0.05, 0.05)^4 独立同分布",
        "dim": 4,
    },
    "action": {
        "symbol": "A = {0, 1}",
        "meaning": {0: "向左推小车（恒定力 -10 N 量级，方向左）", 1: "向右推小车"},
        "type": "discrete",
        "size": 2,
    },
    "transition": {
        "symbol": "P(s' | s, a)",
        "type": "确定性（退化）",
        "detail": "由小车-杆刚体动力学方程 + 半隐式 Euler 积分，时间步 tau = 0.02 s，"
                  "每步 2 个子步；环境本身无随机性，随机性只来自初始状态与策略探索",
    },
    "reward": {
        "symbol": "R(s, a, s')",
        "gymnasium": "每存活一步 +1，终止（或截断）后不再给奖励",
        "sutton_barto": "存活 0，杆倒/出界 -1（经典 Sutton & Barto 版本，作为对照）",
        "note": "折扣因子 gamma=0.99 时，理想策略的单回合回报上界约为 1/(1-gamma)=100",
    },
    "gamma": 0.99,
    "termination": {
        "angle": "|theta| > 12 deg = 0.2095 rad",
        "position": "|x| > 2.4",
        "truncation": "标准 CartPole-v1 在 500 步截断；本实验额外提供 2000 步与无上限两种设置",
    },
}


def mdp_summary() -> str:
    lines = ["MDP of CartPole"]
    for key in ("state", "action", "transition", "reward"):
        value = MDP_SPEC[key]
        lines.append(f"  [{key}] {value.get('symbol', '')} :: {value.get('type', value.get('detail', ''))}")
    lines.append(f"  [gamma] {MDP_SPEC['gamma']}")
    term = MDP_SPEC["termination"]
    lines.append(f"  [termination] |theta| > {term['angle']} or |x| > {term['position']}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(mdp_summary())
