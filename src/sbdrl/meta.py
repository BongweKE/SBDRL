"""W15-b1 — RL meta-labeler / bet-sizer on FROZEN GBM signals (ADR-0002 compliant, ADR-0012).

ADR-0002 allows DRL **only as a sizing/meta-labeling layer on frozen GBM signals** — never for
raw signal generation. This module implements exactly that on an existing W15a run
(``--run-id``): each WFO fold's train block is replayed through the STORED fold model
(``/models/<exp>/model.pkl``) to get ``p_cal`` (expanding-tail calibrator refit exactly as in
``train.py``), the pooled Mondrian conformal is refit on the pooled val tails, and a small
policy is trained to map

    state = [p_cal, conformal_set_size, cost_R, killzone_onehot(3), dist_dol_R]

to a Discrete(4) action ``{abstain, 0.5R, 1R, 2R}`` with reward = **net R of the trade after
cost** (``size*ret_R - cost_R*size``; abstain = 0) — the ADR-0002 reward. Training uses the
train folds only; evaluation is on the run's OOS **acted** set, and the meta policy is applied
ONLY on GBM-acted OOS events (the meta never originates a trade — it only filters/sizes).

Dependency-light by decision (ADR-0012): stable-baselines3/torch are NOT in
``requirements-modal.txt`` (torch is not shipped in any Modal image), so PPO (clipped surrogate
+ GAE) and discrete SAC (twin-Q + entropy) are implemented from scratch in numpy on a tiny
MLP — a 7-dim state and 4 actions need nothing heavier, and the meta-train Modal job reuses
the existing TRAIN_IMAGE with no new pins.

Outputs (``run_meta_train``): a meta run dir ``runs/<run_id>-meta-<algo>/`` with
``artifacts/oos_predictions.parquet`` (GBM columns + ``act``/``pos``/``size``/``meta_action``
set by the meta policy — gate-compatible with ``--job eval --run-id <run_id>-meta-<algo>``),
its own ``metrics.json``/``config.json``, and a ``meta_metrics`` section merged into the BASE
run's ``metrics.json`` (existing keys are never overwritten).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sbdrl.config import Paths
from sbdrl.eval.costs import ES_COST_MODEL_R, apply_cost_R, cost_R_map, killzone_cost_series
from sbdrl.eval.metrics import classification_metrics, expectancy_ci_by_day, trading_metrics_R
from sbdrl.eval.walkforward import anchored_walk_forward, purged_embargoed_folds
from sbdrl.models.calibration import (
    MondrianConformalAdvisor,
    apply_calibrator,
    fit_calibrator,
    proba3,
)
from sbdrl.models.calibration import predict_set as conformal_predict_set
from sbdrl.models.registry import save_run_artifact
from sbdrl.train import KILLZONE_NAMES, killzone_array, load_event_dataset

# Discrete action space: {abstain, 0.5R, 1R, 2R}; the size cap clips every action to [0, cap_R].
ACTION_SIZES_R = (0.0, 0.5, 1.0, 2.0)
N_ACTIONS = len(ACTION_SIZES_R)
DEFAULT_SIZE_CAP_R = 2.0
STATE_DIM = 7  # p_cal, set_size, cost_R, killzone one-hot (3), dist_dol_R
ALGOS = ("ppo", "sac")


# ---------------------------------------------------------------------------
# Action / reward / state
# ---------------------------------------------------------------------------


def action_to_size(action: int, cap_R: float = DEFAULT_SIZE_CAP_R) -> float:
    """Map a Discrete(4) action to a size in R, clipped to ``[0, cap_R]`` (bounds test)."""
    return float(np.clip(ACTION_SIZES_R[int(action)], 0.0, float(cap_R)))


def meta_reward(
    size: float | np.ndarray, ret_R: float | np.ndarray, cost_R: float | np.ndarray
) -> np.ndarray:
    """ADR-0002 reward: net R of the trade after cost; abstain (size == 0) = 0.

    ``ret_R`` is trade-signed (labels.py) — NOT multiplied by direction again (ROUND5 F1).
    Acted: ``size*ret_R - cost_R*size`` (cost scales with size, one round trip per event).
    """
    size = np.asarray(size, dtype=float)
    ret_R = np.asarray(ret_R, dtype=float)
    cost_R = np.asarray(cost_R, dtype=float)
    return np.where(size > 0, size * ret_R - cost_R * size, 0.0)


def build_state(
    p_cal: np.ndarray,
    set_size: np.ndarray,
    cost_R: np.ndarray,
    killzone: np.ndarray,
    dist_dol_R: np.ndarray,
    kz_names: tuple = KILLZONE_NAMES,
) -> np.ndarray:
    """State matrix ``(n, 7)`` = ``[p_cal, set_size/3, cost_R/2, kz_onehot(3), dist_dol_R/10]``,
    every component normalized to ~[0, 1] (clips make the mapping total).
    """
    p = np.clip(np.nan_to_num(np.asarray(p_cal, dtype=float), nan=0.5), 0.0, 1.0)
    ss = np.clip(np.nan_to_num(np.asarray(set_size, dtype=float), nan=1.0), 0.0, 3.0) / 3.0
    c = np.clip(np.nan_to_num(np.asarray(cost_R, dtype=float), nan=0.0), 0.0, 2.0) / 2.0
    d = np.clip(np.nan_to_num(np.asarray(dist_dol_R, dtype=float), nan=0.0), 0.0, 10.0) / 10.0
    kz = np.asarray(killzone).astype(str)
    onehot = np.zeros((len(kz), len(kz_names)))
    for j, name in enumerate(kz_names):
        onehot[:, j] = (kz == name).astype(float)
    return np.column_stack([p, ss, c, onehot, d])


# ---------------------------------------------------------------------------
# Tiny numpy MLP + Adam (dependency-light replacement for torch/sb3 — ADR-0012)
# ---------------------------------------------------------------------------


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class MLP:
    """Sequential MLP, tanh hidden layers, linear output. Manual backprop."""

    def __init__(self, dims: list[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dims = list(dims)
        self.W = [
            rng.normal(0.0, np.sqrt(2.0 / (dims[i] + dims[i + 1])), (dims[i], dims[i + 1]))
            for i in range(len(dims) - 1)
        ]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]

    def params(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for W, b in zip(self.W, self.b, strict=True):
            out.extend([W, b])
        return out

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        acts = [x]
        a = x
        L = len(self.W)
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            a = np.tanh(z) if i < L - 1 else z
            acts.append(a)
        return acts[-1], acts

    def backward(self, acts: list[np.ndarray], dout: np.ndarray) -> list[np.ndarray]:
        L = len(self.W)
        gW: list[np.ndarray] = [np.zeros_like(W) for W in self.W]
        gb: list[np.ndarray] = [np.zeros_like(b) for b in self.b]
        delta = dout
        for i in range(L - 1, -1, -1):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1.0 - acts[i] ** 2)
        out: list[np.ndarray] = []
        for i in range(L):
            out.extend([gW[i], gb[i]])
        return out


class _Adam:
    def __init__(self, params: list[np.ndarray], lr: float, betas: tuple = (0.9, 0.999)):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mhat = self.m[i] / (1 - self.b1**self.t)
            vhat = self.v[i] / (1 - self.b2**self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + 1e-8)


# ---------------------------------------------------------------------------
# PPO (clipped surrogate + GAE) — Discrete actions
# ---------------------------------------------------------------------------


class PPOAgent:
    """PPO with a shared-trunk MLP actor-critic (logits ++ value head), GAE advantages.

    The meta env is a CONTEXTUAL BANDIT — each confluence event's reward depends only on its
    own action (no state dynamics), so the default ``gamma=0.0`` makes the advantage
    ``r - V(s)`` (per-event baseline); the fold structure is kept only as episode grouping.
    Advantages are normalized over the rollout buffer before the clipped update.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        n_actions: int = N_ACTIONS,
        hidden: int = 32,
        lr: float = 1e-3,
        seed: int = 0,
        gamma: float = 0.0,
        lam: float = 0.95,
        clip: float = 0.2,
        ent_coef: float = 0.01,
        value_coef: float = 0.5,
        epochs: int = 4,
        batch_size: int = 256,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.lam = lam
        self.clip = clip
        self.ent_coef = ent_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.batch_size = max(1, batch_size)
        self.rng = np.random.default_rng(seed)
        self.net = MLP([state_dim, hidden, hidden, n_actions + 1], seed=seed)
        self.opt = _Adam(self.net.params(), lr)

    def act(self, s: np.ndarray, deterministic: bool = False) -> tuple[int, float, float]:
        out, _ = self.net.forward(np.asarray(s, dtype=float)[None, :])
        logits = out[0, : self.n_actions]
        pi = _softmax(logits[None, :])[0]
        if deterministic:
            a = int(np.argmax(pi))
        else:
            a = int(self.rng.choice(self.n_actions, p=pi))
        logp = float(_log_softmax(logits[None, :])[0, a])
        return a, logp, float(out[0, -1])

    def _values(self, S: np.ndarray) -> np.ndarray:
        out, _ = self.net.forward(S)
        return out[:, -1]

    def collect_rollout(
        self,
        states: np.ndarray,
        ret_R: np.ndarray,
        cost_R: np.ndarray,
        episode_id: np.ndarray,
        size_cap_R: float,
    ) -> tuple[np.ndarray, ...]:
        n = len(states)
        A = np.zeros(n, dtype=int)
        old_logp = np.zeros(n)
        V = np.zeros(n)
        R = np.zeros(n)
        for i in range(n):
            a, logp, v = self.act(states[i])
            size = action_to_size(a, size_cap_R)
            A[i], old_logp[i], V[i] = a, logp, v
            R[i] = float(meta_reward(size, ret_R[i], cost_R[i]))
        done = np.zeros(n, dtype=bool)
        if n > 1:
            done[:-1] = episode_id[1:] != episode_id[:-1]
        done[-1] = True
        # GAE
        adv = np.zeros(n)
        lastgae = 0.0
        for i in range(n - 1, -1, -1):
            nonterminal = 0.0 if done[i] else 1.0
            next_v = V[i + 1] if (i + 1 < n and not done[i]) else 0.0
            delta = R[i] + self.gamma * next_v * nonterminal - V[i]
            lastgae = delta + self.gamma * self.lam * nonterminal * lastgae
            adv[i] = lastgae
        ret = adv + V
        return states, A, old_logp, adv, ret

    def update(self, S, A, old_logp, adv, ret) -> dict:
        n = len(S)
        adv = np.asarray(adv, dtype=float)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalize over the rollout buffer
        pi_loss = 0.0
        v_loss = 0.0
        ent = 0.0
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for lo in range(0, n, self.batch_size):
                b = perm[lo : lo + self.batch_size]
                out, acts = self.net.forward(S[b])
                logits = out[:, : self.n_actions]
                v = out[:, -1]
                pi = _softmax(logits)
                logp = _log_softmax(logits)
                logp_a = logp[np.arange(len(b)), A[b]]
                ratio = np.exp(logp_a - old_logp[b])
                surr1 = ratio * adv[b]
                surr2 = np.clip(ratio, 1 - self.clip, 1 + self.clip) * adv[b]
                active = surr1 <= surr2
                coef = np.where(active, adv[b] * ratio, 0.0)
                onehot = np.zeros_like(pi)
                onehot[np.arange(len(b)), A[b]] = 1.0
                # d(-coef*logp_a)/dz = coef*(pi - onehot)
                dlogits = coef[:, None] * (pi - onehot)
                # entropy bonus: loss -= ent_coef*H -> dL/dz += ent_coef*pi*(log pi + H)
                H = -(pi * logp).sum(axis=1)
                dlogits = dlogits + self.ent_coef * pi * (logp + H[:, None])
                dv = self.value_coef * (v - ret[b])
                dout = np.concatenate([dlogits, dv[:, None]], axis=1)
                grads = self.net.backward(acts, dout)
                self.opt.step(grads)
                pi_loss += float(-np.minimum(surr1, surr2).mean())
                v_loss += float(((v - ret[b]) ** 2).mean())
                ent += float(H.mean())
        k = max(1, self.epochs)
        return {"pi_loss": pi_loss / k, "v_loss": v_loss / k, "entropy": ent / k}


# ---------------------------------------------------------------------------
# Discrete SAC (twin Q + entropy temperature) — numpy
# ---------------------------------------------------------------------------


class SACDiscreteAgent:
    """Soft actor-critic for Discrete actions: twin Q nets + softmax policy + auto alpha.

    Same bandit note as :class:`PPOAgent`: default ``gamma=0.0`` (each event's reward is
    independent of the future), so the Bellman target is just ``r``.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        n_actions: int = N_ACTIONS,
        hidden: int = 32,
        lr: float = 1e-3,
        seed: int = 0,
        gamma: float = 0.0,
        tau: float = 0.05,
        alpha: float = 0.2,
        auto_alpha: bool = True,
        entropy_ratio: float = 0.8,
        batch_size: int = 256,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.tau = tau
        self.batch_size = max(1, batch_size)
        self.rng = np.random.default_rng(seed)
        self.policy = MLP([state_dim, hidden, hidden, n_actions], seed=seed)
        self.q1 = MLP([state_dim, hidden, hidden, n_actions], seed=seed + 1)
        self.q2 = MLP([state_dim, hidden, hidden, n_actions], seed=seed + 2)
        self.q1_target = MLP([state_dim, hidden, hidden, n_actions], seed=seed + 1)
        self.q2_target = MLP([state_dim, hidden, hidden, n_actions], seed=seed + 2)
        self._copy(self.q1, self.q1_target)
        self._copy(self.q2, self.q2_target)
        self.opt_pi = _Adam(self.policy.params(), lr)
        self.opt_q1 = _Adam(self.q1.params(), lr)
        self.opt_q2 = _Adam(self.q2.params(), lr)
        self.log_alpha = np.array([np.log(alpha)])
        self.opt_alpha = _Adam([self.log_alpha], lr)
        self.auto_alpha = auto_alpha
        self.target_entropy = float(entropy_ratio) * float(np.log(n_actions))

    @staticmethod
    def _copy(src: MLP, dst: MLP) -> None:
        for p_src, p_dst in zip(src.params(), dst.params(), strict=True):
            p_dst[...] = p_src

    @property
    def alpha(self) -> float:
        return float(np.exp(np.clip(self.log_alpha[0], -10.0, 3.0)))

    def act(self, s: np.ndarray, deterministic: bool = False) -> tuple[int, float, float]:
        logits, _ = self.policy.forward(np.asarray(s, dtype=float)[None, :])
        pi = _softmax(logits)[0]
        if deterministic:
            a = int(np.argmax(pi))
        else:
            a = int(self.rng.choice(self.n_actions, p=pi))
        logp = float(_log_softmax(logits)[0, a])
        return a, logp, 0.0

    def update(self, S, A, R, S2, D) -> dict:
        B = len(S)
        alpha = self.alpha
        logits2, _ = self.policy.forward(S2)
        pi2 = _softmax(logits2)
        logp2 = _log_softmax(logits2)
        q1t, _ = self.q1_target.forward(S2)
        q2t, _ = self.q2_target.forward(S2)
        qmin = np.minimum(q1t, q2t)
        v_next = (pi2 * (qmin - alpha * logp2)).sum(axis=1)
        y = R + self.gamma * (1.0 - D) * v_next
        q_loss = 0.0
        for q, opt in ((self.q1, self.opt_q1), (self.q2, self.opt_q2)):
            Q, acts = q.forward(S)
            dQ = np.zeros_like(Q)
            dQ[np.arange(B), A] = 2.0 * (Q[np.arange(B), A] - y) / B
            opt.step(q.backward(acts, dQ))
            q_loss += float(((Q[np.arange(B), A] - y) ** 2).mean())
        # policy: L = mean_a pi_a (alpha*log pi_a - Qmin_a)
        Q1, _ = self.q1.forward(S)
        Q2, _ = self.q2.forward(S)
        qmin_s = np.minimum(Q1, Q2)
        logits, actsp = self.policy.forward(S)
        pi = _softmax(logits)
        logp = _log_softmax(logits)
        E = (pi * (alpha * logp - qmin_s)).sum(axis=1)
        dlogits = pi * (alpha * logp - qmin_s - E[:, None]) / B
        self.opt_pi.step(self.policy.backward(actsp, dlogits))
        # alpha: L = log_alpha * (target_H - H)  -> dL/dlog_alpha = target_H - H
        if self.auto_alpha:
            H = -(pi * logp).sum(axis=1).mean()
            self.opt_alpha.step([np.array([self.target_entropy - float(H)])])
        # Polyak target update
        for src, dst in ((self.q1, self.q1_target), (self.q2, self.q2_target)):
            for p_src, p_dst in zip(src.params(), dst.params(), strict=True):
                p_dst[...] = self.tau * p_src + (1 - self.tau) * p_dst
        return {
            "q_loss": q_loss / 2.0,
            "alpha": alpha,
            "entropy": float(-(pi * logp).sum(axis=1).mean()),
        }


# ---------------------------------------------------------------------------
# Training loop (train folds only)
# ---------------------------------------------------------------------------


def train_meta_policy(
    states: np.ndarray,
    ret_R: np.ndarray,
    cost_R: np.ndarray,
    episode_id: np.ndarray,
    algo: str = "ppo",
    total_timesteps: int = 20000,
    seed: int = 42,
    size_cap_R: float = DEFAULT_SIZE_CAP_R,
    hidden: int = 32,
    lr: float = 1e-3,
) -> tuple[object, dict]:
    """Train the meta policy on the fold TRAIN blocks only (episodes = folds, time order).

    ``total_timesteps`` is the env-step budget (PPO: rollouts of all train events per
    iteration; SAC: one env step per iteration with a replay buffer). Returns
    ``(agent, history)``.
    """
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo!r}")
    n = len(states)
    if n == 0:
        raise ValueError("no train events to train the meta policy on")
    # group by episode (fold), keep time order inside each fold
    order = np.argsort(episode_id, kind="stable")
    S, R, C, E = states[order], ret_R[order], cost_R[order], episode_id[order]
    history: dict = {"algo": algo, "n_train": int(n), "updates": []}
    agent: PPOAgent | SACDiscreteAgent
    if algo == "ppo":
        agent = PPOAgent(hidden=hidden, lr=lr, seed=seed)
        n_iter = max(1, int(total_timesteps) // max(1, n))
        for _ in range(n_iter):
            rollout = agent.collect_rollout(S, R, C, E, size_cap_R)
            upd = agent.update(*rollout)
            history["updates"].append(upd)
    else:
        agent = SACDiscreteAgent(hidden=hidden, lr=lr, seed=seed)
        buf: list[tuple] = []
        steps = 0
        while steps < int(total_timesteps):
            i = steps % n
            a, _, _ = agent.act(S[i])
            size = action_to_size(a, size_cap_R)
            r = float(meta_reward(size, R[i], C[i]))
            j = (i + 1) % n
            done = 1.0 if E[j] != E[i] or j == 0 else 0.0
            buf.append((S[i], a, r, S[j], done))
            if len(buf) > agent.batch_size:
                batch = buf[-agent.batch_size :]
                arr = list(zip(*batch, strict=True))
                upd = agent.update(
                    np.array(arr[0]),
                    np.array(arr[1], dtype=int),
                    np.array(arr[2]),
                    np.array(arr[3]),
                    np.array(arr[4]),
                )
                if steps % max(1, n) == 0:
                    history["updates"].append(upd)
            steps += 1
    history["final_alpha"] = float(getattr(agent, "alpha", 0.0)) if algo == "sac" else None
    return agent, history


# ---------------------------------------------------------------------------
# Replay a finished run's frozen fold signals (p_cal per train event, conformal refit)
# ---------------------------------------------------------------------------


def replay_run_signals(
    run_dir: Path,
    models_dir: Path,
    features_path: Path,
    labels_path: Path,
    exp: str | None = None,
) -> dict:
    """Rebuild the per-fold frozen GBM signals of a finished run.

    Reconstructs the WFO fold structure from ``run_dir/config.json`` exactly as
    ``train.train_advisor`` built it, replays each fold's TRAIN block through the STORED fold
    model (``models_dir/<exp>/model.pkl``), refits the expanding-tail calibrator per fold
    (method recorded in ``metrics.json[folds][i].cal_method``), and refits the pooled Mondrian
    conformal on the pooled val tails (recorded ``tuning.alpha`` / ``alpha_margin`` /
    ``flat_mass``). Returns ``{"frame", "conformal", "alpha", "p_thresh"}`` where ``frame`` is
    indexed by ALL event times with ``p_cal``/``fold`` set on train-block events (NaN on OOS).
    """
    import joblib

    run_dir = Path(run_dir)
    cfg_json = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    # exp from config.json — run_id = <exp>-<sha>-<YYYYMMDD-HHMMSS> and the timestamp
    # itself contains a dash, so rsplit("-", 2) leaves the sha attached (W15b bug).
    exp = exp or cfg_json.get("exp") or run_dir.name.rsplit("-", 3)[0]
    bundle = joblib.load(Path(models_dir) / exp / "model.pkl")
    models = bundle["models"]
    feature_cols = list(bundle["feature_cols"])

    X, y, meta = load_event_dataset(Path(features_path), Path(labels_path))
    if list(X.columns) != feature_cols:
        X = X.reindex(columns=feature_cols)
    idx = X.index
    windows = anchored_walk_forward(
        idx,
        pd.Timedelta(days=int(cfg_json["train_size_days"])),
        pd.Timedelta(days=int(cfg_json["test_size_days"])),
        pd.Timedelta(days=int(cfg_json["step_days"])),
        embargo=pd.Timedelta(minutes=int(cfg_json["embargo_bars"])),
    )
    val_folds = int(cfg_json["val_folds"])
    min_train_events = int(cfg_json["min_train_events"])
    embargo_bars = int(cfg_json["embargo_bars"])
    fold_specs: list[dict] = []
    for wi, w in enumerate(windows):
        tr_mask = (idx >= w.train_start) & (idx < w.train_end)
        te_mask = (idx >= w.test_start) & (idx < w.test_end)
        if int(tr_mask.sum()) < min_train_events or int(te_mask.sum()) == 0:
            continue
        Xtr, ytr = X[tr_mask], y[tr_mask]
        emb = min(embargo_bars, max(1, len(Xtr) // (val_folds + 1)))
        folds = purged_embargoed_folds(len(Xtr), k=val_folds, embargo=emb)
        fit_idx, val_idx = folds[-1]
        if len(fit_idx) < 5 or len(val_idx) < 3:
            continue
        fold_specs.append(
            {
                "wi": wi,
                "tr_pos": np.where(tr_mask)[0],
                "Xtr": Xtr,
                "ytr": ytr,
                "val_idx": val_idx,
                "kz_tr": killzone_array(meta, Xtr.index),
            }
        )
    if len(fold_specs) != len(models):
        raise ValueError(
            f"replay misaligned: rebuilt {len(fold_specs)} fold specs vs {len(models)} stored "
            f"models under {models_dir}/{exp}/model.pkl — features/labels file mismatch?"
        )

    proba_trs = [
        np.asarray(models[i].predict_proba(spec["Xtr"])[:, 1], dtype=float)
        for i, spec in enumerate(fold_specs)
    ]
    p_cal = np.full(len(X), np.nan)
    fold_id = np.full(len(X), -1)
    exp_p: list[np.ndarray] = []
    exp_y: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []
    pooled_y: list[np.ndarray] = []
    pooled_g: list[np.ndarray] = []
    fold_rows = metrics.get("folds", [])
    for i, spec in enumerate(fold_specs):
        proba_val = proba_trs[i][spec["val_idx"]]
        y_val = np.asarray(spec["ytr"].iloc[spec["val_idx"]].to_numpy(), dtype=float)
        exp_p.append(proba_val)
        exp_y.append(y_val)
        method = "isotonic"
        if i < len(fold_rows):
            method = fold_rows[i].get("cal_method", "isotonic")
        if method not in ("isotonic", "platt"):
            method = "isotonic"
        cal = fit_calibrator(np.concatenate(exp_y), np.concatenate(exp_p), method=method)
        p_cal[spec["tr_pos"]] = apply_calibrator(cal, proba_trs[i])
        fold_id[spec["tr_pos"]] = spec["wi"]
        pooled_p.append(apply_calibrator(cal, proba_val))
        pooled_y.append(y_val)
        pooled_g.append(np.asarray(spec["kz_tr"])[spec["val_idx"]])

    tuning = metrics.get("tuning", {})
    alpha = float(tuning.get("alpha", cfg_json.get("conformal_alpha", 0.10)))
    p_thresh = float(tuning.get("p_thresh", 0.5))
    flat_mass = float(cfg_json.get("flat_mass", 0.0))
    alpha_margin = cfg_json.get("alpha_margin", 0.0)
    # W47: honor the run's conformal set-construction mode (threshold default =
    # pre-W47 byte-identical) when rebuilding the Mondrian advisor for the meta layer
    conformal_mode = str(cfg_json.get("conformal_mode", tuning.get("conformal_mode", "threshold")))
    raps_k_reg = cfg_json.get("raps_k_reg", [5])
    raps_lambda = cfg_json.get("raps_lambda", [0.1])
    conformal_seed = int(cfg_json.get("conformal_seed", 42))
    p_pool = np.concatenate(pooled_p)
    y_pool = np.concatenate(pooled_y)
    g_pool = np.concatenate(pooled_g)
    y3 = np.where(y_pool == 1, 1, -1)
    conf = MondrianConformalAdvisor(
        alpha=alpha,
        flat_mass=flat_mass,
        alpha_margin=alpha_margin,
        conformal_mode=conformal_mode,
        raps_k_reg=int(raps_k_reg[0]) if isinstance(raps_k_reg, list) else int(raps_k_reg),
        raps_lambda=float(raps_lambda[0]) if isinstance(raps_lambda, list) else float(raps_lambda),
        conformal_seed=conformal_seed,
    ).fit(proba3(p_pool, flat_mass), y3, g_pool)

    frame = pd.DataFrame(
        {
            "p_cal": p_cal,
            "fold": fold_id,
            "y": y.to_numpy(),
            "ret_R": meta["ret_R"].to_numpy(dtype=float),
            "direction": meta["direction"].to_numpy(dtype=float),
            "killzone": killzone_array(meta, idx).astype(str),
        },
        index=idx,
    )
    return {"frame": frame, "conformal": conf, "alpha": alpha, "p_thresh": p_thresh}


# ---------------------------------------------------------------------------
# OOS evaluation of the meta policy (on the GBM acted set — ADR-0002)
# ---------------------------------------------------------------------------


def _variant_row(
    oos: pd.DataFrame,
    mask: np.ndarray,
    pos: np.ndarray,
    sizes: np.ndarray | None,
    cost_per_event: pd.Series,
    n_boot: int,
    seed: int,
) -> dict:
    acted = mask
    p = np.where(acted, pos, 0.0)
    cpe = cost_per_event.to_numpy(dtype=float)
    if sizes is not None:
        cpe = cpe * np.where(acted, sizes, 0.0)  # cost scales with size
    strat = apply_cost_R(
        oos["ret_R"],
        pd.Series(p, index=oos.index),
        dpos=pd.Series(np.abs(p), index=oos.index),
        cost_per_event=pd.Series(cpe, index=oos.index),
    )
    tm = trading_metrics_R(strat)
    lo, hi = expectancy_ci_by_day(pd.DatetimeIndex(oos.index), strat, n_boot=n_boot, seed=seed)
    y = oos["y"].to_numpy(dtype=float)
    return {
        "n_trades": int(acted.sum()),
        "precision": float(np.nanmean(y[acted])) if acted.any() else None,
        "expectancy_R": tm["expectancy_R"],
        "expectancy_ci": [lo, hi],
        "expectancy_ci_lower": lo,
        "cum_R": tm["cum_R"],
        "hit_rate": tm["hit_rate"],
        "payoff_ratio": tm["payoff_ratio"],
        "sharpe_per_trade": tm["sharpe_per_trade"],
    }


def evaluate_meta_on_oos(
    agent,
    oos: pd.DataFrame,
    states_oos: np.ndarray,
    cost_per_event: pd.Series,
    size_cap_R: float = DEFAULT_SIZE_CAP_R,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Apply the trained policy to the OOS **acted** set only (meta never originates a trade).

    Returns actions/sizes plus a per-killzone + pooled comparison of ``gbm_act_only`` vs
    ``meta_acted`` (precision / expectancy net of per-killzone cost, cost scaled by size).
    """
    actions = np.array([agent.act(s, deterministic=True)[0] for s in states_oos], dtype=int)
    sizes = np.array([action_to_size(a, size_cap_R) for a in actions], dtype=float)
    # hard ADR-0002 gate: the meta may only filter/size GBM-acted events
    gbm_act = oos["act"].to_numpy(dtype=bool)
    meta_act = gbm_act & (sizes > 0)
    direction = oos["direction"].to_numpy(dtype=float)
    pos_meta = np.where(meta_act, direction, 0.0)
    kz = (
        oos["killzone"].astype(str).to_numpy()
        if "killzone" in oos.columns
        else np.array([""] * len(oos))
    )

    variants = {
        "gbm_act_only": (gbm_act, np.where(gbm_act, direction, 0.0), None),
        "meta_acted": (meta_act, pos_meta, sizes),
    }
    table: dict = {
        "pr_auc_oos": classification_metrics(
            oos["y"].to_numpy(dtype=float), oos["proba_cal"].to_numpy(dtype=float), pos_label=1
        )["pr_auc"],
        "variants": {},
    }
    for name, (mask, pos, sz) in variants.items():
        entry = {
            "pooled": _variant_row(oos, mask, pos, sz, cost_per_event, n_boot, seed),
            "per_killzone": {},
        }
        for k in KILLZONE_NAMES:
            entry["per_killzone"][k] = _variant_row(
                oos, mask & (kz == k), pos, sz, cost_per_event, n_boot, seed
            )
        table["variants"][name] = entry
    action_dist = {str(i): int((actions == i).sum()) for i in range(N_ACTIONS)}
    return {
        "actions": actions,
        "sizes": sizes,
        "meta_act": meta_act,
        "pos_meta": pos_meta,
        "action_distribution": action_dist,
        "size_cap_R": float(size_cap_R),
        "comparison": table,
    }


# ---------------------------------------------------------------------------
# Run-level driver (used by the Modal `meta-train` job)
# ---------------------------------------------------------------------------


def run_meta_train(
    run_id: str,
    paths: Paths,
    algo: str = "ppo",
    features_path: Path | None = None,
    labels_path: Path | None = None,
    symbol: str = "",
    total_timesteps: int = 20000,
    seed: int = 42,
    size_cap_R: float = DEFAULT_SIZE_CAP_R,
    hidden: int = 32,
    lr: float = 1e-3,
    cost_model: dict | None = None,
) -> dict:
    """Train the PPO/SAC meta-labeler on a finished run's frozen GBM signals and evaluate on
    its OOS acted set. Writes ``runs/<run_id>-meta-<algo>/`` and merges ``meta_metrics`` into
    the base run's ``metrics.json`` (existing keys untouched).
    """
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo!r}")
    run_dir = Path(paths.runs) / run_id
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    cfg_json = json.loads((run_dir / "config.json").read_text())
    # exp from config.json — run_id = <exp>-<sha>-<YYYYMMDD-HHMMSS>; the timestamp contains
    # a dash, so rsplit("-", 2) leaves the sha attached and /models/<exp>/model.pkl 404s.
    exp = cfg_json.get("exp") or run_dir.name.rsplit("-", 3)[0]

    processed = Path(paths.processed)
    symbol = symbol or "ES"
    # W15b: prefer the run's recorded input files (config.json) over CLI defaults —
    # a run trained on labels_ES_w45_slsweep_tpdol.parquet must be replayed on exactly
    # that file, else fold-spec counts misalign (111 rebuilt vs 112 stored).
    features_name = cfg_json.get("features_file") or (
        Path(features_path).name if features_path else f"features_{symbol}.parquet"
    )
    labels_name = cfg_json.get("labels_file") or (
        Path(labels_path).name if labels_path else f"labels_{symbol}.parquet"
    )
    features_path = processed / features_name
    labels_path = processed / labels_name

    replay = replay_run_signals(run_dir, paths.models, features_path, labels_path, exp=exp)
    frame = replay["frame"]
    conf = replay["conformal"]

    feats = pd.read_parquet(features_path)
    if "dist_dol_R" in feats.columns:
        dist = feats["dist_dol_R"].reindex(frame.index).fillna(0.0).to_numpy(dtype=float)
    else:
        dist = np.zeros(len(frame))

    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    oos_rows = (
        pd.Series(np.arange(len(frame)), index=frame.index).reindex(oos.index).to_numpy(float)
    )
    if np.isnan(oos_rows).any():
        raise ValueError(
            "oos_predictions index is not a subset of the event frame — "
            "features/labels file mismatch with the run"
        )
    oos_rows = oos_rows.astype(int)

    cmap = cost_R_map(
        cost_model or metrics.get("cost_model") or (ES_COST_MODEL_R if symbol == "ES" else None)
    )
    cost_frame = killzone_cost_series(frame["killzone"], cmap, default=0.1).to_numpy(dtype=float)
    cost_oos = killzone_cost_series(oos["killzone"].astype(str), cmap, default=0.1)

    # p_cal: replay for train events, the run's own OOS proba_cal for test events
    all_p = frame["p_cal"].to_numpy(dtype=float).copy()
    all_p[oos_rows] = oos["proba_cal"].to_numpy(dtype=float)
    flat_mass = float(cfg_json.get("flat_mass", 0.0))
    kz_all = frame["killzone"].astype(str).to_numpy()
    p_filled = np.nan_to_num(all_p, nan=0.5)
    sets = conformal_predict_set(conf, proba3(p_filled, flat_mass), kz_all)
    set_size = sets.sum(axis=1).astype(float)
    set_size[~np.isfinite(all_p)] = np.nan
    states = build_state(p_filled, np.nan_to_num(set_size, nan=1.0), cost_frame, kz_all, dist)

    ret_R = frame["ret_R"].to_numpy(dtype=float)
    train_mask = frame["fold"].to_numpy() >= 0
    agent, history = train_meta_policy(
        states[train_mask],
        ret_R[train_mask],
        cost_frame[train_mask],
        frame["fold"].to_numpy(dtype=int)[train_mask],
        algo=algo,
        total_timesteps=total_timesteps,
        seed=seed,
        size_cap_R=size_cap_R,
        hidden=hidden,
        lr=lr,
    )
    ev = evaluate_meta_on_oos(
        agent, oos, states[oos_rows], cost_oos, size_cap_R=size_cap_R, seed=seed
    )

    meta_run_id = f"{run_id}-meta-{algo}"
    meta_dir = Path(paths.runs) / meta_run_id
    (meta_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    meta_oos = oos.copy()
    meta_oos["act"] = ev["meta_act"]
    meta_oos["pos"] = ev["pos_meta"]
    meta_oos["size"] = ev["sizes"]
    meta_oos["meta_action"] = ev["actions"]
    save_run_artifact(meta_dir, "oos_predictions.parquet", meta_oos)

    meta_metrics = {
        "run_id": meta_run_id,
        "base_run_id": run_id,
        "algo": algo,
        "adr": "ADR-0002: meta only filters/sizes frozen GBM signals (applied on the OOS acted set only)",
        "size_cap_R": float(size_cap_R),
        "action_sizes_R": list(ACTION_SIZES_R),
        "action_distribution_oos": ev["action_distribution"],
        "n_train_events": int(train_mask.sum()),
        "total_timesteps": int(total_timesteps),
        "seed": int(seed),
        "oos_comparison": ev["comparison"],
        "history_tail": history["updates"][-5:] if history["updates"] else [],
    }
    save_run_artifact(meta_dir, "metrics.json", meta_metrics)
    save_run_artifact(
        meta_dir,
        "config.json",
        {
            "base_run_id": run_id,
            "exp": exp,
            "algo": algo,
            "total_timesteps": int(total_timesteps),
            "seed": int(seed),
            "size_cap_R": float(size_cap_R),
            "hidden": int(hidden),
            "lr": float(lr),
            "features_file": features_path.name,
            "labels_file": labels_path.name,
            "replay_alpha": replay["alpha"],
            "replay_p_thresh": replay["p_thresh"],
        },
    )
    # merge into the BASE run's metrics.json under "meta_metrics" — no existing key overwritten
    metrics.setdefault("meta_metrics", {})[algo] = meta_metrics
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    return {
        "run_id": meta_run_id,
        "base_run_id": run_id,
        "algo": algo,
        "n_train_events": int(train_mask.sum()),
        "action_distribution_oos": ev["action_distribution"],
        "oos_comparison": ev["comparison"],
        "meta_metrics": meta_metrics,
    }
