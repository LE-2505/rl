"""Reinforcement learning pipeline for multi-UAV AIGC service delivery.

This module contains an updated MASAC implementation and simulator that better
matches the AIGC workload described in the project background.  Compared with
previous iterations the code introduces a stricter latency model (targeting the
1 s end-to-end requirement), observation normalisation, reward scaling and a
number of numerical safeguards that noticeably stabilise training.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal
from tqdm import tqdm

# We only switch to the Agg backend when matplotlib is available.  Importing the
# module lazily keeps unit tests light-weight.
try:  # pragma: no cover - optional dependency
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional dependency
    matplotlib = None
    plt = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Environment, workload and training hyper-parameters."""

    seed: int = 42
    gm_rng_seed: int = 17
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Environment ---------------------------------------------------------
    n_uav: int = 3
    n_user: int = 30
    area_size: int = 1000
    delta: float = 1.0

    uav_alt: float = 100.0
    cov_rad: float = 280.0
    max_speed: float = 12.0
    safety_rad: float = 12.0

    P0: float = 79.856
    P1: float = 88.627
    U: float = 120.0
    v0: float = 4.03
    A: float = 0.0185

    # Delay / QoS ---------------------------------------------------------
    target_delay: float = 1.0  # seconds end-to-end
    delay_penalty_weight: float = 1.2
    w_qos: float = 0.75
    w_delay: float = 0.25
    w_service: float = 0.1
    lambda_E: float = 0.6
    lambda_proj: float = 0.25
    energy_per_uav: float = 25_000.0
    energy_ema_beta: float = 0.9
    energy_budget_margin: float = 0.3

    # Communication -------------------------------------------------------
    c_speed: float = 3e8
    carrier_fc: float = 2.4e9
    noise_dbm: float = -96
    user_tx_dbm: float = 23  # Slightly stronger uplink to reach sub-second delay
    bandwidth_per_uav: float = 30e6

    # Computation --------------------------------------------------------
    inference_cap_per_uav: int = 4
    max_denoise_steps: int = 160
    qos_time_M1: float = 0.15
    qos_time_M2: float = 4.2
    uav_comp_efficiency: Sequence[float] = (1.0, 0.95, 0.9)
    gpu_dyn_power_k: float = 0.7
    gpu_freq_GHz: float = 1.35
    w_uav_accel_power_idle: float = 5.2
    P_comm_rx: float = 1.6
    P_comm_tx: float = 2.2
    PA_efficiency: float = 0.4
    P_comm_bb: float = 1.1

    # RL -----------------------------------------------------------------
    buffer_size: int = 80_000
    start_sampling: int = 6_144
    buff_alpha_init: float = 0.05
    buff_alpha_final: float = 0.35
    buff_alpha_warmup_steps: int = 25_000
    buffer_beta_init: float = 0.5
    buffer_beta_final: float = 1.0
    horizon: int = 120
    episodes: int = 600
    train_warmup_episodes: int = 30
    batch_size: int = 512
    gamma: float = 0.99
    tau: float = 0.005
    lr_actor: float = 2e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 1e-4
    grad_clip_norm: float = 1.5
    sac_alpha_init: float = 0.2
    sac_target_entropy_scale: float = 1.0
    reward_scale: float = 5.0
    reward_clip: float = 20.0

    # Logging ------------------------------------------------------------
    save_dir: str = "./artifacts"

    def __post_init__(self) -> None:
        if isinstance(self.uav_comp_efficiency, Iterable):
            eff = list(self.uav_comp_efficiency)
            if len(eff) < self.n_uav:
                # Repeat last known efficiency for the remaining UAVs.
                eff.extend([eff[-1]] * (self.n_uav - len(eff)))
            self.uav_comp_efficiency = np.asarray(eff[: self.n_uav], dtype=np.float64)
        else:
            self.uav_comp_efficiency = np.full(self.n_uav, float(self.uav_comp_efficiency), dtype=np.float64)


cfg = Config()
random.seed(cfg.seed)
np.random.seed(cfg.seed)
torch.manual_seed(cfg.seed)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


class RunningMeanStd:
    """Tracks running statistics for normalisation."""

    def __init__(self, shape: Sequence[int], epsilon: float = 1e-4) -> None:
        self.mean = torch.zeros(shape, dtype=torch.float64)
        self.var = torch.ones(shape, dtype=torch.float64)
        self.count = epsilon

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x = x.detach().to(dtype=torch.float64)
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.size(0)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + torch.square(delta) * self.count * batch_count / total_count
        new_var = torch.clamp(m2 / total_count, min=1e-6)

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device, dtype=x.dtype)) / torch.sqrt(
            self.var.to(x.device, dtype=x.dtype) + 1e-6
        )


def linear_anneal(step: int, start: float, end: float, total_steps: int) -> float:
    frac = min(1.0, step / max(1, total_steps))
    return start + (end - start) * frac


def tail_stats(data: Sequence[float], count: int) -> Tuple[float, float]:
    if not data:
        return 0.0, 0.0
    tail = np.asarray(data[-count:], dtype=float)
    return float(tail.mean()), float(tail.std())


def _format_duration(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class MultiUAVEnv:
    """Simulator for UAV assisted AIGC inference service."""

    def __init__(self, config: Config) -> None:
        self.cfg = config
        self.max_x = config.area_size
        self.max_y = config.area_size
        self.n_uav = config.n_uav
        self.n_user = config.n_user
        self.assign = np.zeros((self.n_uav, self.n_user), dtype=np.int32)
        self.energy_ema_per_uav: float | None = None
        self._rng = np.random.default_rng(config.gm_rng_seed)
        self.l = 0

    # ------------------------------------------------------------------
    # Helper functions (mostly identical to the previous code but with
    # clearer naming and added docstrings for traceability).
    # ------------------------------------------------------------------

    @staticmethod
    def _db_to_linear(db: np.ndarray) -> np.ndarray:
        return np.power(10.0, db / 10.0)

    @staticmethod
    def _horizontal_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))

    @staticmethod
    def _los_prob(horizon_dist: np.ndarray, alt: np.ndarray, a: float = 11.95, b: float = 0.14) -> np.ndarray:
        elevation = np.arctan2(alt, np.maximum(1e-3, horizon_dist))
        elevation_deg = np.degrees(elevation)
        p = 1.0 / (1.0 + a * np.exp(-b * (elevation_deg - a)))
        return np.clip(p, 0.0, 1.0)

    def _path_loss_db(self, d3d: np.ndarray, p_los: np.ndarray) -> np.ndarray:
        c = self.cfg.c_speed
        fc = self.cfg.carrier_fc
        free_space = 20 * np.log10(4 * np.pi * fc * d3d / c)
        eta_los = 1.6
        eta_nlos = 23.0
        return free_space + p_los * eta_los + (1.0 - p_los) * eta_nlos

    # ------------------------------------------------------------------
    # User dynamics
    # ------------------------------------------------------------------

    def _init_users(self) -> None:
        self.v_min = 6.0
        self.v_max = 9.0
        self.hotspots_pos = np.array(
            [
                [0.8 * self.max_x, 0.5 * self.max_y],
                [0.35 * self.max_x, 0.76 * self.max_y],
                [0.35 * self.max_x, 0.24 * self.max_y],
            ],
            dtype=np.float64,
        )
        self.users_pos = self._rng.random((self.n_user, 2)) * np.array([self.max_x, self.max_y])
        self.users_speed = self._rng.uniform(self.v_min, self.v_max, size=self.n_user)
        self.users_dir = self._rng.uniform(-np.pi, np.pi, size=self.n_user)
        self.users_affinity = np.argmin(
            np.linalg.norm(self.users_pos[:, None, :] - self.hotspots_pos[None, :, :], axis=2), axis=1
        )

    def _update_users(self) -> None:
        gm_alpha_v = 0.9
        gm_kappa_dir = 0.3
        gm_sigma_dir = 0.28
        gm_comfort_rad = 35.0
        prob_switch_hot = 0.025
        gm_max_intensity = 0.55
        gm_v_bar = (self.v_min + self.v_max) / 2.0
        gm_sigma_v = (self.v_max - self.v_min) / 6.0

        phi_v = self._rng.normal(0, gm_sigma_v, size=self.n_user)
        self.users_speed = np.clip(
            gm_alpha_v * self.users_speed
            + (1.0 - gm_alpha_v) * gm_v_bar
            + np.sqrt(max(1e-3, 1 - gm_alpha_v**2)) * phi_v,
            self.v_min,
            self.v_max,
        )

        for i in range(self.n_user):
            if self._rng.random() < prob_switch_hot:
                distance = np.linalg.norm(self.users_pos[i] - self.hotspots_pos, axis=1)
                temp = 0.25 * max(self.max_x, self.max_y)
                probs = np.exp(-distance / (temp + 1e-12))
                probs /= probs.sum()
                self.users_affinity[i] = self._rng.choice(len(self.hotspots_pos), p=probs)

            hotspot = self.hotspots_pos[self.users_affinity[i]]
            vec_hot = hotspot - self.users_pos[i]
            dist_hot = np.linalg.norm(vec_hot)
            dir_hot = vec_hot / (dist_hot + 1e-6)
            sign = 1.0 if dist_hot > gm_comfort_rad else -1.0
            attract = float(
                np.clip(abs(dist_hot - gm_comfort_rad) / (4.0 * gm_comfort_rad + 1e-12), 0.0, gm_max_intensity)
            )

            rand_dir = self._rng.normal(0, 1, 2)
            rand_dir /= np.linalg.norm(rand_dir) + 1e-6
            desired_dir = (1 - attract) * rand_dir + attract * dir_hot * sign
            desired_dir /= np.linalg.norm(desired_dir) + 1e-6

            desired_theta = np.arctan2(desired_dir[1], desired_dir[0])
            theta = self.users_dir[i]
            delta_theta = (desired_theta - theta + np.pi) % (2 * np.pi) - np.pi
            theta = (theta + gm_kappa_dir * delta_theta + gm_sigma_dir * self._rng.normal() + np.pi) % (
                2 * np.pi
            ) - np.pi
            self.users_dir[i] = theta

            move = np.array([np.cos(theta), np.sin(theta)])
            self.users_pos[i] += self.users_speed[i] * move * self.cfg.delta

        # Reflective boundary conditions
        too_left = self.users_pos[:, 0] < 0.0
        too_right = self.users_pos[:, 0] > self.max_x
        self.users_pos[too_left, 0] = -self.users_pos[too_left, 0]
        self.users_pos[too_right, 0] = 2.0 * self.max_x - self.users_pos[too_right, 0]
        too_bottom = self.users_pos[:, 1] < 0.0
        too_top = self.users_pos[:, 1] > self.max_y
        self.users_pos[too_bottom, 1] = -self.users_pos[too_bottom, 1]
        self.users_pos[too_top, 1] = 2.0 * self.max_y - self.users_pos[too_top, 1]
        hit_x = too_left | too_right
        hit_y = too_bottom | too_top
        self.users_dir[hit_x] = np.pi - self.users_dir[hit_x]
        self.users_dir[hit_y] = -self.users_dir[hit_y]
        self.users_dir = (self.users_dir + np.pi) % (2.0 * np.pi) - np.pi

    # ------------------------------------------------------------------
    # Task model
    # ------------------------------------------------------------------

    def _sample_tasks(self) -> None:
        prob_activate = 0.78
        self.activate_idx = np.where(self._rng.random(self.n_user) < prob_activate)[0]
        self.in_sizes = np.zeros(self.n_user, dtype=np.int32)
        self.out_sizes = np.zeros(self.n_user, dtype=np.int32)
        if len(self.activate_idx) == 0:
            return
        input_mb = self._rng.uniform(0.45, 0.9, size=self.activate_idx.size)
        rho = np.clip(self._rng.normal(0.85, 0.1, size=self.activate_idx.size), 0.55, 1.1)
        output_mb = np.clip(input_mb * rho, 0.45, 0.95)
        self.in_sizes[self.activate_idx] = np.round(input_mb * 1024 * 1024).astype(np.int32)
        self.out_sizes[self.activate_idx] = np.round(output_mb * 1024 * 1024).astype(np.int32)

    # ------------------------------------------------------------------
    # UAV initialisation and motion
    # ------------------------------------------------------------------

    def _init_uav(self) -> None:
        self.alts = np.full(self.n_uav, self.cfg.uav_alt, dtype=np.float32)
        cx, cy = self.max_x / 2, self.max_y / 2
        r = 0.12 * min(self.max_x, self.max_y)
        theta = np.linspace(0, 2 * np.pi, self.n_uav, endpoint=False)
        self.uavs_pos = np.stack([cx + r * np.cos(theta), cy + r * np.sin(theta)], axis=1).astype(np.float32)
        self.uavs_vel = np.zeros_like(self.uavs_pos, dtype=np.float32)
        self.uavs_energy = np.zeros(self.n_uav, dtype=np.float64)

    def _assign_users(self, u_near: int | None = None, not_serve_penalty: float | None = None) -> np.ndarray:
        u = self.n_uav
        m = self.n_user
        n = self.cfg.inference_cap_per_uav
        matching = np.zeros((u, m), dtype=int)

        if getattr(self, "activate_idx", None) is None or len(self.activate_idx) == 0:
            return matching

        act_idx = np.asarray(self.activate_idx, dtype=int)
        d_xy = self._horizontal_dist(self.users_pos[act_idx], self.uavs_pos)
        d3d = np.sqrt(d_xy**2 + self.alts[None, :] ** 2)
        cover_mask = d_xy <= float(self.cfg.cov_rad) + 1e-9

        candidate_uav = []
        for k in range(act_idx.size):
            cand = np.where(cover_mask[k])[0]
            if cand.size == 0:
                candidate_uav.append(cand)
            else:
                if u_near is not None and 0 < u_near < cand.size:
                    order = np.argsort(d3d[k, cand])[:u_near]
                    cand = cand[order]
                candidate_uav.append(cand)

        if not_serve_penalty is None:
            nearest = [np.min(d3d[k, candidate_uav[k]]) for k in range(act_idx.size) if candidate_uav[k].size > 0]
            if not nearest:
                return matching
            not_serve_penalty = 1.15 * max(nearest)

        graph = nx.DiGraph()
        source = "src"
        sink = "sink"
        drop = "drop"

        for idx_k in range(act_idx.size):
            graph.add_edge(source, f"usr{idx_k}", capacity=1, weight=0)

        scale = 1e3
        for idx_k in range(act_idx.size):
            cand = candidate_uav[idx_k]
            for i in cand:
                w = int(round(d3d[idx_k, i] * scale))
                graph.add_edge(f"usr{idx_k}", f"uav{i}", capacity=1, weight=w)

        penalty = int(round(not_serve_penalty * scale))
        for idx_k in range(act_idx.size):
            graph.add_edge(f"usr{idx_k}", drop, capacity=1, weight=penalty)

        for i in range(u):
            # Encourage load balancing by using a slightly larger capacity than the raw inference slots.
            graph.add_edge(f"uav{i}", sink, capacity=n + 1, weight=0)

        graph.add_edge(drop, sink, capacity=act_idx.size, weight=0)

        nx.set_node_attributes(graph, {node: 0 for node in graph.nodes}, name="demand")
        graph.nodes[source]["demand"] = -act_idx.size
        graph.nodes[sink]["demand"] = act_idx.size

        try:
            flow = nx.min_cost_flow(graph)
        except (nx.NetworkXError, nx.NetworkXUnfeasible):
            return matching

        for idx_k, j in enumerate(act_idx):
            adj = flow.get(f"usr{idx_k}", {})
            for i in range(u):
                if adj.get(f"uav{i}", 0) == 1:
                    matching[i, j] = 1
                    break
        return matching

    # ------------------------------------------------------------------
    # Action processing
    # ------------------------------------------------------------------

    def _split_action(self, raw: np.ndarray, assignment: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = self.n_uav
        n = self.cfg.inference_cap_per_uav
        per_uav_dim = 2 + 2 * (n + 1)
        if raw.shape != (u, per_uav_dim):
            raw = raw.reshape(u, per_uav_dim)
        move = raw[:, :2]
        alpha_logits = raw[:, 2 : 2 + (n + 1)]
        beta_logits = raw[:, 2 + (n + 1) : 2 + 2 * (n + 1)]

        alpha = np.zeros((u, self.n_user), dtype=float)
        beta = np.zeros((u, self.n_user), dtype=float)

        temperature = 0.8
        for i in range(u):
            user_idx = np.where(assignment[i] == 1)[0]
            count = user_idx.size
            if count == 0:
                continue

            al = np.concatenate([alpha_logits[i, :count], [alpha_logits[i, -1]]]) * temperature
            bl = np.concatenate([beta_logits[i, :count], [beta_logits[i, -1]]]) * temperature

            al -= al.max()
            bl -= bl.max()
            wa = np.exp(al)
            wb = np.exp(bl)
            wa /= wa.sum() + 1e-9
            wb /= wb.sum() + 1e-9
            alpha[i, user_idx] = wa[:count]
            beta[i, user_idx] = wb[:count]
        return move, alpha, beta

    # Motion dynamics ----------------------------------------------------

    def _apply_motion(self, move: np.ndarray) -> Tuple[float, np.ndarray]:
        dt = float(self.cfg.delta)
        max_accel = 3.2
        v_max = float(self.cfg.max_speed)
        v_des = move.astype(np.float32) * v_max
        x_des = self.uavs_pos + v_des * dt

        dv = v_des - self.uavs_vel
        dv_norm = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-9
        dv_cap = np.minimum(dv_norm, max_accel * dt)
        v_tmp = self.uavs_vel + dv * (dv_cap / dv_norm)

        # Limit aggressive turns
        ang_max = np.deg2rad(22.0)
        out = v_tmp.copy()
        for i in range(self.n_uav):
            a = self.uavs_vel[i]
            b = v_tmp[i]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na < 1e-6 or nb < 1e-6:
                continue
            cos_ang = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
            ang = math.acos(cos_ang)
            if ang > ang_max:
                rate = ang_max / ang
                dir_lim = (a / na) * (1.0 - rate) + (b / nb) * rate
                out[i] = dir_lim / (np.linalg.norm(dir_lim) + 1e-9) * nb
        v_tmp = out

        safe_r = float(self.cfg.safety_rad)
        for i in range(self.n_uav):
            for j in range(i + 1, self.n_uav):
                delta = (self.uavs_pos[j] + v_tmp[j] * dt) - (self.uavs_pos[i] + v_tmp[i] * dt)
                dist = np.linalg.norm(delta) + 1e-9
                if dist < safe_r:
                    push = 0.35 * (safe_r - dist) * (delta / dist)
                    v_tmp[i] -= push / dt
                    v_tmp[j] += push / dt

        speed = np.linalg.norm(v_tmp, axis=1, keepdims=True) + 1e-9
        clip = np.minimum(1.0, v_max / speed)
        v_tmp = v_tmp * clip

        next_pos = self.uavs_pos + v_tmp * dt
        next_x = np.clip(next_pos[:, 0], 0.0, self.max_x)
        next_y = np.clip(next_pos[:, 1], 0.0, self.max_y)
        hit_x = next_x != next_pos[:, 0]
        hit_y = next_y != next_pos[:, 1]
        v_tmp[hit_x, 0] = 0.0
        v_tmp[hit_y, 1] = 0.0
        next_pos[:, 0] = next_x
        next_pos[:, 1] = next_y

        proj_v = float(np.mean(np.linalg.norm(v_tmp - v_des, axis=1) / (2 * v_max + 1e-9)))
        proj_x = float(np.mean(np.linalg.norm(next_pos - x_des, axis=1) / (2 * v_max * dt + 1e-9)))
        pen_proj = 0.5 * (proj_v + proj_x)

        self.uavs_vel = v_tmp
        self.uavs_pos = next_pos.astype(np.float32)

        v = np.linalg.norm(self.uavs_vel, axis=1)
        x = v * dt

        p0 = float(self.cfg.P0)
        p1 = float(self.cfg.P1)
        u = float(self.cfg.U)
        v0 = float(self.cfg.v0)
        a = float(self.cfg.A)

        term_profile = p0 * (1.0 + 3.0 * (v**2) / (u**2 + 1e-9))
        term_induced = p1 * np.sqrt(np.sqrt(1.0 + (v**4) / (4.0 * v0**4 + 1e-9)) - (v**2) / (2.0 * v0**2 + 1e-9))
        term_parasite = 0.5 * a * (v**3)
        p_fly = term_profile + term_induced + term_parasite

        t_fly = np.zeros_like(v)
        nonzero = v > 1e-6
        t_fly[nonzero] = x[nonzero] / (v[nonzero] + 1e-9)
        t_hover = np.maximum(dt - t_fly, 0.0)

        e_slot = np.zeros_like(v)
        e_slot[nonzero] = t_fly[nonzero] * p_fly[nonzero] + t_hover[nonzero] * (p0 + p1)
        e_slot[~nonzero] = dt * (p0 + p1)
        self.uavs_energy += e_slot

        return pen_proj, e_slot.astype(np.float64)

    # ------------------------------------------------------------------
    # Communication / computation model
    # ------------------------------------------------------------------

    def _rates_user_to_uav(self) -> np.ndarray:
        horizon_dist = self._horizontal_dist(self.users_pos, self.uavs_pos)
        alt_mat = self.alts[None, :]
        d3d = np.sqrt(horizon_dist**2 + alt_mat**2)
        p_los = self._los_prob(horizon_dist, alt_mat)
        pl_db = self._path_loss_db(d3d, p_los)
        snr_linear = self._db_to_linear(self.cfg.user_tx_dbm - self.cfg.noise_dbm - pl_db)
        snr_linear = np.nan_to_num(snr_linear, nan=0.0, posinf=1e12, neginf=0.0)
        se = np.log2(1 + snr_linear)
        return se

    def _compute_delay_and_qos(
        self, bandwidth_alloc: np.ndarray, compute_alloc: np.ndarray, assignment: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dt = float(self.cfg.delta)
        u, m = self.n_uav, self.n_user
        se = self._rates_user_to_uav().T
        bd = float(self.cfg.bandwidth_per_uav)

        rate_up = np.where(assignment == 1, bd * bandwidth_alloc * se, 0.0)
        rate_dw = np.where(assignment == 1, 1.8 * bd * bandwidth_alloc * se, 0.0)

        in_bits = self.in_sizes.astype(np.float64) * 8.0
        out_bits = self.out_sizes.astype(np.float64) * 8.0

        up_sum = rate_up.sum(axis=0)
        down_sum = rate_dw.sum(axis=0)
        t_up = np.divide(in_bits, np.where(up_sum > 0, up_sum, np.inf))
        t_dw = np.divide(out_bits, np.where(down_sum > 0, down_sum, np.inf))

        max_steps = int(getattr(self.cfg, "max_denoise_steps", 160))
        uav_comp_eff = np.asarray(getattr(self.cfg, "uav_comp_efficiency", np.ones(u)), dtype=np.float64)
        serve_mask = assignment.sum(axis=0) > 0
        uav_serving = np.where(serve_mask, assignment.argmax(axis=0), -1)
        steps_given = np.zeros(m, dtype=np.int32)

        for m_idx in range(m):
            i = uav_serving[m_idx]
            if i < 0:
                continue
            share = float(compute_alloc[i, m_idx])
            eff = float(uav_comp_eff[i])
            steps = int(np.floor(np.clip(share, 0.0, 1.0) * max_steps * eff))
            steps_given[m_idx] = steps

        n1, l2, n3, l4 = 60, 110.0, 150, 32.0
        tv = np.where(
            steps_given <= n1,
            l2,
            np.where(steps_given >= n3, l4, l2 + (l4 - l2) * (steps_given - n1) / (n3 - n1 + 1e-9)),
        )
        qos = (110.0 - tv) / (110.0 - 28.0 + 1e-6)

        m1 = getattr(self.cfg, "qos_time_M1", 0.18)
        m2 = getattr(self.cfg, "qos_time_M2", 5.74)
        t_proc = 0.1 * (m1 * steps_given.astype(np.float64) + m2)

        t_up[~serve_mask] = 0.0
        t_dw[~serve_mask] = 0.0
        t_proc[~serve_mask] = 0.0
        qos[~serve_mask] = 0.0
        t_total = t_up + t_proc + t_dw

        # Energy consumption for communication
        p_rx = float(self.cfg.P_comm_rx)
        p_tx = float(self.cfg.P_comm_tx)
        eta = float(self.cfg.PA_efficiency)
        p_bb = float(self.cfg.P_comm_bb)
        t_up_uav = np.where(assignment == 1, t_up, 0.0)
        t_dw_uav = np.where(assignment == 1, t_dw, 0.0)
        e_ul = p_rx * t_up_uav.sum(axis=1)
        e_dl = ((p_tx / max(eta, 1e-3)) + p_bb) * t_dw_uav.sum(axis=1)
        e_comm = e_ul + e_dl

        freq = float(self.cfg.gpu_freq_GHz)
        p0 = float(self.cfg.w_uav_accel_power_idle)
        k_dyn = float(self.cfg.gpu_dyn_power_k)
        n_slots = float(getattr(self.cfg, "inference_cap_per_uav", 4))
        e_comp = np.zeros(u, dtype=np.float64)
        for i in range(u):
            idx = np.where(uav_serving == i)[0]
            if idx.size == 0:
                e_comp[i] = p0 * dt
            else:
                t_eff = np.minimum(t_proc[idx], dt)
                e_comp[i] = p0 * dt + (k_dyn * (freq**3) / n_slots) * np.sum(t_eff)

        self.uavs_energy += (e_comm + e_comp)

        return t_total.astype(np.float64), qos.astype(np.float64), steps_given, e_comm, e_comp

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        cov_rad = float(self.cfg.cov_rad)
        safety_r = float(self.cfg.safety_rad)
        u, m, n = self.n_uav, self.n_user, self.cfg.inference_cap_per_uav
        in_sizes_mb = getattr(self, "in_sizes", np.zeros(m, dtype=np.int32)).astype(np.float32) / (1024.0 * 1024.0)
        out_sizes_mb = getattr(self, "out_sizes", np.zeros(m, dtype=np.int32)).astype(np.float32) / (1024.0 * 1024.0)

        obs_rows = []
        for u_idx in range(u):
            self_xy = self.uavs_pos[u_idx].astype(np.float32)
            uavs_pos_f32 = self.uavs_pos.astype(np.float32)

            if hasattr(self, "uavs_energy") and hasattr(self.cfg, "energy_per_uav"):
                used = float(self.uavs_energy[u_idx])
                cap = max(float(self.cfg.energy_per_uav), 1e-9)
                energy_frac = np.array([np.clip(1.0 - used / cap, 0.0, 1.0)], dtype=np.float32)
            else:
                energy_frac = np.array([1.0], dtype=np.float32)

            if u > 1:
                dxy = uavs_pos_f32 - self_xy[None, :]
                d = np.linalg.norm(dxy, axis=1)
                d[u_idx] = np.inf
                min_dist = float(np.min(d))
            else:
                min_dist = float("inf")
            min_sep_norm = np.array([np.clip(min_dist / safety_r, 0.0, 2.0) / 2.0], dtype=np.float32)

            user_idx = np.where(self.assign[u_idx] == 1)[0]
            if user_idx.size > n:
                user_idx = user_idx[:n]
            tokens = np.zeros((n, 5), dtype=np.float32)
            if user_idx.size > 0:
                users_xy = self.users_pos[user_idx].astype(np.float32)
                rel = (users_xy - self_xy[None, :]) / cov_rad
                rel = np.clip(rel, -1.0, 1.0)
                tokens[: user_idx.size, 0:2] = rel
                tokens[: user_idx.size, 2] = np.clip(in_sizes_mb[user_idx] / 10.0, 0.0, 2.0)
                tokens[: user_idx.size, 3] = np.clip(out_sizes_mb[user_idx] / 10.0, 0.0, 2.0)
                tokens[: user_idx.size, 4] = 1.0

            row = np.concatenate(
                [
                    self_xy / np.array([self.max_x, self.max_y], dtype=np.float32),
                    energy_frac,
                    min_sep_norm,
                    tokens.reshape(-1),
                ],
                axis=0,
            )
            obs_rows.append(row)
        return np.stack(obs_rows, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Step / reset
    # ------------------------------------------------------------------

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, np.ndarray]]:
        u, n = self.n_uav, self.cfg.inference_cap_per_uav
        per_uav_dim = 2 + 2 * (n + 1)
        assert actions.size == u * per_uav_dim
        actions = actions.reshape(u, per_uav_dim)

        move, alpha, beta = self._split_action(actions, self.assign)
        pen_proj, energy_prop = self._apply_motion(move)
        delay, qos, steps_given, energy_comm, energy_comp = self._compute_delay_and_qos(alpha, beta, self.assign)

        delta = float(self.cfg.delta)
        p0 = float(self.cfg.P0)
        p1 = float(self.cfg.P1)
        e_hover = (p0 + p1) * delta
        if self.energy_ema_per_uav is None:
            self.energy_ema_per_uav = e_hover
        e_total = energy_prop + energy_comm + energy_comp
        e_per_uav = float(np.mean(e_total))
        ema_beta = getattr(self.cfg, "energy_ema_beta", 0.9)
        self.energy_ema_per_uav = ema_beta * self.energy_ema_per_uav + (1 - ema_beta) * e_per_uav
        margin = getattr(self.cfg, "energy_budget_margin", 0.3)
        budget = (1.0 + margin) * self.energy_ema_per_uav * u
        excess = max(0.0, float(np.sum(e_total)) - budget)
        pen_energy = excess / (budget + 1e-9)

        served_mask = self.assign.sum(axis=0) > 0
        mean_qos = float(qos[served_mask].mean()) if served_mask.any() else 0.0
        mean_delay = float(delay[served_mask].mean()) if served_mask.any() else 0.0
        reward_core = self.cfg.w_qos * mean_qos - self.cfg.w_delay * mean_delay

        # Hard delay target with smooth penalty to ensure the <1 s requirement.
        delay_excess = max(0.0, mean_delay - float(self.cfg.target_delay)) / max(1e-6, self.cfg.target_delay)
        pen_delay = self.cfg.delay_penalty_weight * delay_excess

        reward = reward_core - self.cfg.lambda_E * pen_energy - self.cfg.lambda_proj * pen_proj - pen_delay
        reward = float(np.clip(reward * self.cfg.reward_scale, -self.cfg.reward_clip, self.cfg.reward_clip))

        if getattr(self, "activate_idx", np.array([], dtype=int)).size > 0:
            act_idx = self.activate_idx
            d_xy = self._horizontal_dist(self.users_pos[act_idx], self.uavs_pos)
            feasible = d_xy <= float(self.cfg.cov_rad) + 1e-9
            feasible_cnt = feasible.sum(axis=0).astype(int)
            denominator = np.minimum(self.cfg.inference_cap_per_uav, feasible_cnt)
            served_cnt = self.assign.sum(axis=1).astype(int)
            valid = denominator > 0
            if valid.any():
                util = np.minimum(served_cnt[valid], denominator[valid]) / denominator[valid]
                service_util = float(util.mean())
            else:
                service_util = 0.0
        else:
            service_util = 0.0
        reward += self.cfg.w_service * service_util

        info = {
            "mean_delay": mean_delay,
            "mean_qos": mean_qos,
            "bandwidth_alloc": float(alpha.sum(axis=1).mean()),
            "computing_alloc": float(beta.sum(axis=1).mean()),
            "uav_energy_propulsion": float(np.sum(energy_prop)),
            "uav_energy_comm": float(np.sum(energy_comm)),
            "uav_energy_comp": float(np.sum(energy_comp)),
            "energy_total": float(np.sum(e_total)),
            "energy_budget": float(budget),
            "pen_proj": float(pen_proj),
            "pen_energy_step": float(pen_energy),
            "delay_penalty": float(pen_delay),
            "service_util": service_util,
            "users_pos": self.users_pos.astype(np.float32),
            "uavs_pos": self.uavs_pos.astype(np.float32),
            "assign_users": self.assign.astype(np.float32),
            "bandwidth_alloc1": alpha.astype(np.float32),
            "computing_alloc1": beta.astype(np.float32),
            "steps_given": steps_given.astype(np.int32),
            "input_sizes": self.in_sizes.copy(),
            "output_sizes": self.out_sizes.copy(),
            "delay": delay.copy(),
            "qos": qos.copy(),
        }

        self._update_users()
        self._sample_tasks()
        self.assign = self._assign_users().astype(np.float32)
        next_state = self._get_obs()

        self.l += 1
        done = self.l >= self.cfg.horizon
        return next_state, reward, done, info

    def reset(self) -> np.ndarray:
        self.l = 0
        self._init_uav()
        self._init_users()
        self._sample_tasks()
        self.assign = self._assign_users().astype(np.float32)
        return self._get_obs()


# ---------------------------------------------------------------------------
# Replay buffer with prioritisation
# ---------------------------------------------------------------------------


class ReplayBuffer:
    def __init__(self, size: int, obs_dim: int, act_dim: int, n_agents: int, device: str, per_alpha: float) -> None:
        self.size = size
        self.device = device
        self.ptr = 0
        self.len = 0

        self.obs = np.zeros((size, n_agents, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, n_agents, act_dim), dtype=np.float32)
        self.rewards = np.zeros((size, 1), dtype=np.float32)
        self.obs_prime = np.zeros((size, n_agents, obs_dim), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)

        self.priorities = np.zeros((size,), dtype=np.float32)
        self.max_priority = 1.0
        self.alpha = per_alpha
        self.beta = 0.4

    def push(self, obs: np.ndarray, act: np.ndarray, reward: float, next_obs: np.ndarray, done: float) -> None:
        i = self.ptr % self.size
        self.obs[i] = obs
        self.act[i] = act
        self.rewards[i] = reward
        self.obs_prime[i] = next_obs
        self.done[i] = done
        self.priorities[i] = self.max_priority
        self.ptr += 1
        self.len = min(self.len + 1, self.size)

    def sample(self, batch: int) -> Tuple[torch.Tensor, ...]:
        assert self.len > 0
        assert batch <= self.len

        pr = self.priorities[: self.len]
        probs = pr ** self.alpha
        probs_sum = probs.sum()
        if probs_sum <= 0:
            probs.fill(1.0 / self.len)
        else:
            probs /= probs_sum

        idx = np.random.choice(self.len, size=batch, p=probs)
        weights = (self.len * probs[idx]) ** (-self.beta)
        weights = weights / (weights.max() + 1e-6)

        o = torch.tensor(self.obs[idx], dtype=torch.float32, device=self.device)
        a = torch.tensor(self.act[idx], dtype=torch.float32, device=self.device)
        r = torch.tensor(self.rewards[idx], dtype=torch.float32, device=self.device)
        o_prime = torch.tensor(self.obs_prime[idx], dtype=torch.float32, device=self.device)
        d = torch.tensor(self.done[idx], dtype=torch.float32, device=self.device)
        w = torch.tensor(weights, dtype=torch.float32, device=self.device).unsqueeze(-1)
        index = torch.tensor(idx, dtype=torch.long, device=self.device)
        return o, a, r, o_prime, d, w, index

    def update_priorities(self, index: torch.Tensor, priorities: np.ndarray) -> None:
        priorities = np.asarray(priorities, dtype=np.float32)
        for i, j in enumerate(index.cpu().numpy()):
            self.priorities[j] = priorities[i]
            self.max_priority = max(self.max_priority, priorities[i])


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


class Actor(nn.Module):
    def __init__(self, n_slot: int, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.n = n_slot
        self.token_dim = 5
        self.global_dim = obs_dim - n_slot * self.token_dim
        self.act_dim = act_dim
        self.log_std_min = -5.0
        self.log_std_max = 1.0

        embed = 64
        hidden = 256
        heads = 4

        self.user_embed = nn.Sequential(
            nn.Linear(self.token_dim, embed),
            nn.LayerNorm(embed),
            nn.SiLU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed, nhead=heads, batch_first=True, activation="gelu", dim_feedforward=256
        )
        self.user_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.user_pool = nn.AdaptiveAvgPool1d(1)

        self.global_embed = nn.Sequential(
            nn.Linear(self.global_dim, embed),
            nn.LayerNorm(embed),
            nn.SiLU(),
        )

        self.trunk = nn.Sequential(
            nn.Linear(embed * 2, hidden),
            nn.SiLU(),
        )

        self.out_mean = nn.Linear(hidden, self.act_dim)
        self.out_log_std = nn.Linear(hidden, self.act_dim)

    @staticmethod
    def _tanh_normal_log_prob(pre_tanh: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        std = torch.exp(log_std)
        normal = Normal(mean, std)
        log_prob = normal.log_prob(pre_tanh)
        log_det = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        return (log_prob - log_det).sum(dim=-1, keepdim=True)

    def _split_obs(self, obs_uav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = obs_uav.size(0)
        g = self.global_dim
        n, td = self.n, self.token_dim
        assert obs_uav.size(1) == g + n * td
        global_vec = obs_uav[:, :g]
        tokens = obs_uav[:, g : g + n * td].view(b, n, td)
        return global_vec, tokens

    def sample(self, obs_uav: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor | None]:
        global_vec, tokens = self._split_obs(obs_uav)
        user_tok = self.user_embed(tokens)
        user_tok = self.user_encoder(user_tok)
        pooled = self.user_pool(user_tok.transpose(1, 2)).squeeze(-1)
        global_feat = self.global_embed(global_vec)
        base = self.trunk(torch.cat([global_feat, pooled], dim=-1))

        mean = self.out_mean(base)
        log_std = torch.clamp(self.out_log_std(base), self.log_std_min, self.log_std_max)

        if deterministic:
            pre_tanh = mean
            action = torch.tanh(pre_tanh)
            logp = None
        else:
            eps = torch.randn_like(mean)
            pre_tanh = mean + eps * torch.exp(log_std)
            action = torch.tanh(pre_tanh)
            logp = self._tanh_normal_log_prob(pre_tanh, mean, log_std)
        return action, logp


class Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        hidden = 512
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


# ---------------------------------------------------------------------------
# Multi-agent Soft Actor Critic
# ---------------------------------------------------------------------------


class MultiAgentSAC:
    def __init__(self, obs_uav_dim: int, act_uav_dim: int, cfg: Config) -> None:
        self.obs_uav_dim = obs_uav_dim
        self.act_uav_dim = act_uav_dim
        self.cfg = cfg
        self.device = cfg.device
        self.n_agent = cfg.n_uav

        self.actor = Actor(cfg.inference_cap_per_uav, obs_uav_dim, act_uav_dim).to(self.device)
        joint_obs_dim = self.n_agent * self.obs_uav_dim
        joint_act_dim = self.n_agent * self.act_uav_dim
        self.q1 = Critic(joint_obs_dim, joint_act_dim).to(self.device)
        self.q2 = Critic(joint_obs_dim, joint_act_dim).to(self.device)
        self.q1_target = Critic(joint_obs_dim, joint_act_dim).to(self.device)
        self.q2_target = Critic(joint_obs_dim, joint_act_dim).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.lr_critic
        )
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(cfg.sac_alpha_init, device=self.device)))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        self.target_entropy = -float(cfg.sac_target_entropy_scale) * self.n_agent * self.act_uav_dim

        self.huber = nn.SmoothL1Loss(reduction="none")
        self.obs_rms = RunningMeanStd((self.obs_uav_dim,), epsilon=1e-4)
        self.reward_rms = RunningMeanStd((1,), epsilon=1e-4)
        self.sac_alpha_hist: List[float] = []
        self.logp_hist: List[float] = []

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    @staticmethod
    def _pack_joint(x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        return x.reshape(b, -1)

    @torch.no_grad()
    def normalise_obs(self, obs_env_np: np.ndarray) -> np.ndarray:
        obs = torch.tensor(obs_env_np, dtype=torch.float32)
        flat = obs.reshape(-1, obs.size(-1))
        self.obs_rms.update(flat)
        norm = self.obs_rms.normalise(flat)
        return norm.view_as(obs).numpy()

    @torch.no_grad()
    def take_action(self, obs_env_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_norm_np = self.normalise_obs(obs_env_np)
        obs_uav = torch.tensor(obs_norm_np, dtype=torch.float32, device=self.device)
        action, _ = self.actor.sample(obs_uav, deterministic=deterministic)
        return action.detach().cpu().numpy()

    def soft_update(self, net: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.data.mul_(1.0 - self.cfg.tau)
                tp.data.add_(self.cfg.tau * p.data)

    def update(self, transition: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, np.ndarray, float, float, float]:
        states = transition["states"]
        actions = transition["actions"]
        rewards = transition["rewards"]
        next_states = transition["next_states"]
        dones = transition["dones"]
        weight = transition["weight"]
        index = transition["index"]

        b, u, fo = states.shape
        fa = actions.shape[-1]
        clamp_q_min, clamp_q_max = -1e6, 1e6

        states_flat = states.reshape(b * u, fo)
        next_states_flat = next_states.reshape(b * u, fo)
        self.obs_rms.update(states_flat.detach().cpu())
        self.obs_rms.update(next_states_flat.detach().cpu())

        states_norm = self.obs_rms.normalise(states_flat).view_as(states).to(self.device)
        next_states_norm = self.obs_rms.normalise(next_states_flat).view_as(next_states).to(self.device)

        with torch.no_grad():
            next_states_pack = self._pack_joint(next_states_norm)
            next_states_norm_flat = next_states_norm.reshape(b * u, fo)
            next_actions_flat, next_logp_flat = self.actor.sample(next_states_norm_flat.to(self.device))
            next_actions = next_actions_flat.view(b, u, fa)
            next_actions_pack = self._pack_joint(next_actions)
            next_q1 = self.q1_target(next_states_pack, next_actions_pack)
            next_q2 = self.q2_target(next_states_pack, next_actions_pack)
            next_min_q = torch.clamp(torch.min(next_q1, next_q2), -1e3, 1e3)
            joint_logp_next = next_logp_flat.view(b, u, 1).sum(dim=1)

            self.reward_rms.update(rewards.detach().cpu())
            r_team = rewards / torch.sqrt(self.reward_rms.var.to(rewards.device).clamp_min(1.0))

            v_target = next_min_q - self.alpha.detach() * joint_logp_next
            y = r_team + self.cfg.gamma * v_target * (1.0 - dones)

        states_pack = self._pack_joint(states_norm)
        actions_pack = self._pack_joint(actions)
        q1 = self.q1(states_pack, actions_pack).clamp(clamp_q_min, clamp_q_max)
        q2 = self.q2(states_pack, actions_pack).clamp(clamp_q_min, clamp_q_max)
        critic_loss = (weight * (self.huber(q1, y) + self.huber(q2, y))).mean()

        self.critic_optimizer.zero_grad(set_to_none=True)
        if torch.isfinite(critic_loss):
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), self.cfg.grad_clip_norm)
            self.critic_optimizer.step()

        states_norm_flat = states_norm.reshape(b * u, fo)
        actions_pi_flat, logp_flat = self.actor.sample(states_norm_flat.to(self.device), deterministic=False)
        actions_pi = actions_pi_flat.view(b, u, fa)
        actions_pi_pack = self._pack_joint(actions_pi)
        q1_pi = self.q1(states_pack, actions_pi_pack)
        q2_pi = self.q2(states_pack, actions_pi_pack)
        q_pi = torch.min(q1_pi, q2_pi)
        joint_logp = logp_flat.view(b, u, 1).sum(dim=1)
        actor_loss = (self.alpha.detach() * joint_logp - q_pi).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        if torch.isfinite(actor_loss):
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
            self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (joint_logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        if torch.isfinite(alpha_loss):
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(math.log(1e-4), math.log(10.0))

        self.soft_update(self.q1, self.q1_target)
        self.soft_update(self.q2, self.q2_target)

        td1 = torch.abs(q1.detach() - y).squeeze(-1).cpu().numpy()
        td2 = torch.abs(q2.detach() - y).squeeze(-1).cpu().numpy()
        td = 0.5 * (td1 + td2)
        cap = getattr(self.cfg, "per_priority_cap", 10.0)
        priorities = np.clip(td, 1e-5, cap)

        self.sac_alpha_hist.append(float(self.alpha.item()))
        self.logp_hist.append(float((-joint_logp.mean()).item()))

        return index, priorities, float(critic_loss.item()), float(actor_loss.item()), float(alpha_loss.item())


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train() -> None:
    os.makedirs(cfg.save_dir, exist_ok=True)
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        print(f"[Device] CUDA available | #{torch.cuda.device_count()} | GPU={torch.cuda.get_device_name(0)}")
    else:
        print("[Device] uses CPU")

    env = MultiUAVEnv(cfg)
    state = env.reset()
    per_obs_dim = state.shape[1]
    per_act_dim = 2 + 2 * (cfg.inference_cap_per_uav + 1)
    buffer = ReplayBuffer(cfg.buffer_size, per_obs_dim, per_act_dim, cfg.n_uav, cfg.device, cfg.buff_alpha_init)
    agent = MultiAgentSAC(per_obs_dim, per_act_dim, cfg)
    print("[Check] Actor device:", next(agent.actor.parameters()).device)

    return_list: List[float] = []
    delay_log: List[float] = []
    qos_log: List[float] = []
    pen_proj_log: List[float] = []
    pen_energy_log: List[float] = []
    service_util: List[float] = []
    b_alloc_log: List[float] = []
    c_alloc_log: List[float] = []
    delay_penalty_log: List[float] = []
    loss_c_log: List[float] = []
    loss_a_log: List[float] = []
    loss_alpha_log: List[float] = []

    total_steps = cfg.episodes * cfg.horizon
    total_l = 0
    t0 = perf_counter()
    episode_times: List[float] = []

    for iter_idx in range(10):
        with tqdm(total=cfg.episodes // 10, desc=f"Iteration {iter_idx + 1}", leave=True) as pbar:
            for epi in range(cfg.episodes // 10):
                ep_t0 = perf_counter()
                ep_return = 0.0
                state = env.reset()
                done = False
                while not done:
                    buffer.beta = linear_anneal(total_l, cfg.buffer_beta_init, cfg.buffer_beta_final, total_steps)
                    buffer.alpha = (
                        cfg.buff_alpha_init
                        if buffer.len < cfg.start_sampling
                        else linear_anneal(total_l, cfg.buff_alpha_init, cfg.buff_alpha_final, cfg.buff_alpha_warmup_steps)
                    )

                    action = agent.take_action(state)
                    next_state, reward, done, info = env.step(action)
                    buffer.push(state, action, reward, next_state, float(done))
                    state = next_state
                    total_l += 1
                    ep_return += reward

                    delay_log.append(info["mean_delay"])
                    qos_log.append(info["mean_qos"])
                    b_alloc_log.append(info["bandwidth_alloc"])
                    c_alloc_log.append(info["computing_alloc"])
                    pen_proj_log.append(info["pen_proj"])
                    pen_energy_log.append(info["pen_energy_step"])
                    service_util.append(info["service_util"])
                    delay_penalty_log.append(info["delay_penalty"])

                    if (
                        (cfg.episodes // 10 * iter_idx + epi + 1 > cfg.train_warmup_episodes)
                        and (buffer.len > cfg.start_sampling)
                    ):
                        b_s, b_a, b_r, b_ns, b_d, b_w, b_i = buffer.sample(cfg.batch_size)
                        transition = {
                            "states": b_s,
                            "actions": b_a,
                            "next_states": b_ns,
                            "rewards": b_r,
                            "dones": b_d,
                            "weight": b_w,
                            "index": b_i,
                        }
                        index, priorities, loss_c, loss_a, loss_alpha = agent.update(transition)
                        buffer.update_priorities(index, priorities)
                        loss_c_log.append(loss_c)
                        loss_a_log.append(loss_a)
                        loss_alpha_log.append(loss_alpha)

                episode_times.append(perf_counter() - ep_t0)
                return_list.append(ep_return)

                ep_idx = cfg.episodes // 10 * iter_idx + epi + 1
                if (epi + 1) % 10 == 0:
                    pbar.set_postfix(
                        {
                            "Episode": ep_idx,
                            "Return": f"{ep_return:.3f}",
                            "Delay": f"{delay_log[-1]:.3f}",
                            "QoS": f"{qos_log[-1]:.3f}",
                            "Penalty_proj": f"{pen_proj_log[-1]:.3f}",
                            "Penalty_energy": f"{pen_energy_log[-1]:.3f}",
                            "Delay_pen": f"{delay_penalty_log[-1]:.3f}",
                            "Service_util": f"{service_util[-1]:.3f}",
                            "t/ep": f"{episode_times[-1]:.2f}s",
                        }
                    )
                pbar.update(1)

    for name, arr in [
        ("Reward", return_list),
        ("Delay", delay_log),
        ("QoS", qos_log),
        ("Penalty_proj", pen_proj_log),
        ("Penalty_energy", pen_energy_log),
        ("Service_util", service_util),
        ("Delay_penalty", delay_penalty_log),
    ]:
        mean, std = tail_stats(arr, min(1000, len(arr)))
        print(f"[Last100] {name}: mean={mean:.3f}, std={std:.3f}")

    total_sec = perf_counter() - t0
    print(
        f"[Time] total={_format_duration(total_sec)} | avg/ep={np.mean(episode_times):.2f}s | "
        f"avg/step={(total_sec / max(1, total_l)):.6f}s"
    )

    if matplotlib is None or plt is None:
        return

    def _plot_series(values: Sequence[float], title: str, ylabel: str, filename: str) -> None:
        os.makedirs(cfg.save_dir, exist_ok=True)
        x = np.arange(len(values))
        y = np.asarray(values, dtype=float)
        plt.figure()
        plt.plot(x, y, label=title)
        plt.xlabel("Episode")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.save_dir, filename))
        plt.close()

    _plot_series(return_list, "Episode return", "Return", "return_trend.png")
    _plot_series(qos_log, "QoS", "QoS", "qos_trend.png")
    _plot_series(delay_log, "Delay", "Delay (s)", "delay_trend.png")
    _plot_series(pen_proj_log, "Projection penalty", "Penalty", "pen_proj_trend.png")
    _plot_series(pen_energy_log, "Energy penalty", "Penalty", "pen_energy_trend.png")
    _plot_series(service_util, "Service utilisation", "Utilisation", "service_util_trend.png")
    _plot_series(delay_penalty_log, "Delay penalty", "Penalty", "delay_penalty_trend.png")
    _plot_series(loss_a_log, "Actor loss", "Loss", "actor_loss_trend.png")
    _plot_series(loss_c_log, "Critic loss", "Loss", "critic_loss_trend.png")
    _plot_series(loss_alpha_log, "Temperature loss", "Loss", "alpha_loss_trend.png")


if __name__ == "__main__":  # pragma: no cover - manual execution entry point
    train()
