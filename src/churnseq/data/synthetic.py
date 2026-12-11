"""合成数据生成器：只用来验证整条流程能跑通，不代表真实数据上的效果。

生成三张表，格式与 docs/02_数据接口说明.md 一致：
- daily：用户 × 日，8 个占位指标，没有记录的天不写行；
- wide：用户 × 截止日，16 周的周汇总 + 少量静态字段，模拟现有 GBDT 宽表；
- labels：用户 × 截止日，标签窗口内是否离网。

模拟的机制（都是人为设定，仅供跑通）：
- 用户有活跃度、不满意度、网络质量等隐变量，影响用量和离网风险；
- 离网用户在离网前有不同模式：逐渐下降、断续出现连续零活动、毫无征兆；
- 非离网用户也会有出差、旅行等连续低活跃时段，避免"有零活动就一定离网"；
- 离网后不再有记录，另有约 1% 的天随机缺失。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .timeline import Timeline

METRICS = [
    "call_out_min", "call_in_min", "call_cnt", "data_mb",
    "sms_cnt", "recharge_amt", "complaint_cnt", "cell_cnt",
]
NEVER = 10**9  # 不离网


def _simulate(n_users: int, tl: Timeline, rng: np.random.Generator):
    N, T = n_users, tl.num_days
    # ---- 静态属性与隐变量 ----
    activity = rng.normal(0, 1, N)
    dissat = rng.normal(0, 1, N)
    network_bad = rng.random(N) < 0.1
    prepaid = rng.random(N) < 0.5
    contract = (~prepaid) & (rng.random(N) < 0.4)
    age = np.clip(rng.normal(38, 12, N), 18, 80).round()
    device_age = rng.gamma(2.0, 180.0, N).round()
    tenure0 = rng.gamma(2.0, 400.0, N).round()  # 第 0 天时的在网天数
    join_day = np.full(N, -1)
    new = rng.random(N) < 0.12
    join_day[new] = rng.integers(0, T - 60, new.sum())
    tenure0[new] = 0

    # ---- 离网时间：日风险由静态属性和隐变量决定 ----
    tenure_years = (tenure0 + 1) / 365
    log_h = (
        np.log(9e-4)
        + 0.45 * dissat + 0.5 * prepaid - 0.9 * contract + 0.7 * network_bad
        - 0.25 * np.log(tenure_years + 0.3) - 0.2 * activity
    )
    h = np.clip(np.exp(log_h), 1e-6, 0.05)
    start = np.maximum(join_day, 0)
    churn_day = start + rng.geometric(h) + 30  # 入网后至少 30 天
    churn_day = np.where(churn_day < T, churn_day, NEVER)
    churner = churn_day < T

    # ---- 基础用量水平 ----
    mu = np.log([25, 20, 8, 800, 2, 1, 1, 6])
    sig = np.array([0.8, 0.8, 0.6, 1.0, 1.0, 0, 0, 0.4])
    level = mu[None, :] + sig[None, :] * (0.7 * activity[:, None] + 0.7 * rng.normal(0, 1, (N, 8)))
    weekend = np.exp(rng.normal(0, 0.3, N))  # 周末流量倍数，通话反向

    t = np.arange(T)
    dow = tl.dow(t)
    is_we = (dow >= 5).astype(float)

    # ---- 日级活跃倍数：旅行（所有人）、离网前模式（离网用户） ----
    mult = np.ones((N, T), dtype=np.float32)
    n_trip = rng.poisson(1.0, N)
    for u in np.nonzero(n_trip)[0]:
        for _ in range(n_trip[u]):
            s = rng.integers(0, T)
            mult[u, s:s + rng.integers(4, 15)] *= 0.05
    pattern = np.where(rng.random(N) < 0.55, 0, np.where(rng.random(N) < 0.55, 1, 2))  # 0 下降 1 断续 2 无征兆
    recharge_stop = np.full(N, NEVER)
    for u in np.nonzero(churner)[0]:
        c = churn_day[u]
        if pattern[u] == 0:
            D = rng.integers(14, 57)
            r = rng.uniform(0.1, 0.5)
            s = max(c - D, 0)
            mult[u, s:c] *= np.linspace(1.0, r, c - s)
            recharge_stop[u] = c - D
        elif pattern[u] == 1:
            for _ in range(rng.integers(2, 5)):
                s = c - rng.integers(3, 29)
                mult[u, max(s, 0):max(s + rng.integers(2, 6), 0)] = 0.0
            mult[u, max(c - 28, 0):c] *= 0.8
            recharge_stop[u] = c - 20

    # ---- 逐指标生成 ----
    vals = np.zeros((N, T, 8), dtype=np.float32)
    we_eff = np.where(is_we[None, :] > 0, 1.0 / weekend[:, None], 1.0)
    for m in [0, 1, 2, 4]:  # 通话、短信：周末倍数反向
        lam = np.exp(level[:, m:m + 1]) * we_eff * mult
        if m in (2, 4):
            vals[:, :, m] = rng.poisson(lam)
        else:
            vals[:, :, m] = (lam * rng.lognormal(0, 0.5, (N, T))).round(1)
            vals[:, :, m] *= rng.random((N, T)) > 0.08
    we_data = np.where(is_we[None, :] > 0, weekend[:, None], 1.0)
    vals[:, :, 3] = (np.exp(level[:, 3:4]) * we_data * mult * rng.lognormal(0, 0.6, (N, T))).round(1)
    vals[:, :, 7] = rng.poisson(np.exp(level[:, 7:8]) * np.clip(mult, 0.1, None)) * (mult > 0.02)

    # 充值：预付费按周期，后付费每月固定日缴费
    cycle = rng.integers(7, 31, N)
    amount = np.round(rng.lognormal(np.log(50), 0.4, N))
    p_rch = np.where(prepaid, 1.0 / cycle, 0.0)[:, None] * np.ones((1, T))
    bill_day = rng.integers(1, 28, N)
    dom = np.array([tl.to_date(i).day for i in t])
    p_rch = np.where(~prepaid[:, None] & (dom[None, :] == bill_day[:, None]), 0.95, p_rch)
    p_rch = np.where(t[None, :] >= recharge_stop[:, None], p_rch * 0.1, p_rch)
    vals[:, :, 5] = (rng.random((N, T)) < p_rch) * amount[:, None]

    # 投诉：不满意、网络差的人更多，离网前（下降型）再升高
    lam_c = 0.004 * np.exp(0.8 * dissat + 1.5 * network_bad)[:, None] * np.ones((1, T))
    pre = churner[:, None] & (t[None, :] >= churn_day[:, None] - 30) & (pattern[:, None] == 0)
    lam_c = np.where(pre, lam_c * 4, lam_c)
    vals[:, :, 6] = rng.poisson(lam_c)

    # ---- 观测：入网后、离网前，另有 1% 随机缺失 ----
    observed = (t[None, :] >= start[:, None]) & (t[None, :] < churn_day[:, None])
    observed &= rng.random((N, T)) > 0.01
    vals[~observed] = 0

    static = pd.DataFrame({
        "prepaid": prepaid.astype(int),
        "contract": contract.astype(int),
        "age": age,
        "device_age": device_age,
        "tenure0": tenure0,
        "join_day": join_day,
        "drop_rate": np.clip(0.01 + 0.04 * network_bad + rng.normal(0, 0.01, N), 0, None).round(4),
        "plan_type": np.where(prepaid, "prepaid", np.where(contract, "contract", "postpaid")),
    })
    return vals, observed, churn_day, static


def make_synthetic(n_users: int, tl: Timeline, cutoffs: list[int], label_gap: int,
                   label_window: int, seed: int = 0, min_tenure: int = 30):
    """返回 (daily, wide, labels, truth) 四个 DataFrame。truth 是生成时的离网日，仅供检查。"""
    rng = np.random.default_rng(seed)
    vals, observed, churn_day, static = _simulate(n_users, tl, rng)
    N, T, F = vals.shape
    uid = np.array([f"U{i:08d}" for i in range(N)])

    # ---- daily：只写有观测的行 ----
    uu, dd = np.nonzero(observed)
    dates = np.datetime64(tl.start_date, "D") + dd.astype("timedelta64[D]")
    daily = pd.DataFrame({"user_id": uid[uu], "stat_date": dates})
    for m, name in enumerate(METRICS):
        daily[name] = vals[uu, dd, m]

    # ---- wide 与 labels：每个截止日一份 ----
    start = np.maximum(static["join_day"].to_numpy(), 0)
    wides, labs = [], []
    for c in cutoffs:
        elig = (start <= c - min_tenure) & (churn_day >= c + label_gap)
        idx = np.nonzero(elig)[0]
        w = pd.DataFrame({"user_id": uid[idx], "cutoff_date": tl.to_date(c)})
        hist = vals[idx, c - 112:c]  # 16 周
        weekly = hist.reshape(len(idx), 16, 7, F).sum(2)[:, ::-1]  # w01 = 最近一周
        cols = {}
        for m, name in enumerate(METRICS):
            for k in range(16):
                cols[f"{name}_w{k + 1:02d}"] = weekly[:, k, m]
            cols[f"{name}_mean16w"] = weekly[:, :, m].mean(1)
            cols[f"{name}_ratio_4w_12w"] = weekly[:, :4, m].mean(1) / (weekly[:, 4:, m].mean(1) + 1e-3)
        active = (hist[:, -28:].sum(2) > 0) & observed[idx, c - 28:c]
        cols["active_days_28d"] = active.sum(1)
        cols["tenure_days"] = np.where(static["join_day"].to_numpy()[idx] >= 0,
                                       c - static["join_day"].to_numpy()[idx],
                                       static["tenure0"].to_numpy()[idx] + c)
        for k in ["prepaid", "contract", "age", "device_age", "drop_rate", "plan_type"]:
            cols[k] = static[k].to_numpy()[idx]
        w = pd.concat([w, pd.DataFrame(cols)], axis=1)
        wides.append(w)
        lab = (churn_day[idx] >= c + label_gap) & (churn_day[idx] < c + label_gap + label_window)
        labs.append(pd.DataFrame({"user_id": uid[idx], "cutoff_date": tl.to_date(c), "churn": lab.astype(int)}))
    wide = pd.concat(wides, ignore_index=True)
    wide["cutoff_date"] = pd.to_datetime(wide["cutoff_date"])
    labels = pd.concat(labs, ignore_index=True)
    labels["cutoff_date"] = pd.to_datetime(labels["cutoff_date"])
    truth = pd.DataFrame({"user_id": uid, "churn_day": churn_day})
    return daily, wide, labels, truth
