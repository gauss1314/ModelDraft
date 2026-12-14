"""稠密序列研究（docs/04_序列稠密化研究.md）：从 Yambda 原始事件为每个标签样本构造几种序列表示。

为什么单独做：主流程的序列是"每天一个 token、10 个日汇总指标"的固定网格。这里检验另外几种做法能不能让
序列模型拿到更多信号：更细的时间粒度（小时）、更粗的粒度（周）、每个时间桶更丰富的汇总（活跃小时数、
会话数、跳过率等比值）、多分辨率窗口（越近越细）、去掉空天的活跃日序列、以及会话级序列（带时间间隔编码）。

所有表示都只用截止日之前 112 天（和主流程一致）的事件，样本和主流程完全相同（标签表 ∩ 宽表，训练/验证/测试切点）。
会话在截止日边界强制切开，保证没有一条会话跨过任何截止日（否则会把截止日之后的行为带进输入）。

产物（out_dir）：
- samples.parquet           样本表（全局顺序），user_id、cutoff（第几天）、split、label、uid
- rep_<名字>.npy             [N, L, F] float16，每个样本的序列
- rep_<名字>.valid.npy       [N, L] bool，只有变长序列（会话、活跃日）才有
- rep_<名字>.json            特征名、长度
- event_feats.parquet       给 GBDT 用的事件级汇总特征（按样本顺序）
- sample_stats.parquet      每个样本 112 天窗口的稀疏度统计
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..utils import log

SEQ_DAYS = 112
SESSION_GAP = 1800          # 两条事件相隔超过 30 分钟算新会话
MAX_SESSIONS = 128
# 小时立方体的通道
CH = ["listen", "listen_min", "full", "skip", "organic", "like", "dislike", "other", "any", "sess_start",
      "active", "distinct"]
NCH = len(CH)
BUCKET_FEATS = ["log_listen", "log_listen_min", "log_full", "log_skip", "log_organic", "log_like", "log_dislike",
                "log_other", "log_active_hours", "log_sessions", "log_distinct",
                "skip_ratio", "full_ratio", "organic_ratio", "like_rate", "active"]
META_FEATS = ["log_hours_to_cutoff", "log_width_hours", "hod_sin", "hod_cos", "dow_sin", "dow_cos"]
SESSION_FEATS = ["log_events", "log_listen", "log_listen_min", "full_ratio", "skip_ratio", "organic_ratio",
                 "log_like", "log_dislike", "log_other", "log_distinct", "log_duration_min",
                 "log_gap_prev_h", "first_session", "log_hours_to_cutoff", "hod_sin", "hod_cos", "dow_sin", "dow_cos"]

REPS = {
    # 名字: (长度, 是否变长)
    "day_base": (112, False),
    "day_rich": (112, False),
    "week": (16, False),
    "multires": (109, False),
    "activeday": (112, True),
    "session": (MAX_SESSIONS, True),
}


def bucket_feats(S: np.ndarray, distinct: np.ndarray) -> np.ndarray:
    """时间桶的通道和 S [..., NCH]（distinct 单独给）-> 16 个特征。"""
    lis = S[..., 0]
    safe = np.maximum(lis, 1.0)
    has = lis > 0
    logs = np.log1p(S[..., :8])
    out = [logs, np.log1p(S[..., 10:11]), np.log1p(S[..., 9:10]), np.log1p(distinct[..., None]),
           np.where(has, S[..., 3] / safe, 0)[..., None], np.where(has, S[..., 2] / safe, 0)[..., None],
           np.where(has, S[..., 4] / safe, 0)[..., None], (S[..., 5] / (lis + 1))[..., None],
           (S[..., 8] > 0)[..., None].astype(np.float32)]
    return np.concatenate(out, -1).astype(np.float32)


def meta_feats(hours_to_cutoff: np.ndarray, width: np.ndarray, start_hour_abs: np.ndarray, hourly: np.ndarray):
    """每个 token 的时间元信息：离截止多少小时（桶末尾）、桶宽、一天里的几点（只对小时桶）、相对星期几。"""
    hod = start_hour_abs % 24
    day = start_hour_abs // 24
    a = 2 * np.pi * hod / 24
    b = 2 * np.pi * (day % 7) / 7
    return np.stack([np.log1p(hours_to_cutoff) / 8, np.log1p(width) / 6,
                     np.where(hourly, np.sin(a), 0), np.where(hourly, np.cos(a), 0),
                     np.sin(b), np.cos(b)], -1).astype(np.float32)


class RepWriter:
    def __init__(self, out: Path, n: int):
        self.out, self.n, self.arr, self.valid = out, n, {}, {}

    def put(self, name: str, rows: np.ndarray, x: np.ndarray, valid: np.ndarray | None = None, names=None):
        if name not in self.arr:
            self.arr[name] = np.lib.format.open_memmap(self.out / f"rep_{name}.npy", mode="w+", dtype=np.float16,
                                                       shape=(self.n,) + x.shape[1:])
            if valid is not None:
                self.valid[name] = np.lib.format.open_memmap(self.out / f"rep_{name}.valid.npy", mode="w+",
                                                             dtype=bool, shape=(self.n, x.shape[1]))
            with open(self.out / f"rep_{name}.json", "w", encoding="utf-8") as f:
                json.dump({"len": int(x.shape[1]), "features": names, "variable": valid is not None}, f,
                          ensure_ascii=False, indent=1)
        self.arr[name][rows] = np.clip(x, -6e4, 6e4).astype(np.float16)
        if valid is not None:
            self.valid[name][rows] = valid

    def flush(self):
        for a in list(self.arr.values()) + list(self.valid.values()):
            a.flush()


def _events_batches(path: Path, row_groups_per_batch: int):
    """按行组分批读事件，每批只含完整用户（文件按 uid 排序）。"""
    cols = ["uid", "item_id", "timestamp", "is_organic", "event_type", "played_ratio_pct", "track_length_seconds"]
    f = pq.ParquetFile(path)
    n_rg = f.metadata.num_row_groups
    carry = None
    for start in range(0, n_rg, row_groups_per_batch):
        rgs = list(range(start, min(start + row_groups_per_batch, n_rg)))
        t = f.read_row_groups(rgs, columns=cols).to_pandas()
        if carry is not None:
            t = pd.concat([carry, t], ignore_index=True)
        if rgs[-1] < n_rg - 1:
            last = t["uid"].iloc[-1]
            carry, t = t[t["uid"] == last], t[t["uid"] != last]
        else:
            carry = None
        yield rgs[-1] + 1, n_rg, t


def build(raw: Path, samples: pd.DataFrame, cutoff_days: list[int], num_days: int, out: Path,
          row_groups_per_batch: int = 20, chunk: int = 600):
    """samples：uid（int）、cutoff（天）、按 (uid, cutoff) 排好序，行号就是全局顺序。"""
    out.mkdir(parents=True, exist_ok=True)
    N = len(samples)
    Th = num_days * 24
    W = SEQ_DAYS * 24
    cut_secs = np.asarray(sorted(cutoff_days), np.int64) * 86400
    writer = RepWriter(out, N)
    s_uid = samples["uid"].to_numpy(np.int64)
    s_cut = samples["cutoff"].to_numpy(np.int64)
    ev_rows, st_rows = [], []
    for done, n_rg, t in _events_batches(raw, row_groups_per_batch):
        uid = t["uid"].to_numpy(np.int64)
        ts = t["timestamp"].to_numpy(np.int64)
        order = np.lexsort((ts, uid))
        uid, ts = uid[order], ts[order]
        item = t["item_id"].to_numpy(np.int64)[order]
        et = t["event_type"].astype(str).to_numpy()[order]
        ratio = t["played_ratio_pct"].to_numpy(np.float32)[order]
        length = t["track_length_seconds"].to_numpy(np.float32)[order]
        organic = t["is_organic"].to_numpy()[order] == 1
        del t
        users, li = np.unique(uid, return_inverse=True)
        nU = len(users)
        lis = et == "listen"
        hour = ts // 3600
        flat = li * Th + hour
        # 会话：用户变了、间隔超 30 分钟、或跨过某个截止日，都切开
        epoch = np.searchsorted(cut_secs, ts, side="right")
        new = np.ones(len(ts), bool)
        new[1:] = (uid[1:] != uid[:-1]) | (ts[1:] - ts[:-1] > SESSION_GAP) | (epoch[1:] != epoch[:-1])
        sid = np.cumsum(new) - 1
        nS = int(sid[-1]) + 1
        first_idx = np.nonzero(new)[0]
        last_idx = np.r_[first_idx[1:] - 1, len(ts) - 1]

        # 小时立方体 [nU*Th, NCH]
        cube = np.zeros((nU * Th, NCH), np.float32)
        lmin = np.where(lis, np.clip(np.nan_to_num(ratio), 0, 100) / 100 * np.nan_to_num(length) / 60, 0)
        chans = [lis, lmin, lis & (ratio >= 50), lis & (ratio < 10), lis & organic, et == "like", et == "dislike",
                 (et == "unlike") | (et == "undislike"), np.ones(len(ts), bool)]
        for c, w in enumerate(chans):
            cube[:, c] = np.bincount(flat, weights=w.astype(np.float64), minlength=nU * Th)
        cube[:, 9] = np.bincount(flat[first_idx], minlength=nU * Th)
        cube[:, 10] = cube[:, 8] > 0
        key = pd.DataFrame({"f": flat[lis], "i": item[lis]}).drop_duplicates()
        cube[:, 11] = np.bincount(key["f"].to_numpy(), minlength=nU * Th)
        cube = cube.reshape(nU, Th, NCH)
        # 每天的不同曲目数（精确值）
        dflat = li * num_days + ts // 86400
        dkey = pd.DataFrame({"f": dflat[lis], "i": item[lis]}).drop_duplicates()
        ddist = np.bincount(dkey["f"].to_numpy(), minlength=nU * num_days).reshape(nU, num_days).astype(np.float32)
        dany = cube[..., 8].reshape(nU, num_days, 24).sum(2) > 0               # [nU, T_d]
        idx_d = np.where(dany, np.arange(num_days)[None, :], -10**6)
        last_active_upto = np.maximum.accumulate(idx_d, axis=1)                # 截至当天（含）最后活跃的一天

        # 会话表
        def sb(w):
            return np.bincount(sid, weights=w.astype(np.float64), minlength=nS)
        ses = {
            "uli": li[first_idx], "start": ts[first_idx], "end": ts[last_idx],
            "events": sb(np.ones(len(ts), bool)), "listen": sb(lis), "listen_min": sb(lmin),
            "full": sb(lis & (ratio >= 50)), "skip": sb(lis & (ratio < 10)), "organic": sb(lis & organic),
            "like": sb(et == "like"), "dislike": sb(et == "dislike"),
            "other": sb((et == "unlike") | (et == "undislike")),
        }
        sk = pd.DataFrame({"s": sid[lis], "i": item[lis]}).drop_duplicates()
        ses["distinct"] = np.bincount(sk["s"].to_numpy(), minlength=nS).astype(np.float64)
        prev_end = np.r_[-1, ses["end"][:-1]]
        same = np.r_[False, ses["uli"][1:] == ses["uli"][:-1]]
        ses["gap_prev"] = np.where(same, (ses["start"] - prev_end) / 3600, 0)
        ses["first"] = ~same
        skey = ses["uli"] * (10**9) + ses["start"]
        del uid, ts, item, et, ratio, length, organic, lis, hour, flat, epoch, new, sid

        # 这批用户的样本
        lo, hi = np.searchsorted(s_uid, users[0]), np.searchsorted(s_uid, users[-1], side="right")
        rows_all = np.arange(lo, hi)
        if len(rows_all) == 0:
            continue
        sl_all = np.searchsorted(users, s_uid[rows_all])
        for c0 in range(0, len(rows_all), chunk):
            rows = rows_all[c0:c0 + chunk]
            sl = sl_all[c0:c0 + chunk]
            c = s_cut[rows]
            n = len(rows)
            C = c * 86400
            hidx = (c[:, None] - SEQ_DAYS) * 24 + np.arange(W)[None, :]
            hw = cube[sl[:, None], hidx]                                       # [n, W, NCH]
            hd = hw.reshape(n, SEQ_DAYS, 24, NCH)
            day = hd.sum(2)
            day[..., 10] = (hd[..., 8] > 0).sum(2)
            didx = c[:, None] - SEQ_DAYS + np.arange(SEQ_DAYS)[None, :]
            ddis = ddist[sl[:, None], didx]                                    # [n, 112]
            day_abs_h = didx * 24
            # ---- day_base：主流程同款的 10 个日指标（unlike/undislike 合并成一个）+ 活跃标志
            dmeta = meta_feats((c[:, None] - didx - 1) * 24.0, np.full(didx.shape, 24.0), day_abs_h,
                               np.zeros(didx.shape, bool))
            base = np.concatenate([np.log1p(day[..., [0, 1, 2, 3, 4]]), np.log1p(ddis[..., None]),
                                   np.log1p(day[..., [5, 6, 7]]), (day[..., 8:9] > 0).astype(np.float32), dmeta], -1)
            writer.put("day_base", rows, base, names=["log_listen", "log_listen_min", "log_full", "log_skip",
                                                      "log_organic", "log_distinct", "log_like", "log_dislike",
                                                      "log_other", "active"] + META_FEATS)
            # ---- day_rich：16 个桶特征 + 显式的近期特征
            bf = bucket_feats(day, ddis)
            lau = last_active_upto[sl[:, None], didx - 1]                      # 前一天为止最后活跃日
            gap = np.clip(didx - lau, 0, 400)
            act = (day[..., 8] > 0).astype(np.float32)
            cs = np.concatenate([np.zeros((n, 1)), np.cumsum(act, 1)], 1)
            roll_act = (cs[:, 7:] - cs[:, :-7])
            roll_act = np.concatenate([cs[:, 1:7], roll_act], 1) / 7          # 截至当天的 7 天活跃天数 / 7
            ll = day[..., 0]
            cl = np.concatenate([np.zeros((n, 1)), np.cumsum(ll, 1)], 1)
            roll_l = np.concatenate([cl[:, 1:7], cl[:, 7:] - cl[:, :-7]], 1)
            trend = np.log1p(roll_l) - np.log1p(ll.sum(1, keepdims=True) / 16)
            rich = np.concatenate([bf, np.log1p(gap)[..., None], roll_act[..., None], trend[..., None], dmeta], -1)
            writer.put("day_rich", rows, rich, names=BUCKET_FEATS + ["log_days_since_prev_active", "active_7d_frac",
                                                                     "listen_7d_vs_window"] + META_FEATS)
            # ---- week：16 周
            wk = day.reshape(n, 16, 7, NCH).sum(2)
            wdis = ddis.reshape(n, 16, 7).sum(2)                               # 周内每天不同曲目数之和（近似）
            wabs = (c[:, None] - SEQ_DAYS + 7 * np.arange(16)[None, :]) * 24
            wmeta = meta_feats((15 - np.arange(16))[None, :].repeat(n, 0) * 168.0, np.full((n, 16), 168.0), wabs,
                               np.zeros((n, 16), bool))
            wact = (day[..., 8] > 0).reshape(n, 16, 7).sum(2) / 7
            week = np.concatenate([bucket_feats(wk, wdis), wact[..., None], wmeta], -1)
            writer.put("week", rows, week, names=BUCKET_FEATS + ["active_days_frac"] + META_FEATS)
            # ---- multires：第 29～112 天前按周（12），第 4～28 天前按天（25），最近 3 天按小时（72）
            hrs = hw[:, -72:]
            hdis = hrs[..., 11]
            habs = (c[:, None] * 24 - 72 + np.arange(72)[None, :])
            hmeta = meta_feats((71 - np.arange(72))[None, :].repeat(n, 0).astype(np.float64),
                               np.ones((n, 72)), habs, np.ones((n, 72), bool))
            mr = np.concatenate([
                np.concatenate([bucket_feats(wk[:, :12], wdis[:, :12]), wmeta[:, :12]], -1),
                np.concatenate([bf[:, 84:109], dmeta[:, 84:109]], -1),
                np.concatenate([bucket_feats(hrs, hdis), hmeta], -1)], 1)
            writer.put("multires", rows, mr, names=BUCKET_FEATS + META_FEATS)
            # ---- activeday：窗口里有行为的天（去掉空天），带间隔编码，右对齐
            gap_prev = np.log1p(gap)
            dist_c = np.log1p(c[:, None] - didx - 1)
            feat_ad = np.concatenate([bf, gap_prev[..., None], dist_c[..., None], dmeta], -1)
            valid = act > 0
            order = np.argsort(~valid, axis=1, kind="stable")                  # 活跃天在前，保持时间顺序
            k = valid.sum(1)
            ad = np.take_along_axis(feat_ad, order[..., None], 1)
            # 右对齐：把前 k 个移到末尾
            shift = (np.arange(SEQ_DAYS)[None, :] - (SEQ_DAYS - k)[:, None])
            src = np.clip(shift, 0, SEQ_DAYS - 1)
            v_ad = shift >= 0
            ad = np.take_along_axis(ad, src[..., None], 1) * v_ad[..., None]
            writer.put("activeday", rows, ad, valid=v_ad,
                       names=BUCKET_FEATS + ["log_days_since_prev_active", "log_days_to_cutoff"] + META_FEATS)
            # ---- session：窗口内最后 128 个会话
            kc = sl * (10**9)
            e = np.searchsorted(skey, kc + C)                                  # 第一个 start >= C 的会话
            b_win = np.searchsorted(skey, kc + C - SEQ_DAYS * 86400)
            n_ses_7 = e - np.searchsorted(skey, kc + C - 7 * 86400)
            n_ses_28 = e - np.searchsorted(skey, kc + C - 28 * 86400)
            b = np.maximum(b_win, e - MAX_SESSIONS)
            gi = e[:, None] - MAX_SESSIONS + np.arange(MAX_SESSIONS)[None, :]
            v_s = gi >= b[:, None]
            gi = np.clip(gi, 0, nS - 1)
            g = {kk: vv[gi] for kk, vv in ses.items() if kk != "uli"}
            L_ = np.maximum(g["listen"], 1)
            has = g["listen"] > 0
            sh = g["start"] // 3600
            a_ = 2 * np.pi * (sh % 24) / 24
            d_ = 2 * np.pi * ((sh // 24) % 7) / 7
            with np.errstate(invalid="ignore", divide="ignore"):
                sx = np.stack([np.log1p(g["events"]), np.log1p(g["listen"]), np.log1p(g["listen_min"]),
                           np.where(has, g["full"] / L_, 0), np.where(has, g["skip"] / L_, 0),
                           np.where(has, g["organic"] / L_, 0), np.log1p(g["like"]), np.log1p(g["dislike"]),
                           np.log1p(g["other"]), np.log1p(g["distinct"]),
                           np.log1p((g["end"] - g["start"]) / 60), np.log1p(np.maximum(g["gap_prev"], 0)),
                           g["first"].astype(np.float64), np.log1p((C[:, None] - g["end"]) / 3600),
                           np.sin(a_), np.cos(a_), np.sin(d_), np.cos(d_)], -1)
            sx = np.where(v_s[..., None], np.nan_to_num(sx), 0.0)
            writer.put("session", rows, sx, valid=v_s, names=SESSION_FEATS)

            # ---- GBDT 用的事件级汇总 + 稀疏度统计
            h_last = hw[..., 8]
            any_h = h_last > 0
            last_h = np.where(any_h.any(1), W - 1 - np.argmax(any_h[:, ::-1], 1), W)
            se = g["end"]
            last_end_h = np.where(v_s.any(1), (C - np.where(v_s, se, 0).max(1)) / 3600, SEQ_DAYS * 24)
            in7 = v_s & (g["start"] >= C[:, None] - 7 * 86400)
            in28 = v_s & (g["start"] >= C[:, None] - 28 * 86400)
            dur = (g["end"] - g["start"]) / 60
            gp = np.where(v_s & ~g["first"], g["gap_prev"], np.nan)
            gp28 = np.where(in28, gp, np.nan)
            hod28 = hw[:, -28 * 24:, 0].reshape(n, 28, 24).sum(1)
            p = hod28 / np.maximum(hod28.sum(1, keepdims=True), 1)
            ent = -(p * np.log(np.where(p > 0, p, 1))).sum(1)
            lastv = np.where(v_s[:, -1], 1.0, np.nan)
            l7 = hw[:, -7 * 24:].sum(1)
            l28 = hw[:, -28 * 24:].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                ev = pd.DataFrame({
                    "row": rows,
                    "ev_hours_since_last_event": last_end_h,
                    "ev_sessions_7d": n_ses_7, "ev_sessions_28d": n_ses_28,
                    "ev_active_hours_7d": (hw[:, -7 * 24:, 8] > 0).sum(1),
                    "ev_active_hours_28d": (hw[:, -28 * 24:, 8] > 0).sum(1),
                    "ev_mean_session_min_28d": np.where(in28, dur, 0).sum(1) / np.maximum(in28.sum(1), 1),
                    "ev_mean_gap_h_28d": np.nanmean(gp28, 1),
                    "ev_max_gap_h_28d": np.nanmax(gp28, 1),
                    "ev_last_gap_h": gp[:, -1],
                    "ev_hod_entropy_28d": ent,
                    "ev_skip_ratio_7d": l7[:, 3] / np.maximum(l7[:, 0], 1),
                    "ev_skip_ratio_28d": l28[:, 3] / np.maximum(l28[:, 0], 1),
                    "ev_organic_ratio_7d": l7[:, 4] / np.maximum(l7[:, 0], 1),
                    "ev_last_session_listen": g["listen"][:, -1] * lastv,
                    "ev_last_session_skip_ratio": np.where(has[:, -1], g["skip"][:, -1] / L_[:, -1], np.nan),
                    "ev_last_session_min": dur[:, -1] * lastv,
                    "ev_listens_last_24h": hw[:, -24:, 0].sum(1),
                    "ev_listens_last_72h": hw[:, -72:, 0].sum(1),
                })
                gaps_all = np.where(v_s & ~g["first"], g["gap_prev"], np.nan)
            ev_rows.append(ev)
            st_rows.append(pd.DataFrame({
                "row": rows, "active_days": act.sum(1), "active_hours": any_h.sum(1),
                "events": hw[..., 8].sum(1), "listens": hw[..., 0].sum(1), "sessions": e - b_win,
                "sessions_capped": (e - b_win) > MAX_SESSIONS, "first_active_day_in_window": np.argmax(act > 0, 1),
                "hours_since_last_event": W - last_h, "median_session_gap_h": np.nanmedian(gaps_all, 1),
            }))
        del cube, ses
        log(f"  行组 {done}/{n_rg}：用户 {nU}，样本 {len(rows_all)}")
    writer.flush()
    pd.concat(ev_rows).sort_values("row").reset_index(drop=True).to_parquet(out / "event_feats.parquet", index=False)
    pd.concat(st_rows).sort_values("row").reset_index(drop=True).to_parquet(out / "sample_stats.parquet", index=False)
    log(f"完成 -> {out}")
