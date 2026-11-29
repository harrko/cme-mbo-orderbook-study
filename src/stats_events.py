"""Significance of the swing-level stop / reversal results, plus trigger-vs-follower absorption.
Per event (first break of a confirmed 1-min swing level, or a control new 5-min extreme away from levels):
stop qty and all same-side aggressive qty in [te, te+2 s], move 60 s later in the break direction (ticks),
reversal (60 s later back beyond the level by 2+ ticks). Permutation tests (event labels shuffled within day).
Writes out\\stats_events.json"""
import glob, json, os
import numpy as np
from analyze_mbo import rth_bounds, aggressor_orders, minute_bars, swing_levels, first_breaks, control_extremes, NS

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
rng = np.random.default_rng(7)
res = {}
for sym in ("ES", "NQ"):
    rows = []      # day_idx, is_swing, stop_q, aggr_q, move60, rev
    trig_age, fol_age = [], []
    for di, f in enumerate(sorted(glob.glob(os.path.join(OUTD, f"{sym}_*.npz")))):
        day = os.path.basename(f)[3:11]
        t0, t1 = rth_bounds(day)
        z = np.load(f)
        A = aggressor_orders(z, t0, t1)
        ts = A["ts"].astype(np.int64)
        same_prev = np.r_[False, ts[1:] == ts[:-1]]
        stop = same_prev & (A["known"] == 0) & ((A["maxid"] - A["id"]) > 0)
        tts = z["t_ts"].astype(np.int64); tpx = z["t_px"]
        hi, lo = minute_bars(tts, tpx, t0, t1)
        levels = swing_levels(hi, lo, t0)
        brk = first_breaks(levels, tts, tpx)
        ctl = control_extremes(tts, tpx, t0, t1, levels)
        for evs, flag in ((brk, 1), (ctl, 0)):
            for (te, kind, lev, j) in evs:
                if not (t0 <= te < t1 - 60 * NS):
                    continue
                sd = 0 if kind == 1 else 1
                w0, w1 = np.searchsorted(ts, [te, te + 2 * NS])
                msd = A["side"][w0:w1] == sd
                sq = int(A["qty"][w0:w1][msd & stop[w0:w1]].sum()); aq = int(A["qty"][w0:w1][msd].sum())
                j60 = min(np.searchsorted(tts, te + 60 * NS), len(tpx) - 1)
                mv = int(kind * (tpx[j60] - tpx[j]))
                rev = int((tpx[j60] < lev - 2) if kind == 1 else (tpx[j60] > lev + 2))
                rows.append((di, flag, sq, aq, mv, rev))
        # absorption: resting orders filled by trigger aggressors of stop events vs by the stops themselves
        inr = (ts >= t0) & (ts < t1)
        grp = np.cumsum(~same_prev) - 1
        has_stop = np.bincount(grp, weights=stop.astype(float)) > 0
        lead = (~same_prev) & has_stop[grp] & inr
        f_agg = z["f_agg"].astype(np.int64); fo = z["f_o"]; fts = z["f_ts"].astype(np.int64)
        ok = (fo >= 0) & (fts >= t0) & (fts < t1)
        age = (fts - z["o_tpx"].astype(np.int64)[np.maximum(fo, 0)]) / NS
        # match fills to (aggressor id, ts) pairs
        key_f = f_agg * 0 + fts  # fills of an aggressor share its event timestamp
        lead_keys = set(zip(A["id"][lead].tolist(), ts[lead].tolist()))
        stop_keys = set(zip(A["id"][stop & inr].tolist(), ts[stop & inr].tolist()))
        pairs = list(zip(f_agg[ok].tolist(), fts[ok].tolist()))
        ag = age[ok]
        is_lead = np.fromiter((p in lead_keys for p in pairs), bool, len(pairs))
        is_stop = np.fromiter((p in stop_keys for p in pairs), bool, len(pairs))
        trig_age.append(ag[is_lead]); fol_age.append(ag[is_stop])
        print(sym, day, flush=True)
    X = np.array(rows, float)
    sw, ct = X[:, 1] == 1, X[:, 1] == 0
    share = np.where(X[:, 3] > 0, X[:, 2] / np.maximum(X[:, 3], 1), np.nan)

    def stat(mask_sw):
        s_sw = np.nanmean(share[mask_sw]); s_ct = np.nanmean(share[~mask_sw])
        q_sw = X[mask_sw, 2].sum() / X[mask_sw, 3].sum(); q_ct = X[~mask_sw, 2].sum() / X[~mask_sw, 3].sum()
        return (s_sw - s_ct, q_sw - q_ct, np.mean(X[mask_sw, 5]) - np.mean(X[~mask_sw, 5]),
                np.mean(X[mask_sw, 4]) - np.mean(X[~mask_sw, 4]))
    obs = stat(sw)
    # permutation: shuffle swing/control labels within each day
    perm = np.zeros((2000, 4))
    days = X[:, 0].astype(int)
    for b in range(2000):
        lab = sw.copy()
        for d in np.unique(days):
            m = days == d
            lab[m] = rng.permutation(lab[m])
        perm[b] = stat(lab)
    p = [(np.sum(np.abs(perm[:, k]) >= abs(obs[k])) + 1) / (len(perm) + 1) for k in range(4)]
    # day-level consistency
    dd = []
    for d in np.unique(days):
        m = days == d
        if (m & sw).sum() and (m & ct).sum():
            a_ = X[m & sw, 2].sum() / max(X[m & sw, 3].sum(), 1); b_ = X[m & ct, 2].sum() / max(X[m & ct, 3].sum(), 1)
            dd.append(a_ > b_)
    ta = np.concatenate(trig_age); fa = np.concatenate(fol_age)
    res[sym] = {
        "events_swing": int(sw.sum()), "events_control": int(ct.sum()),
        "mean_event_stop_share_swing": float(np.nanmean(share[sw])), "mean_event_stop_share_control": float(np.nanmean(share[ct])),
        "pooled_stop_share_swing": float(X[sw, 2].sum() / X[sw, 3].sum()), "pooled_stop_share_control": float(X[ct, 2].sum() / X[ct, 3].sum()),
        "p_mean_share_diff": float(p[0]), "p_pooled_share_diff": float(p[1]),
        "reversal_swing": float(X[sw, 5].mean()), "reversal_control": float(X[ct, 5].mean()), "p_reversal_diff": float(p[2]),
        "move60_mean_swing": float(X[sw, 4].mean()), "move60_mean_control": float(X[ct, 4].mean()), "p_move60_diff": float(p[3]),
        "move60_med_swing": float(np.median(X[sw, 4])), "move60_med_control": float(np.median(X[ct, 4])),
        "days_swing_share_gt_control": int(np.sum(dd)), "days_compared": len(dd),
        "absorb_trigger_fills": len(ta), "absorb_trigger_age_med_s": float(np.median(ta)), "absorb_trigger_gt60": float(np.mean(ta > 60)),
        "absorb_stop_fills": len(fa), "absorb_stop_age_med_s": float(np.median(fa)), "absorb_stop_gt60": float(np.mean(fa > 60)),
    }
    print(json.dumps(res[sym], indent=1), flush=True)
json.dump(res, open(os.path.join(OUTD, "stats_events.json"), "w"), indent=1)
