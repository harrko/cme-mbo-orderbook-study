r"""Two questions on the MBO days (regular session):

1. At the first break of a swing level, how big is the elected-stop volume in the first B ticks beyond the level
   compared with the resting limit-order liquidity in the same band (competing passive orders), the band beyond it,
   and the band just inside the level (the support a large counter-trader could trade against instead)?
   Did a large passive order / iceberg absorb the stops, and did price reverse?  Same for control new 5-min extremes.
2. Attraction: does price reach the price of a large resting order (LRO) more often than a mirror level at the same
   distance on the other side of the mid? Same for unbroken swing levels (where stops cluster).
Writes out\stops_liquidity.json and out\sl_events_{sym}.npz
"""
import glob, json, os, sys
import numpy as np
from analyze_mbo import rth_bounds, aggressor_orders, minute_bars, swing_levels, first_breaks, control_extremes, NS
from large_orders import boot

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
P = {"ES": {"B": 5, "L": 50, "near": 10, "dmax": 20}, "NQ": {"B": 10, "L": 20, "near": 20, "dmax": 40}}
rng = np.random.default_rng(3)


def run(sym):
    C = P[sym]; B = C["B"]
    files = sorted(glob.glob(os.path.join(OUTD, f"{sym}_2026*.npz")))
    EV = []            # one row per level event
    AT = []            # attraction rows: (day, type 0=LRO 1=swing, dist, T, reach_target, reach_mirror)
    for di, f in enumerate(files):
        day = os.path.basename(f)[3:11]
        z = np.load(f)
        day0 = int(z["day0"]); t0, t1 = rth_bounds(day)
        tts = z["t_ts"].astype(np.int64); tpx = z["t_px"].astype(np.int64)
        A = aggressor_orders(z, t0, t1)
        ats = A["ts"].astype(np.int64)
        same_prev = np.r_[False, ats[1:] == ats[:-1]]
        stop = same_prev & (A["known"] == 0) & ((A["maxid"] - A["id"]) > 0)
        stop_ids = np.unique(A["id"][stop])
        # orders, sorted by final price per side
        side = z["o_side"]; cur = z["o_curpx"].astype(np.int64); otpx = z["o_tpx"].astype(np.int64)
        oend = z["o_end"]; tend = np.where(oend == 0, t1 + 3600 * NS, z["o_tend"].astype(np.int64))
        omax = z["o_max"].astype(np.int64); ofill = z["o_filled"]
        ice = ofill > omax
        srt = {s: np.flatnonzero(side == s) for s in (0, 1)}
        srt = {s: v[np.argsort(cur[v], kind="stable")] for s, v in srt.items()}
        spx = {s: cur[srt[s]] for s in (0, 1)}
        f_ts = z["f_ts"].astype(np.int64); f_o = z["f_o"]; f_sz = z["f_sz"].astype(np.int64); f_agg = z["f_agg"].astype(np.int64)
        f_px = z["f_px"].astype(np.int64)

        def resting(s, lo, hi, t):
            """displayed size still resting at time t in [lo, hi] on side s (displayed max minus fills so far)."""
            a, b = np.searchsorted(spx[s], lo), np.searchsorted(spx[s], hi, "right")
            cand = srt[s][a:b]
            cand = cand[(otpx[cand] <= t) & (tend[cand] > t)]
            if not len(cand):
                return 0, 0
            # fills of these orders before t
            m = np.isin(f_o, cand) & (f_ts < t)
            done = np.bincount(np.searchsorted(np.sort(cand), f_o[m]), weights=f_sz[m], minlength=len(cand)) if m.any() else np.zeros(len(cand))
            cs = np.sort(cand)
            rem = np.maximum(omax[cs] - done, 0)
            rem = np.where(ice[cs], np.minimum(omax[cs], rem + omax[cs]), rem)   # icebergs: at least the display
            return int(rem.sum()), int((omax[cs] >= C["L"]).sum())

        hi, lo = minute_bars(tts, tpx, t0, t1)
        levels = swing_levels(hi, lo, t0)
        brk = first_breaks(levels, tts, tpx)
        ctl = control_extremes(tts, tpx, t0, t1, levels)
        st_side = A["side"]; st_px0 = A["px0"]; st_q = A["qty"]
        for evs, is_swing in ((brk, 1), (ctl, 0)):
            for (te, kind, lev, j) in evs:
                if not (t0 <= te < t1 - 300 * NS):
                    continue
                lev = int(lev) if is_swing else int(tpx[j]) - kind      # control: the prior extreme = 1 tick inside
                tb = te - 1
                if kind == 1:      # break of a high: buy stops above; asks above compete; bids below = support
                    r_band, nl_band = resting(1, lev + 1, lev + B, tb)
                    r_far, _ = resting(1, lev + B + 1, lev + 2 * B, tb)
                    r_in, nl_in = resting(0, lev - B + 1, lev, tb)
                    ss, band = 0, (lev, lev + B)
                else:
                    r_band, nl_band = resting(0, lev - B, lev - 1, tb)
                    r_far, _ = resting(0, lev - 2 * B, lev - B - 1, tb)
                    r_in, nl_in = resting(1, lev, lev + B - 1, tb)
                    ss, band = 1, (lev - B, lev)
                w0, w1 = np.searchsorted(ats, te), np.searchsorted(ats, te + 60 * NS)
                sel = np.arange(w0, w1)
                sd = sel[st_side[sel] == ss]
                inb = sd[(st_px0[sd] >= band[0]) & (st_px0[sd] <= band[1])]
                stops_q = int(st_q[inb][stop[inb]].sum()); aggr_q = int(st_q[inb].sum())
                stops_beyond = int(st_q[sd][stop[sd]].sum())
                # who absorbed the aggressive volume in the band: large / iceberg resting orders on the other side
                a2, b2 = np.searchsorted(f_ts, te), np.searchsorted(f_ts, te + 60 * NS)
                fo = f_o[a2:b2]; fpx = f_px[a2:b2]; fsz = f_sz[a2:b2]; fag = f_agg[a2:b2]
                fo_ok = np.maximum(fo, 0)
                okb = (fo >= 0) & (fpx >= band[0]) & (fpx <= band[1]) & (side[fo_ok] == (1 if kind == 1 else 0))
                big_abs = okb & ((omax[fo_ok] >= C["L"]) | ice[fo_ok])
                stop_fill = okb & np.isin(fag, stop_ids)
                big_vol = int(fsz[big_abs].sum()); band_vol = int(fsz[okb].sum())
                stop_into_big = int(fsz[stop_fill & big_abs].sum())
                # outcome
                k60 = min(np.searchsorted(tts, te + 60 * NS), len(tpx) - 1); k300 = min(np.searchsorted(tts, te + 300 * NS), len(tpx) - 1)
                p0 = int(tpx[j]); p60 = int(tpx[k60]); p300 = int(tpx[k300])
                rev60 = int((p60 < lev - 2) if kind == 1 else (p60 > lev + 2))
                rev300 = int((p300 < lev - 2) if kind == 1 else (p300 > lev + 2))
                EV.append((di, is_swing, kind, stops_q, aggr_q, stops_beyond, r_band, r_far, r_in, nl_band, nl_in,
                           big_vol, band_vol, stop_into_big, rev60, rev300, kind * (p60 - p0), kind * (p300 - p0)))
        # ---------------- attraction
        s_bb = z["s_bb"].astype(np.int64); s_ba = z["s_ba"].astype(np.int64)
        sec_t = (tts - day0) // NS
        n = 86400
        smax = np.full(n, -1 << 40, np.int64); smin = np.full(n, 1 << 40, np.int64)
        np.maximum.at(smax, np.clip(sec_t, 0, n - 1), tpx); np.minimum.at(smin, np.clip(sec_t, 0, n - 1), tpx)

        def reach(sec, target, up, T):
            seg = slice(sec + 1, min(sec + 1 + T, n))
            return bool(smax[seg].max() >= target) if up else bool(smin[seg].min() <= target)

        # (a) LROs at arrival
        lro = np.flatnonzero((omax >= C["L"]) & (otpx >= t0) & (otpx < t1 - 600 * NS) & (z["o_dpx"] <= C["near"])
                             & ((tend - otpx) >= NS))
        for jj in lro:
            sec = int((otpx[jj] - day0) // NS)
            mid2 = s_bb[sec] + s_ba[sec]                       # 2 x mid, in ticks
            p2 = 2 * cur[jj]
            d2 = abs(p2 - mid2)
            if d2 == 0:
                continue
            up = p2 > mid2
            mir2 = mid2 - (p2 - mid2)
            for T in (60, 300):
                tgt = -(-p2 // 2) if up else p2 // 2
                mir = mir2 // 2 if up else -(-mir2 // 2)
                AT.append((di, 0, d2 / 2.0, T, reach(sec, cur[jj], up, T), reach(sec, mir if up else mir, not up, T)))
        # (b) unbroken swing levels: at confirmation and every 120 s while unbroken (up to 30 min)
        bmap = {(int(b[2]), int(b[1])): int(b[0]) for b in brk}
        for lev, tc, kind in levels:
            tb_ = bmap.get((int(lev), int(kind)), 1 << 62)
            for k in range(16):
                t = tc + k * 120 * NS
                if t >= min(tb_, t1 - 600 * NS):
                    break
                sec = int((t - day0) // NS)
                mid2 = s_bb[sec] + s_ba[sec]
                tgt = int(lev) + int(kind)                  # stops trigger one tick beyond the level
                d2 = abs(2 * tgt - mid2)
                if d2 == 0 or d2 / 2 > C["dmax"]:
                    continue
                up = 2 * tgt > mid2
                mir2 = mid2 - (2 * tgt - mid2)
                mir = mir2 // 2 if up else -(-mir2 // 2)    # round the mirror outward (never closer than the target)
                for T in (60, 300):
                    AT.append((di, 1, d2 / 2.0, T, reach(sec, tgt, up, T), reach(sec, int(mir), not up, T)))
        print(f"  {sym} {day}: events {len(brk)}+{len(ctl)}  LRO {len(lro)}", flush=True)
    E = np.array(EV, float); Aa = np.array(AT, float)
    R = {"band_ticks": B, "days": len(files)}
    for lab, m in (("swing", E[:, 1] == 1), ("control", E[:, 1] == 0)):
        X = E[m]
        r = {"events": int(len(X)), "stops_in_band_med": float(np.median(X[:, 3])), "stops_in_band_mean": float(X[:, 3].mean()),
             "aggr_in_band_med": float(np.median(X[:, 4])), "stop_share_of_band_aggr": float(X[:, 3].sum() / max(X[:, 4].sum(), 1)),
             "resting_in_band_med": float(np.median(X[:, 6])), "resting_far_band_med": float(np.median(X[:, 7])),
             "resting_inside_med": float(np.median(X[:, 8])),
             "share_stops_gt_resting_in_band": float(np.mean(X[:, 3] > X[:, 6])),
             "share_stops_gt_resting_inside": float(np.mean(X[:, 3] > X[:, 8])),
             "share_band_thinner_than_far_band": float(np.mean(X[:, 6] < X[:, 7])),
             "stops_to_resting_band_ratio_med": float(np.median(X[:, 3] / np.maximum(X[:, 6], 1))),
             "large_resting_in_band_share": float(np.mean(X[:, 9] > 0)),
             "large_or_iceberg_share_of_band_fills": float(X[:, 11].sum() / max(X[:, 12].sum(), 1)),
             "stop_fills_into_large_or_iceberg_share": float(X[:, 13].sum() / max(X[:, 3].sum(), 1)),
             "reversal_60s": float(X[:, 14].mean()), "reversal_300s": float(X[:, 15].mean()),
             "move60_mean": float(X[:, 16].mean()), "move300_mean": float(X[:, 17].mean())}
        # the sweep-for-liquidity pattern: stops exceed the support inside the level AND a large passive order absorbed
        pat = (X[:, 3] > X[:, 8]) & (X[:, 11] > 0)
        r["pattern_share"] = float(np.mean(pat))
        r["reversal_300s_pattern"] = float(X[pat, 15].mean()) if pat.any() else None
        r["reversal_300s_no_pattern"] = float(X[~pat, 15].mean()) if (~pat).any() else None
        r["move300_pattern"] = boot(X[pat, 17], X[pat, 0]) if pat.sum() >= 5 else None
        r["move300_no_pattern"] = boot(X[~pat, 17], X[~pat, 0]) if (~pat).sum() >= 5 else None
        # reversal by tercile of stops / resting-inside
        ratio = X[:, 3] / np.maximum(X[:, 8], 1)
        q = np.quantile(ratio, [1 / 3, 2 / 3]) if len(X) > 9 else [0, 0]
        r["reversal_300s_by_stop_ratio_tercile"] = [float(X[ratio <= q[0], 15].mean()),
                                                     float(X[(ratio > q[0]) & (ratio <= q[1]), 15].mean()),
                                                     float(X[ratio > q[1], 15].mean())]
        r["reversal_300s_if_large_absorber"] = float(X[X[:, 11] > 0, 15].mean()) if (X[:, 11] > 0).any() else None
        r["reversal_300s_if_no_large_absorber"] = float(X[X[:, 11] == 0, 15].mean()) if (X[:, 11] == 0).any() else None
        R[lab] = r
    att = {}
    for typ, nm in ((0, "large_resting_order"), (1, "swing_level")):
        for T in (60, 300):
            m = (Aa[:, 1] == typ) & (Aa[:, 3] == T)
            X = Aa[m]
            row = {"n": int(len(X)), "reach_target": float(X[:, 4].mean()), "reach_mirror": float(X[:, 5].mean()),
                   "dist_med": float(np.median(X[:, 2])), "diff": boot(X[:, 4] - X[:, 5], X[:, 0])}
            for lo_, hi_ in ((0, 2), (2, 5), (5, 10), (10, 40)):
                mm = (X[:, 2] > lo_) & (X[:, 2] <= hi_)
                if mm.sum() >= 30:
                    row[f"d{lo_}-{hi_}"] = {"n": int(mm.sum()), "target": float(X[mm, 4].mean()), "mirror": float(X[mm, 5].mean())}
            att[f"{nm}_T{T}"] = row
    R["attraction"] = att
    np.savez_compressed(os.path.join(OUTD, f"sl_events_{sym}.npz"), events=E, attraction=Aa)
    return R


if __name__ == "__main__":
    syms = sys.argv[1:] or ["ES", "NQ"]
    p = os.path.join(OUTD, "stops_liquidity.json")
    res = json.load(open(p)) if os.path.exists(p) else {}
    for s in syms:
        res[s] = run(s)
        json.dump(res, open(p, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:8000])
