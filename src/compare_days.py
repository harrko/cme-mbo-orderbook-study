"""Same-day comparison: true MBO vs the Sierra-based numbers for ES 2026-11-05 and NQ 2026-11-24 (RTH)."""
import json, os
import numpy as np
from analyze_mbo import rth_bounds, med, share, NS

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for sym, day in (("ES", "20261105"), ("NQ", "20261124")):
    z = np.load(os.path.join(HERE, "out", f"{sym}_{day}.npz"))
    t0, t1 = rth_bounds(day)
    tadd = z["o_tadd"].astype(np.int64); tend = z["o_tend"].astype(np.int64); end = z["o_end"]
    size0 = z["o_size0"]; dend = z["o_dend"]; dist = z["o_dpx"]; filled_q = z["o_filled"]; tpx_ = z["o_tpx"].astype(np.int64)
    rem = (end > 0) & (tend >= t0) & (tend < t1)
    ain = rem & (tpx_ >= t0)
    life = (tend - tpx_) / NS
    F = end == 1; C = end >= 2
    nt = rem & (dend >= 0) & (dend <= 2)
    big = ain & (size0 >= 20)
    big_near = big & (dist <= 10)
    # trades / volume in RTH
    tts = z["t_ts"].astype(np.int64); tm = (tts >= t0) & (tts < t1)
    d = {
        "rth_trade_records": int(tm.sum()), "rth_volume": int(z["t_sz"][tm].sum()),
        "removals_cancel_share": share(C[rem]), "near_touch_cancel_share": share(C[nt]),
        "near_touch_removals": int(nt.sum()),
        "large20_tracked": int(big.sum()), "large20_any_fill": int((big & (filled_q > 0)).sum()),
        "large20_fully_filled": int((big & F).sum()),
        "large20_life_med_s": med(life[big]), "large20_dist_med": med(dist[big]), "large20_size_med": med(size0[big]),
        "large20_within10_n": int(big_near.sum()), "large20_within10_any_fill": int((big_near & (filled_q > 0)).sum()),
        "large20_within10_life_med_s": med(life[big_near]),
        "ages": {
            "fill_1lot_med_s": med(life[ain & F & (size0 == 1)]),
            "fill_1lot_within1s": share(life[ain & F & (size0 == 1)] < 1),
            "fill_20p_med_s": med(life[ain & F & (size0 >= 20)]), "fill_20p_gt60": share(life[ain & F & (size0 >= 20)] > 60),
            "fill_20p_n": int((ain & F & (size0 >= 20)).sum()),
            "canc_1lot_med_s": med(life[ain & C & (size0 == 1)]),
            "canc_5_19_med_s": med(life[ain & C & (size0 >= 5) & (size0 < 20)]),
            "canc_5_19_gt60": share(life[ain & C & (size0 >= 5) & (size0 < 20)] > 60),
            "canc_20p_med_s": med(life[ain & C & (size0 >= 20)]), "canc_20p_gt60": share(life[ain & C & (size0 >= 20)] > 60),
        },
        # how often the Sierra fill rule (a trade at that price within 1 ms) would misread true removals
    }
    # Sierra rule check on single-lot near-touch removals: trade at same price within +-1 ms of removal
    tpx = z["t_px"]; oside = z["o_side"]; opx = z["o_px"]
    idx = np.flatnonzero(nt)
    rng = np.random.default_rng(0)
    idx = rng.choice(idx, min(len(idx), 400000), replace=False)
    o = np.argsort(tts)
    tts_s, tpx_s = tts[o], tpx[o]
    lo = np.searchsorted(tts_s, tend[idx] - 1_000_000); hi = np.searchsorted(tts_s, tend[idx] + 1_000_000, "right")
    # current price of the order at removal is not stored; use the add price (price changes are rare: see modified share)
    trade_at = np.zeros(len(idx), bool)
    for k in range(len(idx)):
        if hi[k] > lo[k]:
            trade_at[k] = np.any(tpx_s[lo[k]:hi[k]] == opx[idx[k]])
    truth_fill = F[idx]
    d["sierra_rule"] = {"sample": len(idx),
                        "true_fills_called_fill": share(trade_at[truth_fill]),
                        "true_cancels_called_fill": share(trade_at[~truth_fill]),
                        "called_fill_that_were_fills": share(truth_fill[trade_at]),
                        "implied_cancel_share_by_rule": share(~trade_at)}
    out[f"{sym}_{day}"] = d
json.dump(out, open(os.path.join(HERE, "out", "compare_days.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
