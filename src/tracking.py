r"""How large orders move around, and where icebergs sit (MBO, regular session).

Large orders (displayed >= L) move in two ways:
  * modify (same order ID): add price vs final price -> moved toward / away from the market
  * hop: the order is cancelled and an order of the SAME size appears on the same side at another price within 50 ms
    (many platforms move an order by cancel + new). Chains of hops follow one participant's order around the book.
For hops: direction (toward / away from the market), distance, chain length, and the price move after the hop
(signed in the direction the order defends: bid -> up).
Icebergs (filled > most ever displayed, filled >= LICE): distance from the best when they start, position vs the
day's running high/low, round-number prices, time of day, size, and what price does after they finish.
Writes out\tracking.json
"""
import glob, json, os, sys
import numpy as np
from analyze_mbo import rth_bounds, NS
from large_orders import boot, fwd, first_passage

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
P = {"ES": {"L": 50, "LICE": 25, "k": 4, "round": (4, 20, 40)}, "NQ": {"L": 20, "LICE": 10, "k": 8, "round": (4, 40, 200)}}
HOP_MS = 50


def run(sym):
    C = P[sym]
    files = sorted(glob.glob(os.path.join(OUTD, f"{sym}_2026*.npz")))
    HOPS, MODS, ICE, ICE_EV = [], [], [], {"day": [], "fwd": [], "fp": []}
    HOP_EV = {"toward": {"day": [], "fwd": [], "fp": []}, "away": {"day": [], "fwd": [], "fp": []}}
    for di, f in enumerate(files):
        day = os.path.basename(f)[3:11]
        z = np.load(f)
        day0 = int(z["day0"]); t0, t1 = rth_bounds(day)
        side = z["o_side"]; px = z["o_px"].astype(np.int64); cur = z["o_curpx"].astype(np.int64)
        tadd = z["o_tadd"].astype(np.int64); tpx = z["o_tpx"].astype(np.int64); tend = z["o_tend"].astype(np.int64)
        oend = z["o_end"]; omax = z["o_max"].astype(np.int64); size0 = z["o_size0"].astype(np.int64)
        filled = z["o_filled"].astype(np.int64); dpx = z["o_dpx"]; nmod = z["o_nmod"]; snap = z["o_snap"]
        bb = z["s_bb"].astype(float); ba = z["s_ba"].astype(float)
        ok = (z["s_bb"] >= 0) & (z["s_ba"] < 160000) & (z["s_ba"] > z["s_bb"])
        mid = np.where(ok, (bb + ba) / 2, np.nan); ix = np.where(ok, np.arange(len(mid)), 0); np.maximum.accumulate(ix, out=ix); mid = mid[ix]
        # ---------------- modifies of large orders (same ID)
        big = (omax >= C["L"]) & (tadd >= t0) & (tadd < t1) & (snap == 0)
        mv = big & (px != cur)
        for j in np.flatnonzero(mv):
            d = 1 if side[j] == 0 else -1
            toward = (cur[j] - px[j]) * d > 0
            MODS.append((di, int(side[j]), bool(toward), int(abs(cur[j] - px[j])), int(nmod[j]), int(oend[j]), int(filled[j] > 0)))
        # ---------------- hops: large cancels followed by a same-size order on the same side within 50 ms
        canc = np.flatnonzero((omax >= C["L"]) & (oend >= 2) & (tend >= t0) & (tend < t1))
        for s in (0, 1):
            new = np.flatnonzero((side == s) & (snap == 0) & (tadd >= t0 - NS) & (tadd < t1 + NS))
            new = new[np.argsort(tadd[new], kind="stable")]
            nt = tadd[new]
            cs = canc[side[canc] == s]
            for j in cs:
                rem = omax[j] - filled[j] if filled[j] < omax[j] else omax[j]
                a, b = np.searchsorted(nt, tend[j]), np.searchsorted(nt, tend[j] + HOP_MS * 1_000_000, "right")
                cand = new[a:b]
                cand = cand[(size0[cand] == rem) | (size0[cand] == omax[j])]
                cand = cand[px[cand] != cur[j]]
                if not len(cand):
                    continue
                k = cand[0]
                d = 1 if s == 0 else -1
                toward = (px[k] - cur[j]) * d > 0
                lag_ms = (tadd[k] - tend[j]) / 1e6
                # chain: does the new order itself hop again?
                HOPS.append((di, s, bool(toward), int(abs(px[k] - cur[j])), lag_ms, int(omax[j]), j, k,
                             int(oend[k]), int(filled[k] > 0)))
                sec = int((tadd[k] - day0) // NS)
                ev = HOP_EV["toward" if toward else "away"]
                ev["day"].append(di); ev["fwd"].append(fwd(mid, np.array([sec]), np.array([float(d)]))[0])
                ev["fp"].append(first_passage(mid, np.array([sec + 1]), np.array([float(d)]), float(C["k"]), 900)[0])
        # ---------------- icebergs: where are they?
        ice = np.flatnonzero((filled > omax) & (filled >= C["LICE"]) & (tpx >= t0) & (tpx < t1 - 60 * NS) & (oend > 0) & (tend < t1))
        tts = z["t_ts"].astype(np.int64); tp = z["t_px"].astype(np.int64)
        m = (tts >= t0) & (tts < t1)
        run_hi = np.maximum.accumulate(np.where(m, tp, -(1 << 40))); run_lo = np.minimum.accumulate(np.where(m, tp, 1 << 40))
        absb = int(z["base"])
        for j in ice:
            k = max(np.searchsorted(tts, tpx[j]) - 1, 0)
            hi_, lo_ = run_hi[k], run_lo[k]
            p = cur[j]
            d_ext = (hi_ - p) if side[j] == 1 else (p - lo_)      # asks measured from the day's high, bids from the low
            absp = p + absb
            r = tuple(int(absp % q == 0) for q in C["round"])
            tod = (tpx[j] - t0) / 3.6e12                           # hours since the open
            ICE.append((di, int(side[j]), int(dpx[j]), int(d_ext), *r, tod, int(filled[j]), int(omax[j]), (tend[j] - tpx[j]) / NS,
                        int(oend[j])))
            sec = int((tend[j] - day0) // NS); dd = 1.0 if side[j] == 0 else -1.0
            ICE_EV["day"].append(di); ICE_EV["fwd"].append(fwd(mid, np.array([sec]), np.array([dd]))[0])
            ICE_EV["fp"].append(first_passage(mid, np.array([sec + 1]), np.array([dd]), float(C["k"]), 900)[0])
        print(f"  {sym} {day}: large moved {int(mv.sum())}  hops {sum(1 for h in HOPS if h[0] == di)}  icebergs {len(ice)}", flush=True)
    R = {"days": len(files)}
    M = np.array(MODS, float) if MODS else np.zeros((0, 7))
    nbig_days = len(files)
    R["modifies"] = {"n": int(len(M)), "per_day": float(len(M) / nbig_days), "toward_market": float(M[:, 2].mean()) if len(M) else None,
                     "ticks_moved_med": float(np.median(M[:, 3])) if len(M) else None,
                     "filled_if_toward": float(M[M[:, 2] > 0, 6].mean()) if (M[:, 2] > 0).any() else None,
                     "filled_if_away": float(M[M[:, 2] == 0, 6].mean()) if (M[:, 2] == 0).any() else None}
    H = np.array([h[:6] + h[8:] for h in HOPS], float) if HOPS else np.zeros((0, 8))
    if len(H):
        # chains: a hop whose new order is itself the cancelled order of a later hop
        olds = {h[6] for h in HOPS}; chain_starts = [h for h in HOPS if h[6] not in {x[7] for x in HOPS}]
        nxt = {h[6]: h[7] for h in HOPS}
        lens = []
        for h in chain_starts:
            n = 1; o = h[7]
            while o in nxt and n < 200:
                o = nxt[o]; n += 1
            lens.append(n)
        lens = np.array(lens)
        total_canc = None
        R["hops"] = {"n": int(len(H)), "per_day": float(len(H) / nbig_days), "toward_market": float(H[:, 2].mean()),
                     "ticks_med": float(np.median(H[:, 3])), "ticks_p90": float(np.percentile(H[:, 3], 90)),
                     "lag_ms_med": float(np.median(H[:, 4])), "size_med": float(np.median(H[:, 5])),
                     "chains": int(len(lens)), "chain_len_med": float(np.median(lens)), "chain_len_p90": float(np.percentile(lens, 90)),
                     "chain_len_max": int(lens.max()), "chains_3plus_share": float(np.mean(lens >= 3)),
                     "new_order_filled_share": float(H[:, 7].mean())}
        for lab in ("toward", "away"):
            E = HOP_EV[lab]
            if E["day"]:
                F = np.array(E["fwd"]); Dd = np.array(E["day"]); FP = np.array(E["fp"])
                R["hops"][f"after_{lab}"] = {"n": int(len(Dd)), "fwd60": boot(F[:, 1], Dd), "fwd300": boot(F[:, 2], Dd),
                                             "fp_up_first": boot((FP == 1).astype(float), Dd),
                                             "fp_down_first": boot((FP == -1).astype(float), Dd)}
    I = np.array(ICE, float) if ICE else np.zeros((0, 12))
    if len(I):
        F = np.array(ICE_EV["fwd"]); Dd = np.array(ICE_EV["day"]); FP = np.array(ICE_EV["fp"])
        tod_bins = np.histogram(I[:, 7], bins=[0, 0.5, 1, 2, 3, 4, 5, 6, 6.5])[0]
        R["icebergs"] = {"n": int(len(I)), "per_day": float(len(I) / nbig_days),
                         "at_best_share": float(np.mean(I[:, 2] == 0)), "improved_best_share": float(np.mean(I[:, 2] < 0)),
                         "behind_best_share": float(np.mean(I[:, 2] > 0)), "dist_from_best_p90": float(np.percentile(I[:, 2], 90)),
                         "within_2_ticks_of_day_extreme": float(np.mean(I[:, 3] <= 2)),
                         "within_8_ticks_of_day_extreme": float(np.mean(I[:, 3] <= 8)),
                         "dist_from_day_extreme_med": float(np.median(I[:, 3])),
                         "whole_point_share": float(I[:, 4].mean()), "round_mid_share": float(I[:, 5].mean()),
                         "round_big_share": float(I[:, 6].mean()),
                         "expected_whole_point_share": 1 / C["round"][0], "expected_round_mid_share": 1 / C["round"][1],
                         "expected_round_big_share": 1 / C["round"][2],
                         "time_of_day_hist_hours": {"bins": [0, 0.5, 1, 2, 3, 4, 5, 6, 6.5], "counts": tod_bins.tolist()},
                         "total_med": float(np.median(I[:, 8])), "display_med": float(np.median(I[:, 9])),
                         "life_med_s": float(np.median(I[:, 10])), "fully_filled": float(np.mean(I[:, 11] == 1)),
                         "after_finish_fwd60": boot(F[:, 1], Dd), "after_finish_fwd300": boot(F[:, 2], Dd),
                         "after_finish_fp_up": boot((FP == 1).astype(float), Dd), "after_finish_fp_down": boot((FP == -1).astype(float), Dd)}
        # does location matter for what happens after? icebergs near the day's extreme vs elsewhere
        nearx = I[:, 3] <= 8
        for lab, mm in (("near_day_extreme", nearx), ("elsewhere", ~nearx)):
            R["icebergs"][f"after_{lab}"] = {"n": int(mm.sum()), "fwd300": boot(F[mm, 2], Dd[mm]),
                                             "fp_up_first": boot((FP[mm] == 1).astype(float), Dd[mm]),
                                             "fp_down_first": boot((FP[mm] == -1).astype(float), Dd[mm])}
    return R


if __name__ == "__main__":
    sym = sys.argv[1]
    R = run(sym)
    json.dump(R, open(os.path.join(OUTD, f"tracking_{sym}.json"), "w"), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float)[:5000])
