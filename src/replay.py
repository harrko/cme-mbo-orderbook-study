r"""Replay one Databento CME MBO day (with the 00:00 UTC snapshot) and write order / aggressor / fill tables.

usage: python replay.py <file.mbo.dbn.zst> <out.npz>

Encoding (checked on ESZ6 2026-11-11):
  A add, C cancel, M modify, F fill of a RESTING order (order_id = resting order, side = resting side),
  T trade (order_id = the AGGRESSOR's order id, side = aggressor side), R clear book, N none.
  F does not change the book by itself: the book change follows as C (fully filled) or M (partial) on the same
  order with the same ts_event. So a C/M with the same ts_event as an F on that order is a fill, not a cancel.
  Snapshot records (flag 32) carry each resting order's ORIGINAL ts_event, so ages are exact from the first day.
"""
import sys
import numpy as np
import numba as nb
import databento as db

NB = 160000  # price levels (ticks) kept in the book arrays


@nb.njit(cache=True)
def replay(ts, oid, px, sz, act, side, flags, base, tick, day0):
    n = len(ts)
    # per-second book snapshots for the UTC day (state just before the first record of each second)
    NSEC = 86400
    s_bb = np.full(NSEC, -1, np.int64); s_ba = np.full(NSEC, -1, np.int64)
    s_b5 = np.zeros(NSEC, np.int64); s_a5 = np.zeros(NSEC, np.int64)
    s_b20 = np.zeros(NSEC, np.int64); s_a20 = np.zeros(NSEC, np.int64)
    next_sec = 0
    # ---------------------------------------------------------------- order table (sized by #adds)
    nadd = 0
    for i in range(n):
        if act[i] == 65:
            nadd += 1
    o_id = np.zeros(nadd, np.uint64); o_side = np.zeros(nadd, np.int8); o_px = np.zeros(nadd, np.int64)
    o_size0 = np.zeros(nadd, np.int32); o_tadd = np.zeros(nadd, np.uint64); o_tend = np.zeros(nadd, np.uint64)
    o_end = np.zeros(nadd, np.int8)        # 0 open at end, 1 filled out, 2 cancelled (never filled), 3 part-filled then cancelled
    o_filled = np.zeros(nadd, np.int32); o_cur = np.zeros(nadd, np.int32); o_max = np.zeros(nadd, np.int32)
    o_nmod = np.zeros(nadd, np.int16); o_pxchg = np.zeros(nadd, np.int8)
    o_dist = np.zeros(nadd, np.int32)      # ticks behind own-side best at add (negative = improved the best)
    o_qahead = np.zeros(nadd, np.int32)    # contracts ahead at the same price at add
    o_snap = np.zeros(nadd, np.int8); o_lastfill = np.zeros(nadd, np.uint64); o_tfirstfill = np.zeros(nadd, np.uint64)
    o_curpx = np.zeros(nadd, np.int64)
    o_dend = np.full(nadd, 9999, np.int32)  # ticks behind own-side best when removed (lvl still includes it)
    o_tpx = np.zeros(nadd, np.uint64)       # time the order arrived at its current price (add or last price modify)
    o_dpx = np.zeros(nadd, np.int32)        # distance behind own-side best at that moment
    o_qpx = np.zeros(nadd, np.int32)        # contracts ahead at that price at that moment
    idx = dict()
    idx[np.uint64(0)] = np.int64(-1)
    # ---------------------------------------------------------------- book
    lvl = np.zeros((2, NB), np.int64)      # 0 bid, 1 ask
    best_b = -1; best_a = NB
    # ---------------------------------------------------------------- aggressor + fill rows
    nt = 0; nf = 0
    for i in range(n):
        if act[i] == 84:
            nt += 1
        elif act[i] == 70:
            nf += 1
    t_ts = np.zeros(nt, np.uint64); t_id = np.zeros(nt, np.uint64); t_side = np.zeros(nt, np.int8)
    t_px = np.zeros(nt, np.int64); t_sz = np.zeros(nt, np.int32); t_known = np.zeros(nt, np.int8)
    t_maxid = np.zeros(nt, np.uint64); t_bb = np.zeros(nt, np.int64); t_ba = np.zeros(nt, np.int64)
    f_ts = np.zeros(nf, np.uint64); f_o = np.zeros(nf, np.int64); f_agg = np.zeros(nf, np.uint64)
    f_px = np.zeros(nf, np.int64); f_sz = np.zeros(nf, np.int32)
    k = 0; it = 0; jf = 0
    cur_agg = np.uint64(0); maxid = np.uint64(0)
    nclear = 0
    for i in range(n):
        a = act[i]
        # snapshots: fill every second boundary passed before this record (live records only)
        if (flags[i] & 32) == 0 and ts[i] >= day0:
            sec_i = np.int64((ts[i] - day0) // np.uint64(1_000_000_000))
            while next_sec <= sec_i and next_sec < NSEC:
                s_bb[next_sec] = best_b; s_ba[next_sec] = best_a
                b5 = 0; a5 = 0; b20 = 0; a20 = 0
                for kk in range(20):
                    if best_b - kk >= 0:
                        v = lvl[0, best_b - kk]
                        b20 += v
                        if kk < 5:
                            b5 += v
                    if best_a + kk < NB:
                        v = lvl[1, best_a + kk]
                        a20 += v
                        if kk < 5:
                            a5 += v
                s_b5[next_sec] = b5; s_a5[next_sec] = a5; s_b20[next_sec] = b20; s_a20[next_sec] = a20
                next_sec += 1
        if a == 82:  # R clear
            nclear += 1
            lvl[:, :] = 0; best_b = -1; best_a = NB
            continue
        s = 0 if side[i] == 66 else 1
        if a == 65:  # A
            p = (px[i] // tick) - base
            if p < 0 or p >= NB:
                continue
            if oid[i] > maxid and (flags[i] & 32) == 0:
                maxid = oid[i]
            o_id[k] = oid[i]; o_side[k] = s; o_px[k] = p; o_curpx[k] = p; o_size0[k] = sz[i]; o_tadd[k] = ts[i]
            o_cur[k] = sz[i]; o_max[k] = sz[i]; o_snap[k] = 1 if (flags[i] & 32) else 0
            if s == 0:
                o_dist[k] = (best_b - p) if best_b >= 0 else 0
            else:
                o_dist[k] = (p - best_a) if best_a < NB else 0
            o_qahead[k] = lvl[s, p]
            o_tpx[k] = ts[i]; o_dpx[k] = o_dist[k]; o_qpx[k] = o_qahead[k]
            lvl[s, p] += sz[i]
            if s == 0 and p > best_b:
                best_b = p
            if s == 1 and p < best_a:
                best_a = p
            idx[oid[i]] = k
            k += 1
        elif a == 67 or a == 77:  # C / M
            j = idx[oid[i]] if oid[i] in idx else np.int64(-1)
            if j < 0:
                continue
            fillrel = o_lastfill[j] == ts[i]
            p = o_curpx[j]; s = o_side[j]
            lvl[s, p] -= o_cur[j]
            if a == 67:
                o_tend[j] = ts[i]
                if s == 0:
                    o_dend[j] = (best_b - p) if best_b >= 0 else 9999
                else:
                    o_dend[j] = (p - best_a) if best_a < NB else 9999
                if fillrel and o_filled[j] >= o_size0[j] + 0:
                    o_end[j] = 1
                elif fillrel:
                    o_end[j] = 1
                else:
                    o_end[j] = 3 if o_filled[j] > 0 else 2
                o_cur[j] = 0
            else:
                np_ = (px[i] // tick) - base
                if not fillrel:
                    o_nmod[j] += 1
                    if np_ != p:
                        o_pxchg[j] = 1
                        # repair best after leaving the old price, then measure position at the new price
                        if s == 0:
                            while best_b >= 0 and lvl[0, best_b] <= 0:
                                best_b -= 1
                            o_dpx[j] = (best_b - np_) if best_b >= 0 else 0
                        else:
                            while best_a < NB and lvl[1, best_a] <= 0:
                                best_a += 1
                            o_dpx[j] = (np_ - best_a) if best_a < NB else 0
                        o_tpx[j] = ts[i]; o_qpx[j] = lvl[s, np_]
                    elif sz[i] > o_cur[j]:
                        # size increase loses priority: back of the queue at the same price
                        o_tpx[j] = ts[i]; o_qpx[j] = lvl[s, np_]
                o_cur[j] = sz[i]; o_curpx[j] = np_
                if sz[i] > o_max[j]:
                    o_max[j] = sz[i]
                lvl[s, np_] += sz[i]
                if s == 0 and np_ > best_b:
                    best_b = np_
                if s == 1 and np_ < best_a:
                    best_a = np_
            # repair best prices if the level emptied
            if s == 0:
                while best_b >= 0 and lvl[0, best_b] <= 0:
                    best_b -= 1
            else:
                while best_a < NB and lvl[1, best_a] <= 0:
                    best_a += 1
        elif a == 70:  # F (resting order)
            j = idx[oid[i]] if oid[i] in idx else np.int64(-1)
            f_ts[jf] = ts[i]; f_o[jf] = j; f_agg[jf] = cur_agg; f_px[jf] = (px[i] // tick) - base; f_sz[jf] = sz[i]
            jf += 1
            if j >= 0:
                o_filled[j] += sz[i]
                if o_tfirstfill[j] == 0:
                    o_tfirstfill[j] = ts[i]
                o_lastfill[j] = ts[i]
        elif a == 84:  # T (aggressor)
            cur_agg = oid[i]
            t_ts[it] = ts[i]; t_id[it] = oid[i]; t_side[it] = 0 if side[i] == 66 else (1 if side[i] == 65 else 2)
            t_px[it] = (px[i] // tick) - base; t_sz[it] = sz[i]
            t_known[it] = 1 if oid[i] in idx else 0
            t_maxid[it] = maxid; t_bb[it] = best_b; t_ba[it] = best_a
            it += 1
    return (o_id[:k], o_side[:k], o_px[:k], o_size0[:k], o_tadd[:k], o_tend[:k], o_end[:k], o_filled[:k],
            o_max[:k], o_nmod[:k], o_pxchg[:k], o_dist[:k], o_qahead[:k], o_snap[:k], o_tfirstfill[:k], o_dend[:k], o_tpx[:k], o_dpx[:k], o_qpx[:k],
            t_ts[:it], t_id[:it], t_side[:it], t_px[:it], t_sz[:it], t_known[:it], t_maxid[:it], t_bb[:it], t_ba[:it],
            f_ts[:jf], f_o[:jf], f_agg[:jf], f_px[:jf], f_sz[:jf],
            o_curpx[:k], s_bb, s_ba, s_b5, s_a5, s_b20, s_a20, nclear)


def main(src, out):
    import datetime as dt
    a = db.DBNStore.from_file(src).to_ndarray()
    tick = 250_000_000  # 0.25 index points in 1e-9 units (ES and NQ)
    good = a["price"] != 9223372036854775807
    pt = a["price"][good & (a["action"] == b"T")]
    mid = int(np.median(pt)) // tick if len(pt) else int(np.median(a["price"][good])) // tick
    base = mid - NB // 2
    act = a["action"].view(np.uint8); side = a["side"].view(np.uint8)
    ymd = __import__("os").path.basename(src).split("-")[2][:8]
    day0 = int(dt.datetime.strptime(ymd, "%Y%m%d").replace(tzinfo=dt.timezone.utc).timestamp()) * 1_000_000_000
    r = replay(a["ts_event"], a["order_id"], a["price"], a["size"].astype(np.int64), act, side, a["flags"],
               np.int64(base), np.int64(tick), np.uint64(day0))
    names = ["o_id", "o_side", "o_px", "o_size0", "o_tadd", "o_tend", "o_end", "o_filled", "o_max", "o_nmod",
             "o_pxchg", "o_dist", "o_qahead", "o_snap", "o_tfirstfill", "o_dend", "o_tpx", "o_dpx", "o_qpx",
             "t_ts", "t_id", "t_side", "t_px", "t_sz", "t_known", "t_maxid", "t_bb", "t_ba",
             "f_ts", "f_o", "f_agg", "f_px", "f_sz",
             "o_curpx", "s_bb", "s_ba", "s_b5", "s_a5", "s_b20", "s_a20"]
    d = dict(zip(names, r[:-1]))
    d["base"] = base; d["tick"] = tick; d["nclear"] = r[-1]; d["nrec"] = len(a); d["day0"] = day0
    np.savez_compressed(out, **d)
    print(f"{src[-30:]}: {len(a):,} records, {len(d['o_id']):,} orders, {len(d['t_id']):,} trades, "
          f"{len(d['f_o']):,} fills, clears {r[-1]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
