r"""Large-order price episodes as a live MBO feed would show them (no look-ahead).
An episode starts whenever an order showing >= L contracts appears at a price: a new order, a price modify, or a size
increase to >= L (not caused by a fill). It ends at the order's next price change, cancel, or full fill.
Prices use the same base as replay.py, so the replay tables' per-second mid can be reused.
usage: python episodes.py <file.mbo.dbn.zst> <out.npz> <L>"""
import sys
import numpy as np
import numba as nb
import databento as db

NB = 160000


@nb.njit(cache=True)
def run(ts, oid, px, sz, act, side, flags, base, tick, L):
    n = len(ts)
    cap = 0
    for i in range(n):
        if (act[i] == 65 or act[i] == 77) and sz[i] >= L:
            cap += 1
    e_ts = np.zeros(cap, np.uint64); e_end = np.zeros(cap, np.uint64); e_px = np.zeros(cap, np.int64)
    e_sz = np.zeros(cap, np.int32); e_side = np.zeros(cap, np.int8); e_kind = np.zeros(cap, np.int8)   # 0 add 1 move 2 grow
    e_fill = np.zeros(cap, np.int32)
    ne = 0
    idx = dict(); idx[np.uint64(0)] = np.int64(-1)
    nmax = 0
    for i in range(n):
        if act[i] == 65:
            nmax += 1
    cur_sz = np.zeros(nmax, np.int64); cur_px = np.zeros(nmax, np.int64); o_side = np.zeros(nmax, np.int8)
    lastfill = np.zeros(nmax, np.uint64); ep = np.full(nmax, -1, np.int64)
    k = 0
    for i in range(n):
        a = act[i]
        if a == 65:
            p = (px[i] // tick) - base
            s = 0 if side[i] == 66 else 1
            idx[oid[i]] = k; cur_sz[k] = sz[i]; cur_px[k] = p; o_side[k] = s
            if sz[i] >= L and (flags[i] & 32) == 0:
                e_ts[ne] = ts[i]; e_px[ne] = p; e_sz[ne] = sz[i]; e_side[ne] = s; e_kind[ne] = 0; ep[k] = ne; ne += 1
            k += 1
        elif a == 70:
            j = idx[oid[i]] if oid[i] in idx else np.int64(-1)
            if j >= 0:
                lastfill[j] = ts[i]
                if ep[j] >= 0:
                    e_fill[ep[j]] += sz[i]
        elif a == 67 or a == 77:
            j = idx[oid[i]] if oid[i] in idx else np.int64(-1)
            if j < 0:
                continue
            fillrel = lastfill[j] == ts[i]
            if a == 67:
                if ep[j] >= 0:
                    e_end[ep[j]] = ts[i]; ep[j] = -1
                cur_sz[j] = 0
                continue
            p = (px[i] // tick) - base
            if not fillrel and p != cur_px[j]:
                if ep[j] >= 0:
                    e_end[ep[j]] = ts[i]; ep[j] = -1
                if sz[i] >= L:
                    e_ts[ne] = ts[i]; e_px[ne] = p; e_sz[ne] = sz[i]; e_side[ne] = o_side[j]; e_kind[ne] = 1; ep[j] = ne; ne += 1
            elif not fillrel and sz[i] > cur_sz[j] and sz[i] >= L and cur_sz[j] < L:
                if ep[j] >= 0:
                    e_end[ep[j]] = ts[i]
                e_ts[ne] = ts[i]; e_px[ne] = p; e_sz[ne] = sz[i]; e_side[ne] = o_side[j]; e_kind[ne] = 2; ep[j] = ne; ne += 1
            cur_sz[j] = sz[i]; cur_px[j] = p
    return e_ts[:ne], e_end[:ne], e_px[:ne], e_sz[:ne], e_side[:ne], e_kind[:ne], e_fill[:ne]


def main(src, out, L):
    a = db.DBNStore.from_file(src).to_ndarray()
    tick = 250_000_000
    good = a["price"] != 9223372036854775807
    pt = a["price"][good & (a["action"] == b"T")]
    mid = int(np.median(pt)) // tick if len(pt) else int(np.median(a["price"][good])) // tick
    base = mid - NB // 2
    r = run(a["ts_event"], a["order_id"], a["price"], a["size"].astype(np.int64), a["action"].view(np.uint8),
            a["side"].view(np.uint8), a["flags"], np.int64(base), np.int64(tick), np.int64(L))
    np.savez_compressed(out, e_ts=r[0], e_end=r[1], e_px=r[2], e_sz=r[3], e_side=r[4], e_kind=r[5], e_fill=r[6], base=base)
    print(f"{src[-30:]}: {len(r[0]):,} large-order episodes (add {int((r[5] == 0).sum()):,}, move {int((r[5] == 1).sum()):,}, "
          f"grow {int((r[5] == 2).sum()):,})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
