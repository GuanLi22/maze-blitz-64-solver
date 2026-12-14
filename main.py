#!/usr/bin/env python3
"""64-Maze Blitz v76: rooms bit-first pair gate 15% when sampled>=11% (20% sparse); bench b 0.993-0.997x vs v75 four seeds. v75: sparse pair~0 rooms bit gate (walls 4-8%, sampled 4-7%, trans>=8%, row_max<=12%); bench q2 0.990-0.996x vs v73 four fresh seeds. v73: large lattice astar gate chunk lower bound 28%->24% (braid.4120 capture); bench 0.988-1.000x vs v72 four fresh seeds, mean 0.9943. v72: rooms bidir branch bit-first threshold pairs>=20% walls (was 15%); bench 0.991-0.999x vs v71 four fresh seeds. v71: rooms bidir branch pair>=15% tries bit cap200 first (fallback bidir); bench 0.994-1.001x vs v70 fresh, mean 0.9977. v70: braid gate astar budget x16 when n<=8100 + bit cap200 fallback; bench 0.9925/0.9977x vs v69 fresh. v69: braid astar gate in _struct (chunk 24-36%, pair 16-28%, rows 8-24%); bench 0.994-0.996x vs v68 fresh, braid.490 0.955x. v68: rooms gate n>=8100 sampled>=7% bidir only n>=10000 else bit; bench 0.9955-0.9993x vs v67 fresh seeds. v67: large rooms-like (n>=10000, sampled>=12%, chunk 4-22%, cwmax>=3/8 walls) bidir when chunk>=8% and pair>=10% else bit; bench 0.988-1.000x vs v64 fresh seeds, rooms_bsp8120 0.74-0.96x. v63: narrow-width (c<=32) low-density bit gate in
_small/_large (90x30/120x20 bit 0.50-0.73x) + rooms low-density
rescue (sampled<=7%, chunk 4-16%, cwmax ratio>=1.25) in
_struct/_struct_small; bench totals 0.981-0.991x fresh seeds vs v61,
open-square regression capped ~1.12-1.29x. v61: rooms trans rescue (_struct rooms gates allow
cwmax fail when walls 2-16% and sampled-row transitions <=1.4x
sampled walls; open/rand scatter ~1.9x) on v60.
v48: small-maze (900<=n<3600) structured
bit dispatch (rooms/floors/braid/tunnels/diag chunk pair+density
gates, cap 64 for pair<=25%); subset bench total 0.477x vs v47,
open/pillars chunk tax ~1.1x accepted. v47: structured dispatch to bit BFS for braided
mazes (alternating row density, chunk density 32-44%, pair ratio
<=32%, tightened bit cap so perfect mazes abort cheaply) and
rooms/doors mazes (low sampled density, chunk '##' pair ratio
18-40%, large h0), in a lazily compiled unit; measured total
0.858x vs v46 over braided/rooms/open/random/regression families.
v46: clustered-wall (cave) mazes at n>8100 also go
bit-parallel, gated by sampled-row '##' pairs per wall >=37%
(cave .40-.47 vs random/stripes/barrier <=.35); A* on caves has a
heavy tail (med 0.8ms, p90 5.0ms at 120) bit BFS caps at ~1ms.
v44: bit-parallel dispatch widened to mid-density
mazes (sampled density >=13-15% for n<=8100, row/col uniformity
floor 6% instead of 14%; large n>8100 unchanged) - forced-branch
timing showed bit BFS beats A* from p~0.15 at 30-60 size and
p~0.20 at 61-90, while stripes/comb/perfect stay guard-blocked.
v40: v39 bit-parallel bidirectional BFS with a
single meeting AND per layer (visited masks vs/ve tracked,
hit disambiguated against the frontier only when it fires).
v39: bit-parallel bidirectional BFS for dense random mazes,
dispatched by sampled density, size and row/column uniformity
with a layer-cap abort to the v38 paths. v38: corridor jump in the
bidirectional chain walk: when a straight corridor runs at least
12 cells, C-level scans walk it to the next decision cell in one
go (serpentine/spiral corridors) instead of per-cell steps.
Dispatch and branch code sits in strings compiled lazily on first
use (compile time counts in the CPU score), so a process only
compiles the paths its mazes take."""
import os


_ASTAR_SRC = '''
def _solve_astar(g, s, e, w, scale=1):
    WALL = 35
    er, ec = divmod(e, w)
    gs = [-1] * len(g)
    gs[s] = 0
    sr, sc = divmod(s, w)
    h0 = abs(sr - er) + abs(sc - ec)
    f = h0
    cur = [(s, sr, sc, 0)]
    ahead = []
    cur_ap = cur.append
    ahead_ap = ahead.append
    # Bounded-A* abort (v16): structured detours / pocket-unreachable
    # mazes make the Manhattan heuristic expand most of the grid while
    # bidirectional BFS stays contained (measured astar/bidir 1.7-2.0x
    # barrier/comb/spiral, 18-36x pocket-unreachable). At bucket start,
    # if f has risen >32 past h0 and expansions so far plus this bucket
    # exceed n//60, or one bucket alone exceeds n//6 (huge flat-f
    # frontier, e.g. exploring a whole component to prove -1), give up
    # and let the caller fall back to bidir. Random connected mazes
    # (ans-h0 <= ~10) essentially never trigger; check cost is one
    # len/add/compare per bucket.
    budget = len(g) // 60 * scale
    big_bucket = len(g) // 6
    done = 0
    while cur or ahead:
        if len(cur) > big_bucket or (
                f - h0 > 32 and done + len(cur) > budget):
            return None
        done += len(cur)
        while cur:
            u, ux, uy, g_u = cur.pop()
            if gs[u] != g_u:
                continue
            if u == e:
                return g_u
            ng = g_u + 1
            # Push lands in cur iff the move is toward E (nh = h - 1,
            # nf = f); away moves land in ahead (nf = f + 2).
            v = u - w
            if (gs[v] < 0 or gs[v] > ng) and g[v] != WALL:
                gs[v] = ng
                (cur_ap if ux > er else ahead_ap)((v, ux - 1, uy, ng))
            v = u + w
            if (gs[v] < 0 or gs[v] > ng) and g[v] != WALL:
                gs[v] = ng
                (cur_ap if ux < er else ahead_ap)((v, ux + 1, uy, ng))
            v = u - 1
            if (gs[v] < 0 or gs[v] > ng) and g[v] != WALL:
                gs[v] = ng
                (cur_ap if uy > ec else ahead_ap)((v, ux, uy - 1, ng))
            v = u + 1
            if (gs[v] < 0 or gs[v] > ng) and g[v] != WALL:
                gs[v] = ng
                (cur_ap if uy < ec else ahead_ap)((v, ux, uy + 1, ng))
        f += 2
        cur, ahead = ahead, []
        cur_ap = cur.append
        ahead_ap = ahead.append
    return -1
'''

_BIDIR_SRC = '''
_WALL_TABLE = bytes(1 if i == 35 else 0 for i in range(256))


def _chain(ds, de, g, u, w, d):
    # Corridor walk (v17, v18 skip-prev): u sole frontier cell at
    # distance d, no meeting yet. First step checks all 4 neighbours
    # (arrival direction unknown); after that the cell we came from
    # is visited (ds!=0, check always fails) so only the other 3 are
    # tested, unrolled per direction. Breaks to normal layer
    # expansion on branching, dead end, or meeting cell.
    # first step: full 4-neighbour check
    cand = -1
    v = u - w
    if ds[v] == 0:
        cand = v
    v = u + w
    if ds[v] == 0:
        if cand >= 0:
            return u, d
        cand = v
    v = u - 1
    if ds[v] == 0:
        if cand >= 0:
            return u, d
        cand = v
    v = u + 1
    if ds[v] == 0:
        if cand >= 0:
            return u, d
        cand = v
    if cand < 0 or de[cand]:
        return u, d
    delta = cand - u
    d += 1
    ds[cand] = d + 1
    u = cand
    jdelta = 0
    while True:
        if delta != jdelta:
            # New travel direction: if the corridor runs straight
            # for a while, walk it to the next decision cell with
            # C-level scans (_jump, lazily compiled) instead of
            # per-cell steps. One attempt per direction per call.
            jdelta = delta
            # Only when the next 12 cells straight ahead are all
            # free (cheap single-cell pre-check, then one C-level
            # scan; a segment crossing a row edge contains the
            # padding wall and fails).
            idx = u + 12 * delta
            if 0 <= idx < len(g) and ds[idx] == 0:
                if delta == 1:
                    seg = g[u + 1:u + 13]
                elif delta == -1:
                    seg = g[u - 12:u]
                elif delta == w:
                    seg = g[u + w:u + 13 * w:w]
                elif u >= 13 * w:
                    seg = g[u - 12 * w:u:w]
                else:
                    seg = b''
                if len(seg) == 12 and 35 not in seg:
                    res = _get('_jump', _JUMP_SRC)(ds, de, g, u, w, d, delta)
                    if res is not None:
                        return res
        cand = -1
        if delta == 1:  # moving right: check right/up/down
            v = u + 1
            if ds[v] == 0:
                cand = v
            v = u - w
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
            v = u + w
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
        elif delta == -1:  # moving left
            v = u - 1
            if ds[v] == 0:
                cand = v
            v = u - w
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
            v = u + w
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
        elif delta == w:  # moving down
            v = u + w
            if ds[v] == 0:
                cand = v
            v = u - 1
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
            v = u + 1
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
        else:  # moving up, delta == -w
            v = u - w
            if ds[v] == 0:
                cand = v
            v = u - 1
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
            v = u + 1
            if ds[v] == 0:
                if cand >= 0:
                    return u, d
                cand = v
        if cand < 0 or de[cand]:
            return u, d
        delta = cand - u
        d += 1
        ds[cand] = d + 1
        u = cand


def _solve_bidir(g, s, e, w):
    # v33: sides swapped so the expanding side is always ds/fs;
    # expansion sequence identical to v32 (smaller frontier first,
    # ties to the S side), half the code to compile per process.
    ds = list(g.translate(_WALL_TABLE))
    de = ds.copy()
    ds[s] = 1
    de[e] = 1
    fs = [s]
    fe = [e]
    ns = ne = 1
    d_s = d_e = 0
    best = -1
    while ns and ne:
        if ne < ns:
            ds, de = de, ds
            fs, fe = fe, fs
            ns, ne = ne, ns
            d_s, d_e = d_e, d_s
        if best < 0 and ns == 1:
            u, d_s = _chain(ds, de, g, fs[0], w, d_s)
            fs = [u]
        d_s += 1
        d_s1 = d_s + 1
        nxt = []
        ap = nxt.append
        for u in fs:
            v = u - w
            if ds[v] == 0:
                ds[v] = d_s1
                dv = de[v]
                if dv and (best < 0 or d_s + dv - 1 < best):
                    best = d_s + dv - 1
                ap(v)
            v = u + w
            if ds[v] == 0:
                ds[v] = d_s1
                dv = de[v]
                if dv and (best < 0 or d_s + dv - 1 < best):
                    best = d_s + dv - 1
                ap(v)
            v = u - 1
            if ds[v] == 0:
                ds[v] = d_s1
                dv = de[v]
                if dv and (best < 0 or d_s + dv - 1 < best):
                    best = d_s + dv - 1
                ap(v)
            v = u + 1
            if ds[v] == 0:
                ds[v] = d_s1
                dv = de[v]
                if dv and (best < 0 or d_s + dv - 1 < best):
                    best = d_s + dv - 1
                ap(v)
        fs = nxt
        ns = len(nxt)
        if best >= 0 and d_s + d_e >= best:
            return best
    return -1
'''

_PLAIN_SRC = '''
def _chain_pp_cap(own,other,g,u,w,d,cap):
    cand=-1
    v=u-w
    if own[v]==255 and g[v]!=35: cand=v
    v=u+w
    if own[v]==255 and g[v]!=35:
        if cand>=0: return u,d,False
        cand=v
    v=u-1
    if own[v]==255 and g[v]!=35:
        if cand>=0: return u,d,False
        cand=v
    v=u+1
    if own[v]==255 and g[v]!=35:
        if cand>=0: return u,d,False
        cand=v
    if cand<0 or other[cand]!=255: return u,d,False
    delta=cand-u; d+=1; own[cand]=d; u=cand; steps=1
    while True:
        if steps>=cap: return u,d,True
        cand=-1
        if delta==1: nbrs=(u+1,u-w,u+w)
        elif delta==-1: nbrs=(u-1,u-w,u+w)
        elif delta==w: nbrs=(u+w,u-1,u+1)
        else: nbrs=(u-w,u-1,u+1)
        for v in nbrs:
            if own[v]==255 and g[v]!=35:
                if cand>=0: return u,d,False
                cand=v
        if cand<0 or other[cand]!=255: return u,d,False
        delta=cand-u; d+=1; own[cand]=d; u=cand; steps+=1

def _solve_bidir_plain_abort(g,s,e,w,budget):
    # distances stored directly; sentinel 255. Safe while d<255:
    # insertions<=budget+frontier and d<=insertions; caller keeps
    # budget<=200. Extra guard: abort if layer would reach 250.
    # v33: swap sides like _solve_bidir, same expansion sequence.
    ds=bytearray(b'\\xff')*len(g); de=bytearray(b'\\xff')*len(g)
    ds[s]=0; de[e]=0
    fs=[s]; fe=[e]; ns=1; ne=1; d_s=0; d_e=0; best=-1; inserted=2
    while ns and ne:
        if inserted>budget or d_s>=250 or d_e>=250: return None
        if ne<ns:
            ds,de=de,ds; fs,fe=fe,fs; ns,ne=ne,ns; d_s,d_e=d_e,d_s
        if best<0 and ns==1:
            u,nd,capped=_chain_pp_cap(ds,de,g,fs[0],w,d_s,budget-inserted)
            inserted+=nd-d_s; d_s=nd; fs=[u]
            if capped: return None
        d_s+=1; nxt=[]; ap=nxt.append
        for u in fs:
            v=u-w
            if ds[v]==255 and g[v]!=35:
                ds[v]=d_s; dv=de[v]
                if dv!=255 and (best<0 or d_s+dv<best): best=d_s+dv
                ap(v)
            v=u+w
            if ds[v]==255 and g[v]!=35:
                ds[v]=d_s; dv=de[v]
                if dv!=255 and (best<0 or d_s+dv<best): best=d_s+dv
                ap(v)
            v=u-1
            if ds[v]==255 and g[v]!=35:
                ds[v]=d_s; dv=de[v]
                if dv!=255 and (best<0 or d_s+dv<best): best=d_s+dv
                ap(v)
            v=u+1
            if ds[v]==255 and g[v]!=35:
                ds[v]=d_s; dv=de[v]
                if dv!=255 and (best<0 or d_s+dv<best): best=d_s+dv
                ap(v)
        fs=nxt; ns=len(nxt); inserted+=ns
        if best>=0 and d_s+d_e>=best: return best
    return -1
'''

_JUMP_SRC = '''
def _jump(ds, de, g, u, w, d, delta):
    # Walk straight from u (distance d, sole frontier, no meeting
    # yet) to the next decision cell: the first cell with a side
    # opening, or the last cell before the forward wall. Mark ds
    # along the run with one slice assign and return (cell, dist);
    # _chain returns it for normal layer expansion, exactly where
    # per-cell walking would stop. Return None (fall back to
    # per-cell steps) if there is no forward cell or the run
    # crosses visited/meeting cells (max check), so meeting
    # detection in layer expansion is preserved.
    # u itself may be a decision cell (its side neighbours were
    # not checked when the walk turned onto it): fall back so
    # the per-cell walk handles the branch/turn at u.
    if delta == 1 or delta == -1:
        if ds[u - w] == 0 or ds[u + w] == 0:
            return None
    elif ds[u - 1] == 0 or ds[u + 1] == 0:
        return None
    if delta == 1:
        end = u - u % w + w - 1
        wp = g.find(35, u + 1, end)
        kmax = (wp if wp >= 0 else end) - u - 1
        if kmax < 1:
            return None
        k = kmax
        for off in (-w, w):
            seg = g[u + 1 + off:u + 1 + off + kmax].translate(_WALL_TABLE)
            pos = seg.find(0)
            if pos >= 0 and pos + 1 < k:
                k = pos + 1
        if max(ds[u + 1:u + 1 + k]) or max(de[u + 1:u + 1 + k]):
            return None
        ds[u + 1:u + 1 + k] = range(d + 2, d + k + 2)
        return u + k, d + k
    if delta == -1:
        start = u - u % w
        wp = g.rfind(35, start, u)
        kmax = u - (wp if wp >= 0 else start) - 1
        if kmax < 1:
            return None
        k = kmax
        for off in (-w, w):
            seg = g[u - kmax + off:u + off].translate(_WALL_TABLE)
            pos = seg.rfind(0)
            if pos >= 0 and kmax - pos < k:
                k = kmax - pos
        if max(ds[u - k:u]) or max(de[u - k:u]):
            return None
        ds[u - k:u] = range(d + k + 1, d + 1, -1)
        return u - k, d + k
    if delta == w:
        wp = g[u + w::w].find(35)
        kmax = wp if wp >= 0 else len(g) // w
        if kmax < 1:
            return None
        k = kmax
        for off in (-1, 1):
            seg = g[u + w + off::w][:kmax].translate(_WALL_TABLE)
            pos = seg.find(0)
            if pos >= 0 and pos + 1 < k:
                k = pos + 1
        if (max(ds[u + w:u + w * (k + 1):w])
                or max(de[u + w:u + w * (k + 1):w])):
            return None
        ds[u + w:u + w * (k + 1):w] = range(d + 2, d + k + 2)
        return u + w * k, d + k
    wp = g[u - w::-w].find(35)
    kmax = wp if wp >= 0 else len(g) // w
    if kmax < 1:
        return None
    k = kmax
    for off in (-1, 1):
        seg = g[u - w + off::-w][:kmax].translate(_WALL_TABLE)
        pos = seg.find(0)
        if pos >= 0 and pos + 1 < k:
            k = pos + 1
    if (max(ds[u - w:u - w * (k + 1):-w])
            or max(de[u - w:u - w * (k + 1):-w])):
        return None
    ds[u - w:u - w * (k + 1):-w] = range(d + 2, d + k + 2)
    return u - w * k, d + k
'''


_BIT_SRC = """
_TAB01 = bytes(48 if i == 35 else 49 for i in range(256))


def _solve_bit(g, s, e, w, h0, x=200):
    n = len(g)
    free = int(g.translate(_TAB01), 2)
    fs = 1 << (n - 1 - s)
    fe = 1 << (n - 1 - e)
    avs = free ^ fs
    ave = free ^ fe
    vs = fs
    ve = fe
    ds = de = 0
    cap = h0 + x
    while fs and fe:
        nf = ((fs << 1) | (fs >> 1) | (fs << w) | (fs >> w)) & avs
        ds += 1
        hit = nf & ve
        if hit:
            return ds + de if hit & fe else ds + de - 1
        avs ^= nf
        vs |= nf
        fs = nf
        if not fs:
            break
        nf = ((fe << 1) | (fe >> 1) | (fe << w) | (fe >> w)) & ave
        de += 1
        hit = nf & vs
        if hit:
            return ds + de if hit & fs else ds + de - 1
        ave ^= nf
        ve |= nf
        fe = nf
        if ds + de > cap:
            return None
    return -1
"""


_STRUCT_SRC = """
def _trans(flat, r, c):
    t = 0
    for k in (1, 3, 5, 7, 9, 11):
        a = (k * r // 13) * c
        t += flat.count(b'.#', a, a + c) + flat.count(b'#.', a, a + c)
    return t
def _struct(flat, g, s, e, w, r, c, sampled, row_min, row_max, h0):
    n = r * c
    pairs = walls = cwmax = 0
    for q in (0, n // 4, n // 2, 3 * n // 4):
        seg = flat[q:q + 256]
        pairs += seg.count(b'##')
        cw = seg.count(35)
        walls += cw
        if cw > cwmax:
            cwmax = cw
    if row_max * 100 >= 56 * c and row_min * 100 <= 28 * c:
        if 32 * 2048 <= walls * 100 <= 44 * 2048 and pairs * 100 <= 32 * walls:
            return _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0, 64)
        if pairs * 100 >= 40 * walls and walls * 100 <= 40 * 1024:
            return _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0, 800)
        if (walls * 100 <= 16 * 1024 and (walls * 100 >= 4 * 1024
                and cwmax * 8 >= 3 * walls
                or walls * 100 >= 2 * 1024 and _trans(flat, r, c) * 5 <= 7 * sampled)):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        return None
    if sampled * 100 <= 20 * 6 * c and h0 * 2 >= r + c and walls:
        if (n >= 8100 and pairs * 100 <= 2 * walls
                and 4 * 1024 <= walls * 100 <= 8 * 1024
                and row_max * 100 <= 12 * c
                and 4 * 6 * c <= sampled * 100 <= 7 * 6 * c
                and _trans(flat, r, c) * 100 >= 8 * 6 * c):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if n >= 8100 and 4 * 1024 <= walls * 100 <= 22 * 1024 and cwmax * 8 >= 3 * walls and sampled * 100 >= 7 * 6 * c:
            if n >= 10000 and walls * 100 >= 8 * 1024 and pairs * 100 >= 10 * walls:
                if pairs * 100 >= (20 if sampled * 100 < 11 * 6 * c else 15) * walls:
                    ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0, 200)
                    if ans is not None:
                        return ans
                return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if (pairs * 100 <= 2 * walls and sampled * 100 >= 9 * 6 * c
                and row_min * 100 >= 6 * c and row_max * 100 <= 20 * c):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if (24 * 1024 <= walls * 100 <= 36 * 1024
                and 16 * walls <= pairs * 100 <= 28 * walls
                and row_max * 100 <= 24 * c and row_min * 100 >= 8 * c):
            ans = _get('_solve_astar', _ASTAR_SRC)(
                g, s, e, w, 16 if n <= 8100 else 1)
            if ans is not None:
                return ans
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0, 200)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if walls * 100 <= 22 * 2048 and 18 * walls <= pairs * 100 <= 55 * walls:
            cap = 800 if pairs * 100 >= 40 * walls and row_min == 0 else 200
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0, cap)
            if ans is not None or cap == 800:
                return ans
            return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if (walls * 100 <= 16 * 1024 and (walls * 100 >= 4 * 1024
                and cwmax * 8 >= 3 * walls
                or walls * 100 >= 2 * 1024 and _trans(flat, r, c) * 5 <= 7 * sampled)
                or c <= 20 or r <= 20 and pairs * 100 >= 25 * walls):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if (sampled * 100 <= 7 * 6 * c and cwmax * 16 >= 5 * walls
                and 4 * 1024 <= walls * 100 <= 16 * 1024):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
    return None

"""

_STRUCT_SMALL_SRC = """
def _struct_small(flat, g, s, e, w, r, c, h0):
    n = r * c
    pairs = walls = tot = cwmax = 0
    for q in (0, n // 4, n // 2, 3 * n // 4):
        seg = flat[q:q + 256]
        pairs += seg.count(b'##')
        cw = seg.count(35)
        walls += cw
        tot += len(seg)
        if cw > cwmax:
            cwmax = cw
    if not walls:
        return None
    if walls * 100 <= 22 * tot:
        if (12 * walls <= pairs * 100 <= 55 * walls
                or pairs * 100 <= 55 * walls and 4 * tot <= walls * 100 <= 16 * tot
                and cwmax * 8 >= 3 * walls
                or (c <= 20 or r <= 20 and pairs * 100 >= 25 * walls) and walls * 100 <= 10 * tot
                or 3 * tot <= walls * 100 <= 8 * tot and pairs * 100 <= 5 * walls and cwmax * 16 >= 4 * walls):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            return ans if ans is not None else _get(
                '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if pairs * 100 <= 2 * walls and walls * 100 >= 10 * tot:
            row_min = c
            row_max = 0
            for k in (1, 3, 5, 7, 9, 11):
                row = k * r // 13
                cnt = flat.count(35, row * c, (row + 1) * c)
                if cnt > row_max:
                    row_max = cnt
                if cnt < row_min:
                    row_min = cnt
            if row_min * 100 >= 6 * c and row_max * 100 <= 20 * c:
                ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
                return ans if ans is not None else _get(
                    '_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        return None
    if walls * 100 <= 47 * tot and 18 * walls <= pairs * 100 <= 40 * walls:
        return _get('_solve_bit', _BIT_SRC)(
            g, s, e, w, h0, 200)
    if pairs * 100 >= 40 * walls and walls * 100 <= 55 * tot:
        return _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
    return None
"""

_LARGE_SRC = '''
def _pairs(f,r,c):
    a=(5*r//13)*c
    return f.count(b'##',a,a+c)*100>=37*f.count(35,a,a+c)
def _large(flat, g, s, e, w, r, c, n, sr, er, h0):
    # Sampled density (v27): full flat.count is ~75us cold/maze;
    # 6 rows at k*r//13 cost ~7us and decide unless near the 0.34
    # crossover, where exact count runs. Misdispatch near crossover
    # is cheap (branches tie there); abort protects structured A*.
    sampled = 0
    row_max = 0
    row_min = c
    for k in (1, 3, 5, 7, 9, 11):
        row = k * r // 13
        cnt = flat.count(35, row * c, (row + 1) * c)
        sampled += cnt
        if cnt > row_max:
            row_max = cnt
        if cnt < row_min:
            row_min = cnt
    # Bit-parallel bidir (v39) for dense random mazes: sampled
    # density in band (lower bound rises with n, where the int
    # layer cost grows), uniform sampled rows and columns
    # (structured stripes/rooms/braid have near-empty or near-full
    # rows/cols and a narrow frontier bit BFS handles badly).
    if n > 8100 and sampled * 100 >= 32 * 6 * c and row_max * 100 <= 82 * c:
        pairs = walls2 = 0
        cwmin = 256
        for q in (0, n // 4, n // 2, 3 * n // 4):
            seg = flat[q:q + 256]
            pairs += seg.count(b'##')
            cw = seg.count(35)
            walls2 += cw
            if cw < cwmin:
                cwmin = cw
        if ((24 * 1024 <= walls2 * 100 <= 35 * 1024 and 44 * c <= row_max * 100 <= 68 * c
                or walls2 * 100 >= 45 * 1024 and cwmin * 100 >= 46 * 256)
                and 17 * walls2 <= pairs * 100 <= 28 * walls2):
            ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
            if ans is not None:
                return ans
            return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        if (36 * 1024 < walls2 * 100 <= 44 * 1024 and row_max * 100 >= 50 * c
                and 17 * walls2 <= pairs * 100 <= 28 * walls2):
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            if ans is not None:
                return ans
    if (3600 <= n <= 8100 and 20 * 6 * c <= sampled * 100 <= 32 * 6 * c
            and row_max * 100 <= 40 * c):
        pairs = walls2 = cwmax = 0
        cwmin = 256
        for q in (0, n // 4, n // 2, 3 * n // 4):
            seg = flat[q:q + 256]
            pairs += seg.count(b'##')
            cw = seg.count(35)
            walls2 += cw
            if cw < cwmin:
                cwmin = cw
            if cw > cwmax:
                cwmax = cw
        if (walls2 * 100 >= 46 * 1024 and cwmax * 100 >= 55 * 256
                and 17 * walls2 <= pairs * 100 <= 28 * walls2):
            if cwmin * 100 >= 41 * 256:
                ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
                if ans is not None:
                    return ans
            return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
    if c <= 32 and sampled * 100 <= 16 * 6 * c:
        ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
        if ans is not None:
            return ans
    lo = 23 if n <= 3600 else 15 if n <= 8100 else 30
    hi = 48 if n <= 3600 else 42 if n <= 8100 else 38
    if (lo * 6 * c <= sampled * 100 <= hi * 6 * c
            and row_min * 100 >= (6 if n <= 8100 else 14) * c and row_max * 100 <= 52 * c):
        ok = True
        for j in (c // 5, 2 * c // 5, 3 * c // 5, 4 * c // 5):
            cc = flat[j::c].count(35)
            if cc * 100 < (6 if n <= 8100 else 14) * r or cc * 100 > 52 * r:
                ok = False
                break
        if ok:
            ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
            if ans is not None:
                return ans
    if (n > 8100 and 22 * 6 * c <= sampled * 100 <= 36 * 6 * c
            and row_max * 100 <= 52 * c and row_min * 100 >= 6 * c):
        pairs = walls2 = 0
        for k in (5, 7):
            row = flat[(k * r // 13) * c:(k * r // 13 + 1) * c]
            pairs += row.count(b'##')
            walls2 += row.count(35)
        if pairs * 100 >= 37 * walls2:
            ok = True
            for j in (c // 5, 2 * c // 5, 3 * c // 5, 4 * c // 5):
                cc = flat[j::c].count(35)
                if cc * 100 < 6 * r or cc * 100 > 52 * r:
                    ok = False
                    break
            if ok:
                ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
                if ans is not None:
                    return ans
    if ((row_max * 100 >= 56 * c and row_min * 100 <= 28 * c)
            or (sampled * 100 <= 20 * 6 * c and h0 * 2 >= r + c)):
        ans = _get('_struct', _STRUCT_SRC)(
            flat, g, s, e, w, r, c, sampled, row_min, row_max, h0)
        if ans is not None:
            return ans
    if (sampled * 100 >= 40 * 6 * c and row_max * 5 <= 4 * c
            and (row_min * 100 >= 26 * c or _pairs(flat, r, c))):
        # Very dense, uniform rows: random subcritical maze,
        # components tiny, ds/de construction dominates. Plain
        # bytearray bidir with a small expansion budget; structured
        # long-corridor mazes abort to normal bidir.
        # row_min guard (v57): structured dense mazes (perfect/
        # braid/bintree, sampled rows alternate ~23%/~77%) always
        # abort plain (~40us/maze at 120) before bidir; dense
        # random rows are uniform (row_min >= ~39% at p.45).
        ans = _get('_solve_bidir_plain_abort', _PLAIN_SRC)(g, s, e, w, n // 192)
        if ans is not None:
            return ans
        return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
    if sampled * 100 <= 32 * 6 * c:
        dense = False
    elif sampled * 100 >= 36 * 6 * c:
        dense = True
    else:
        dense = flat.count(35) * 100 > 34 * n
    if not dense:
        ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
        if ans is not None:
            return ans
        return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
    r0, r1 = (sr, er) if sr <= er else (er, sr)
    if (r1 - r0 + 1) * 2 <= r:
        # Walls concentrated outside the S-E row band: sampled
        # band density (4 rows) clearly low -> A* despite whole
        # density > 0.34. Abort protects a misleading sample.
        h = r1 - r0
        sampled = (flat.count(35, r0 * c, (r0 + 1) * c) +
                   flat.count(35, (r0 + h // 3) * c,
                              (r0 + h // 3 + 1) * c) +
                   flat.count(35, (r0 + 2 * h // 3) * c,
                              (r0 + 2 * h // 3 + 1) * c) +
                   flat.count(35, r1 * c, (r1 + 1) * c))
        if sampled * 100 <= 25 * 4 * c:
            ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
            if ans is not None:
                return ans
    return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
'''

_SMALL_SRC = '''
def _pairs(f,r,c):
    a=(5*r//13)*c
    return f.count(b'##',a,a+c)*100>=37*f.count(35,a,a+c)
def _small(flat, g, s, e, w, r, c, n, h0):
    # 900<=n<3600: flat[::11] stride sample, direct threshold 0.30
    # (small-maze crossover measured ~0.30, v32).
    smp = flat[::11]
    sampled = smp.count(35)
    m = len(smp)
    if (h0 * 2 >= r + c and 4 * m <= sampled * 100 <= 20 * m
            or 28 * m <= sampled * 100 <= 52 * m):
        ans = _get('_struct_small', _STRUCT_SMALL_SRC)(flat, g, s, e, w, r, c, h0)
        if ans is not None:
            return ans
    if c <= 32 and sampled * 100 <= 16 * m:
        ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
        if ans is not None:
            return ans
    if 13 * m <= sampled * 100 <= 48 * m:
        # Bit-parallel bidir (v39), same uniformity guard as _large.
        row_min = c
        row_max = 0
        for k in (1, 3, 5, 7, 9, 11):
            row = k * r // 13
            cnt = flat.count(35, row * c, (row + 1) * c)
            if cnt > row_max:
                row_max = cnt
            if cnt < row_min:
                row_min = cnt
        if row_min * 100 >= 6 * c and row_max * 100 <= 52 * c:
            ok = True
            for j in (c // 5, 2 * c // 5, 3 * c // 5, 4 * c // 5):
                cc = flat[j::c].count(35)
                if cc * 100 < 6 * r or cc * 100 > 52 * r:
                    ok = False
                    break
            if ok:
                ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
                if ans is not None:
                    return ans
    if sampled * 100 <= 30 * m:
        dense = False
    else:
        # random dense -> bidir/plain wins; structured (stripes/
        # rooms/barrier) -> A* wins and bidir has no abort.
        # A near-empty sampled row/col betrays structure; random
        # p>=0.3 rows/cols essentially never dip to <=10% walls.
        dense = True
        row_max = 0
        row_min = c
        for k in (1, 3, 5, 7, 9, 11):
            row = k * r // 13
            cnt = flat.count(35, row * c, (row + 1) * c)
            if cnt > row_max:
                row_max = cnt
            if cnt < row_min:
                row_min = cnt
        if row_min * 10 <= c and row_max * 20 < 19 * c:
            dense = False
        if dense and row_max * 20 < 19 * c:
            for j in (c // 5, 2 * c // 5, 3 * c // 5, 4 * c // 5):
                if flat[j::c].count(35) * 10 <= r:
                    dense = False
                    break
        if dense and n >= 2400 and sampled * 100 >= 40 * m and row_max * 5 <= 4 * c and (row_min * 100 >= 26 * c or _pairs(flat, r, c)):
            ans = _get('_solve_bidir_plain_abort', _PLAIN_SRC)(g, s, e, w, n // 192)
            if ans is not None:
                return ans
            return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
    if not dense:
        ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
        if ans is not None:
            return ans
    return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
'''


_TINY_EXT_SRC = '''
def _tiny_ext(flat, g, s, e, w, r, c, n, h0, dens):
    walls = dens // 100
    pairs = flat.count(b'##')
    if dens < 10 * n:
        ok = (pairs * 100 >= 18 * walls or (pairs == 0 and dens >= 6 * n)
              or r <= 8 or c <= 8)
    else:
        ok = pairs * 100 >= 38 * walls
    if ok:
        return _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
    return None
'''


def _get(name, src):
    f = globals().get(name)
    if f is None:
        exec(src, globals())
        f = globals()[name]
    return f


def solve_one(grid, r, c):
    flat = b''.join(grid)
    s_raw = flat.find(b'S')
    e_raw = flat.find(b'E')
    sr, sc = divmod(s_raw, c)
    er, ec = divmod(e_raw, c)
    # O(1) surrounded pre-check on flat indices (35 = '#'): S or E
    # with no in-bounds non-wall neighbour can never connect -> -1.
    # A neighbour holding the other endpoint is not a wall, so
    # adjacent S/E still proceeds and returns 1.
    if ((sr == 0 or flat[s_raw - c] == 35) and
            (sr == r - 1 or flat[s_raw + c] == 35) and
            (sc == 0 or flat[s_raw - 1] == 35) and
            (sc == c - 1 or flat[s_raw + 1] == 35)):
        return -1
    if ((er == 0 or flat[e_raw - c] == 35) and
            (er == r - 1 or flat[e_raw + c] == 35) and
            (ec == 0 or flat[e_raw - 1] == 35) and
            (ec == c - 1 or flat[e_raw + 1] == 35)):
        return -1
    if abs(sr - er) + abs(sc - ec) == 1:
        return 1
    w = c + 2
    top = b'#' * w
    # Padded grid in one C-level join: #row1# + #row2# = #row1##row2#.
    g = top + b'#' + b'##'.join(grid) + b'#' + top
    s = (sr + 1) * w + sc + 1
    e = (er + 1) * w + ec + 1
    n = r * c
    h0 = abs(sr - er) + abs(sc - ec)
    if n >= 3600:
        # Close S/E on a large maze: A* finishes in a small region
        # while bidir pays O(n) ds/de construction; abort protects
        # detours. Checked before any density sampling.
        if h0 <= 32:
            ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
            if ans is not None:  # None = bounded-A* abort
                return ans
            return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
        return _get('_large', _LARGE_SRC)(flat, g, s, e, w, r, c, n, sr, er, h0)
    if n >= 900:
        return _get('_small', _SMALL_SRC)(flat, g, s, e, w, r, c, n, h0)
    dens = flat.count(35) * 100
    if 10 * n <= dens <= 48 * n:
        ans = _get('_solve_bit', _BIT_SRC)(g, s, e, w, h0)
        if ans is not None:
            return ans
    if (dens < 10 * n and h0 * 2 >= r + c
            and (dens >= 4 * n or r <= 8 or c <= 8)
            or 48 * n < dens <= 62 * n and h0 * 4 <= r + c):
        ans = _get('_tiny_ext', _TINY_EXT_SRC)(
            flat, g, s, e, w, r, c, n, h0, dens)
        if ans is not None:
            return ans
    if dens > 34 * n:
        return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)
    ans = _get('_solve_astar', _ASTAR_SRC)(g, s, e, w)
    if ans is not None:
        return ans
    return _get('_solve_bidir', _BIDIR_SRC)(g, s, e, w)


def main():
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    inp = os.listdir(input_dir)[0]
    lines = open(input_dir + '/' + inp, 'rb').read().splitlines()
    idx = 1
    out = []
    for _ in range(int(lines[0])):
        r, c = map(int, lines[idx].split())
        idx += 1
        out.append(str(solve_one(lines[idx:idx + r], r, c)))
        idx += r
    open(output_dir + '/' + inp[:-2] + 'out', 'w').write(
        '\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
