# Exact minimum vertex cover for batches of small undirected graphs.
#
# Strategy, per connected component:
#   * bipartite component  -> Koenig's theorem: cover = maximum matching
#     (Kuhn augmenting paths on bitmask adjacency);
#   * sparse, irregular    -> maximum independent set branch and bound
#     (degree <= 1 vertices are always taken, otherwise branch on a
#     maximum-degree vertex: take it, or drop it);
#   * everything else      -> maximum clique branch and bound on the
#     complement graph (Tomita-style greedy colouring bound over bitmasks),
#     since alpha(G) = omega(complement of G) and cover = n - alpha.
# Duplicate edges and isolated vertices need no special casing: adjacency
# is a bitmask, and isolated vertices belong to no component below.

import os
import sys

BIT = [1 << i for i in range(64)]


def cover_bipartite(adj, left, right_mask):
    """Maximum matching size in a bipartite graph (Koenig)."""
    match_r = [-1] * len(adj)
    seen = [0] * len(adj)
    stamp = 0

    def augment(u):
        nb = adj[u] & right_mask
        while nb:
            lsb = nb & -nb
            v = lsb.bit_length() - 1
            nb ^= lsb
            if seen[v] == stamp:
                continue
            seen[v] = stamp
            if match_r[v] < 0 or augment(match_r[v]):
                match_r[v] = u
                return True
        return False

    total = 0
    for u in left:
        stamp += 1
        if augment(u):
            total += 1
    return total


def alpha_branch(n, adj):
    """Maximum independent set size: branch on a max-degree vertex."""
    full = (1 << n) - 1
    # Greedy lower bound: repeatedly take a minimum-degree vertex.
    best = 0
    alive = full
    while alive:
        v = -1
        bd = 99
        a = alive
        while a:
            lsb = a & -a
            x = lsb.bit_length() - 1
            d = (adj[x] & alive).bit_count()
            if d < bd:
                bd = d
                v = x
            a ^= lsb
        best += 1
        alive &= ~(adj[v] | BIT[v])

    def rec(alive, cur):
        nonlocal best
        while True:
            if not alive:
                if cur > best:
                    best = cur
                return
            if cur + alive.bit_count() <= best:
                return
            a = alive
            v = -1
            bd = -1
            leaf = -1
            while a:
                lsb = a & -a
                x = lsb.bit_length() - 1
                d = (adj[x] & alive).bit_count()
                if d <= 1:
                    leaf = x
                    break
                if d > bd:
                    bd = d
                    v = x
                a ^= lsb
            if leaf >= 0:
                # A vertex of degree <= 1 is in some maximum independent set.
                cur += 1
                alive &= ~(adj[leaf] | BIT[leaf])
                continue
            break
        rec(alive & ~(adj[v] | BIT[v]), cur + 1)
        rec(alive & ~BIT[v], cur)

    rec(full, 0)
    return best


def alpha_clique(n, adj):
    """Maximum independent set size via max clique on the complement."""
    full = (1 << n) - 1
    comp = [full & ~adj[i] & ~BIT[i] for i in range(n)]
    # Greedy clique in the complement = greedy independent set lower bound.
    best = 0
    cand = full
    while cand:
        v = (cand & -cand).bit_length() - 1
        best += 1
        cand &= comp[v]

    def color_sort(p):
        # Greedy colouring of the complement; colours bound any clique.
        verts = []
        colors = []
        va = verts.append
        ca = colors.append
        color = 0
        while p:
            color += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                va(v)
                ca(color)
                p &= ~lsb
                avail &= ~lsb
                avail &= ~comp[v]
        return verts, colors

    def expand(verts, colors, depth):
        nonlocal best
        pref = 0
        prefs = []
        for v in verts:
            prefs.append(pref)
            pref |= BIT[v]
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            new_p = comp[verts[i]] & prefs[i]
            if new_p:
                nv, nc = color_sort(new_p)
                expand(nv, nc, depth + 1)
            elif depth + 1 > best:
                best = depth + 1

    verts, colors = color_sort(full)
    expand(verts, colors, 0)
    return best


def solve_graph(n, adj):
    """Exact minimum vertex cover size of one graph."""
    remaining = 0
    for i in range(n):
        if adj[i]:
            remaining |= BIT[i]
    answer = 0
    while remaining:
        # Flood-fill one connected component with bitmask frontier expansion.
        seed = remaining & -remaining
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                nxt |= adj[lsb.bit_length() - 1]
                f ^= lsb
            frontier = nxt & ~comp
            comp |= frontier
        remaining &= ~comp

        # Two-colour the component layer by layer; an edge inside one
        # colour class proves it is not bipartite.
        color0 = seed
        color1 = 0
        frontier = seed
        bipartite = True
        while frontier and bipartite:
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                nxt |= adj[lsb.bit_length() - 1]
                f ^= lsb
            nxt &= comp
            if frontier & color0:
                if nxt & color0:
                    bipartite = False
                    break
                new = nxt & ~color1
                color1 |= new
            else:
                if nxt & color1:
                    bipartite = False
                    break
                new = nxt & ~color0
                color0 |= new
            frontier = new

        if bipartite:
            left = []
            m = color0
            while m:
                lsb = m & -m
                left.append(lsb.bit_length() - 1)
                m ^= lsb
            answer += cover_bipartite(adj, left, color1)
            continue

        if comp == (1 << n) - 1:
            # Whole graph is one component: no relabelling needed.
            low_degree = sum(1 for a in adj if a.bit_count() <= 2)
            if low_degree * 4 >= n:
                answer += n - alpha_branch(n, adj)
            else:
                answer += n - alpha_clique(n, adj)
            continue

        # Relabel the component to 0..k-1 for the branch-and-bound solvers.
        verts = []
        m = comp
        while m:
            lsb = m & -m
            verts.append(lsb.bit_length() - 1)
            m ^= lsb
        k = len(verts)
        pos = [-1] * n
        for i, v in enumerate(verts):
            pos[v] = i
        local = [0] * k
        low_degree = 0
        for i, v in enumerate(verts):
            nb = adj[v] & comp
            mask = 0
            while nb:
                lsb = nb & -nb
                mask |= BIT[pos[lsb.bit_length() - 1]]
                nb ^= lsb
            local[i] = mask
            if mask.bit_count() <= 2:
                low_degree += 1
        # Sparse irregular components branch better as independent sets;
        # regular or dense ones colour-bound better on the complement.
        if low_degree * 4 >= k:
            answer += k - alpha_branch(k, local)
        else:
            answer += k - alpha_clique(k, local)
    return answer


def run(data):
    it = iter(map(int, data.split()))
    t = next(it, 0)
    out = []
    bit = BIT
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            if u != v:
                adj[u] |= bit[v]
                adj[v] |= bit[u]
        out.append(str(solve_graph(n, adj)))
    return ("\n".join(out) + "\n").encode() if out else b""


def main():
    # Grading: the only file in /input is the case, answers go to
    # /output/<id>.out and stdin is closed.  With no /input case (the
    # public sample check), read stdin and write stdout instead.
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    name = ""
    for cand in names:
        if cand.endswith(".in"):
            name = cand
            break
    if name:
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        result = run(data)
        out_path = "/output/" + name[:-3] + ".out"
        try:
            fh = open(out_path, "wb")
        except OSError:
            os.makedirs("/output", exist_ok=True)
            fh = open(out_path, "wb")
        fh.write(result)
        fh.close()
    else:
        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))
        sys.stdout.buffer.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
