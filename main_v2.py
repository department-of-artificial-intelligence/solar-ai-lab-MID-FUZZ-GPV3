import argparse
import time
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DIM = 144
SUFFIX = "_MID_fuzzy.csv"
VERSION = 2
FEATURES = [
    "cosine", "local_cosine", "neighbor_jaccard", "top20_support",
    "local_density", "rank_prior", "sector_energy_match",
    "reciprocal_query", "local_density_relative", "mutual_neighbor_ratio",
]
OPS = ("add", "sub", "mul", "div", "min", "max", "neg", "abs")


def descriptor(path):
    x = np.loadtxt(path, delimiter=",", dtype=np.float32).reshape(-1)
    if x.size != DIM or not np.isfinite(x).all():
        raise ValueError(f"Expected {DIM} finite values: {path}")
    norm = np.linalg.norm(x.astype(np.float64))
    if norm <= 1e-12:
        raise ValueError(f"Zero descriptor: {path}")
    return (x / norm).astype(np.float32)


def timestamp(image_id):
    name = Path(image_id).name
    return int(datetime.strptime(name, "%Y_%m_%d_%H_%M_%S")
               .replace(tzinfo=timezone.utc).timestamp())


class Database:
    def __init__(self, folder):
        self.root = Path(folder).expanduser().resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        files = sorted(self.root.rglob("*" + SUFFIX))
        self.ids, self.paths = [], []
        vectors = []
        errors = 0
        print(f"Found {len(files)} descriptors")
        for i, path in enumerate(files, 1):
            try:
                x = descriptor(path)
                rel = path.relative_to(self.root).as_posix()
                image_id = rel[:-len(SUFFIX)]
            except (ValueError, OSError) as exc:
                errors += 1
                if errors <= 10:
                    print(f"Skipping {path}: {exc}")
                continue
            self.ids.append(image_id)
            self.paths.append(rel)
            vectors.append(x)
            if i % 10000 == 0:
                print(f"Processed {i} files")
        if len(vectors) < 4:
            raise ValueError("Need at least four valid descriptors")
        self.X = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
        self.id_to_row = {name: i for i, name in enumerate(self.ids)}
        self.times = None
        print(f"Loaded: {len(self.X)} | Shape: {self.X.shape} | "
              f"RAM: {self.X.nbytes / 1024**2:.2f} MiB | Skipped: {errors}")

    def load_times(self):
        if self.times is None:
            try:
                self.times = np.array([timestamp(i) for i in self.ids],
                                      dtype=np.int64)
            except ValueError as exc:
                raise ValueError("Training requires YYYY_MM_DD_HH_MM_SS "
                                 "in each descriptor filename") from exc
        return self.times

    def initial_search(self, query, pool, exclude_id=None, gallery=None):
        rows = (np.arange(len(self.X)) if gallery is None
                else np.asarray(gallery))
        scores = self.X[rows] @ query
        if exclude_id in self.id_to_row:
            scores[rows == self.id_to_row[exclude_id]] = -np.inf
        # Stable tie-breaking across the entire gallery.
        positions = np.lexsort((rows, -scores))
        positions = positions[np.isfinite(scores[positions])][:pool]
        if len(positions) < 3:
            raise ValueError("Too few retrieval candidates")
        return rows[positions], np.clip(scores[positions], -1, 1)


def scale01(x):
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-8:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def ranking_features(query, candidates, cosine, graph_k):
    """Build a query-inclusive local kNN graph, using only descriptors."""
    n = len(candidates)
    k = min(graph_k, n)
    points = np.vstack((query, candidates))
    S = np.clip(points @ points.T, -1, 1)
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1, kind="stable")[:, :k]
    sets = [set(row.tolist()) for row in nn]
    query_neighbors = sets[0]
    jaccard, support, density, reciprocal, mutual = [], [], [], [], []
    top20 = set(range(1, min(20, n) + 1))
    for i in range(1, n + 1):
        neighbors = sets[i]
        # Exclude both endpoints when comparing their neighborhoods.
        a, b = query_neighbors - {i}, neighbors - {0}
        jaccard.append(len(a & b) / max(1, len(a | b)))
        ref = top20 - {i}
        support.append(len(neighbors & ref) / max(1, len(ref)))
        density.append(float(S[i, nn[i]].mean()))
        reciprocal.append(float(i in query_neighbors and 0 in neighbors))
        mutual.append(sum(i in sets[j] for j in neighbors) / k)
    density = np.asarray(density, dtype=np.float32)
    qe = (query.reshape(12, 12) ** 2).sum(axis=1)
    ce = (candidates.reshape(n, 12, 12) ** 2).sum(axis=2)
    sector = np.clip(1 - 0.5 * np.abs(ce - qe).sum(axis=1), 0, 1)
    X = np.column_stack([
        cosine, scale01(cosine), jaccard, support, density,
        1 - np.arange(n) / (n - 1), sector, reciprocal,
        scale01(density), mutual,
    ]).astype(np.float32)
    pairs = S[1:, 1:].copy()
    off = ~np.eye(n, dtype=bool)
    pairs[off] = scale01(pairs[off])
    np.fill_diagonal(pairs, 0)
    return X, pairs


def temporal_grades(delta_seconds):
    """Graded relevance based on observation time (weak surrogate only)."""
    delta = np.abs(delta_seconds)
    return np.select([delta <= 1800, delta <= 3600, delta <= 10800],
                     [3, 2, 1], default=0).astype(np.int8)


def chronological_split(times, gap_hours):
    days = np.unique(times // 86400)
    if len(days) < 5:
        raise ValueError("Chronological split requires at least 5 distinct days")
    a = int(days[max(1, int(len(days) * .6))]) * 86400
    b = int(days[max(2, int(len(days) * .8))]) * 86400
    gap = int(gap_hours * 3600)
    galleries = [
        np.flatnonzero(times < a - gap),
        np.flatnonzero((times >= a + gap) & (times < b - gap)),
        np.flatnonzero(times >= b + gap),
    ]
    if min(map(len, galleries)) < 4:
        raise ValueError("One chronological partition is too small. "
                         "Use a longer dataset or reduce --gap-hours.")
    return galleries


def make_examples(db, gallery, count, pool, graph_k, rng):
    times = db.load_times()
    queries = rng.sample(gallery.tolist(), min(count, len(gallery)))
    features, graphs, labels, ideals, totals, ids = [], [], [], [], [], []
    for row in queries:
        q = db.X[row]
        candidates, similarities = db.initial_search(
            q, pool, db.ids[row], gallery)
        f, g = ranking_features(q, db.X[candidates], similarities, graph_k)
        y = temporal_grades(times[candidates] - times[row])
        full = temporal_grades(times[gallery] - times[row])
        full[gallery == row] = 0
        k = min(10, len(candidates))
        discount = 1 / np.log2(np.arange(2, k + 2))
        ideal = np.sort(full)[::-1][:k]
        ideals.append(float(np.dot(2.0**ideal - 1, discount)))
        totals.append(int(np.count_nonzero(full)))
        features.append(f)
        graphs.append(g)
        labels.append(y)
        ids.append(db.ids[row])
    return dict(X=np.stack(features), G=np.stack(graphs),
                y=np.stack(labels), ideal=np.asarray(ideals),
                total=np.asarray(totals), ids=ids)


def random_tree(rng, depth=3):
    if depth <= 0 or rng.random() < .3:
        if rng.random() < .85:
            return ["v", rng.randrange(len(FEATURES))]
        return ["c", round(rng.uniform(-2, 2), 4)]
    op = rng.choice(OPS)
    children = 1 if op in ("neg", "abs") else 2
    return [op] + [random_tree(rng, depth - 1) for _ in range(children)]


def tree_size(t):
    return 1 + sum(tree_size(c) for c in t[1:] if isinstance(c, list))


def tree_depth(t):
    return 1 + max((tree_depth(c) for c in t[1:] if isinstance(c, list)),
                   default=0)


def paths(t, prefix=()):
    yield prefix
    for i, child in enumerate(t[1:], 1):
        if isinstance(child, list):
            yield from paths(child, prefix + (i,))


def subtree(t, path):
    for i in path:
        t = t[i]
    return t


def replace(t, path, branch):
    if not path:
        return branch
    out = list(t)
    i = path[0]
    out[i] = replace(out[i], path[1:], branch)
    return out


def bounded(child, parent):
    return child if tree_depth(child) <= 8 and tree_size(child) <= 60 else parent


def crossover(a, b, rng):
    return bounded(replace(a, rng.choice(list(paths(a))),
                           subtree(b, rng.choice(list(paths(b))))), a)


def mutate(t, rng):
    return bounded(replace(t, rng.choice(list(paths(t))), random_tree(rng, 2)), t)


def expression(t):
    op = t[0]
    if op == "v":
        return FEATURES[t[1]]
    if op == "c":
        return str(t[1])
    return f"{op}(" + ", ".join(expression(c) for c in t[1:]) + ")"


def scores(t, X):
    def walk(node):
        op = node[0]
        if op == "v":
            return X[..., node[1]]
        if op == "c":
            return float(node[1])
        a = walk(node[1])
        if op == "neg":
            return -a
        if op == "abs":
            return np.abs(a)
        b = walk(node[2])
        if op == "div":
            a, b = np.broadcast_arrays(a, b)
            return np.divide(a, b, out=np.ones_like(a, dtype=np.float64),
                             where=np.abs(b) > 1e-6)
        return {"add": np.add, "sub": np.subtract, "mul": np.multiply,
                "min": np.minimum, "max": np.maximum}[op](a, b)
    with np.errstate(all="ignore"):
        s = np.broadcast_to(walk(t), X.shape[:-1])
        return np.clip(np.nan_to_num(s, nan=-1e6, posinf=1e6, neginf=-1e6),
                       -1e6, 1e6)


def evaluate(tree, data):
    X, G, y = data["X"], data["G"], data["y"]
    k = min(10, X.shape[1])
    order = np.argsort(-scores(tree, X), axis=1, kind="stable")[:, :k]
    w = 1 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    w /= w.sum()
    row = np.arange(len(X))[:, None]
    qsim = (X[row, order, 1] * w).sum(axis=1)
    pairs = G[np.arange(len(X))[:, None, None],
              order[:, :, None], order[:, None, :]]
    pair_weights = np.outer(w, w)
    np.fill_diagonal(pair_weights, 0)
    cohesion = (pairs * pair_weights).sum(axis=(1, 2)) / pair_weights.sum()
    coherence = .65 * qsim + .35 * cohesion
    selected = y[row, order]
    discount = 1 / np.log2(np.arange(2, k + 2))
    dcg = ((2.0**selected - 1) * discount).sum(axis=1)
    ideal = data["ideal"]
    total = data["total"]
    positive = selected > 0
    precision = positive.mean(axis=1)
    ap_num = ((positive.cumsum(axis=1) / np.arange(1, k + 1))
              * positive).sum(axis=1)
    safe_div = lambda a, b: np.divide(a, b, out=np.full(len(X), np.nan),
                                      where=b > 0)
    return {
        "coherence": coherence,
        "ndcg_at_k": safe_div(dcg, ideal),
        "precision_at_k": precision,
        "ap_at_k": safe_div(ap_num, np.minimum(total, k)),
        "candidate_recall": safe_div((y > 0).sum(axis=1), total),
    }


def objective_value(tree, data, objective):
    m = evaluate(tree, data)
    values = m["coherence" if objective == "coherence" else "ndcg_at_k"]
    if not np.isfinite(values).any():
        raise ValueError("No queries with defined objective in this partition")
    return float(np.nanmean(values))


def report(tree, data):
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else None
            for k, v in evaluate(tree, data).items()}


def evolve(train, valid, args):
    rng = random.Random(args.seed)
    baseline = ["v", 0]
    # Baseline competes explicitly and remains eligible for final selection.
    population = [baseline] + [random_tree(rng) for _ in range(args.population - 1)]
    cache, valid_cache = {}, {}

    def fitness(t, data, memo):
        key = json.dumps(t, separators=(",", ":"))
        if key not in memo:
            memo[key] = objective_value(t, data, args.objective) - args.penalty * tree_size(t)
        return memo[key]

    best = baseline
    best_val = fitness(best, valid, valid_cache)
    for generation in range(args.generations + 1):
        fits = [fitness(t, train, cache) for t in population]
        top = sorted(range(len(fits)), key=lambda i: fits[i], reverse=True)[:5]
        for i in top:
            t = population[i]
            val = fitness(t, valid, valid_cache)
            if val > best_val or (val == best_val and tree_size(t) < tree_size(best)):
                best, best_val = t, val
        print(f"Generation {generation:03d} | train: {max(fits):.6f} | "
              f"validation: {best_val:.6f} | nodes: {tree_size(best)}", flush=True)
        if generation == args.generations:
            break

        def tournament():
            return population[max(rng.sample(range(len(fits)), min(3, len(fits))),
                                  key=lambda i: fits[i])]
        new = [population[top[0]]]
        while len(new) < args.population:
            a = tournament()
            child = crossover(a, tournament(), rng) if rng.random() < .7 else a
            if rng.random() < .4:
                child = mutate(child, rng)
            new.append(child)
        population = new
    return best, cache


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def save_csv(path, records):
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def train(args):
    db = Database(args.db)
    times = db.load_times()
    
    if args.splits:
        from pathlib import Path
        import numpy as np
        splits_dir = Path(args.splits)
        train_ids = np.load(splits_dir / "train.npy", allow_pickle=True)
        val_ids   = np.load(splits_dir / "val.npy",   allow_pickle=True)
        test_ids  = np.load(splits_dir / "test.npy",  allow_pickle=True)

        test_ids_str = [str(i) for i in test_ids]
        missing = [i for i in test_ids_str if i not in db.id_to_row]
        if missing:
            print(f"Warning: {len(missing)} test IDs missing from database (e.g. {missing[:3]}). Filtering...")
            
            idx = [i for i, id_str in enumerate(test_ids_str) if id_str in db.id_to_row]
            test_ids_str = [test_ids_str[i] for i in idx]
        train_rows = np.array([db.id_to_row[i] for i in train_ids])
        val_rows   = np.array([db.id_to_row[i] for i in val_ids])
        test_rows  = np.array([db.id_to_row[i] for i in test_ids_str])
        galleries = [train_rows, val_rows, test_rows]
    else:
        galleries = chronological_split(times, args.gap_hours)
    
    pool = min(args.pool, min(map(len, galleries)) - 1)
    counts = [int(args.queries * .6), int(args.queries * .2)]
    counts.append(args.queries - sum(counts))
    rng = random.Random(args.seed)
    partitions = []
    for name, gallery, count in zip(("train", "validation", "test"), galleries, counts):
        print(f"Preparing {name}: gallery={len(gallery)}, queries={min(count, len(gallery))}",
              flush=True)
        partitions.append(make_examples(db, gallery, count, pool, args.graph_k, rng))
    training, validation, test = partitions
    start_time = time.time()
    best, cache = evolve(training, validation, args)
    runtime = time.time() - start_time
    baseline = ["v", 0]
    print("Selected expression:", expression(best))
    results = {}
    
    nsga2_front = []
    if getattr(args, "nsga2", False):
        all_trees = [json.loads(k) for k in cache.keys()]
      
        ndcg_vals, ap_vals, sizes = [], [], []
        for t in all_trees:
            nd = objective_value(t, validation, args.objective)
            ndcg_vals.append(nd)
            ap_vals.append(report(t, validation).get("ap_at_k"))
            sizes.append(tree_size(t))
        for i, (nd, sz) in enumerate(zip(ndcg_vals, sizes)):
            dominated = False
            for j, (nd2, sz2) in enumerate(zip(ndcg_vals, sizes)):
                if j == i:
                    continue
                if nd2 >= nd and sz2 <= sz and (nd2 > nd or sz2 < sz):
                    dominated = True
                    break
            if not dominated:
                nsga2_front.append((all_trees[i], nd, ap_vals[i], sz))
        nsga2_front.sort(key=lambda x: x[1], reverse=True)
        nsga2_front = nsga2_front[:3]
        nsga2_path = str(Path(args.model).with_name("nsga2_results.csv"))
        nsga2_records = []
        for tree_id, (tree, ndcg, ap, sz) in enumerate(nsga2_front, start=1):
            m = evaluate(tree, validation)
            for i, identifier in enumerate(validation["ids"]):
                rec = {"partition": "validation", "query_id": identifier,
                       "relevant_in_gallery": int(validation["total"][i]),
                       "tree_id": tree_id}
                for metric in m:
                    value = m[metric][i]
                    rec[f"tree_{tree_id}_{metric}"] = float(value) if np.isfinite(value) else ""
                nsga2_records.append(rec)
       
        all_keys = set()
        for rec in nsga2_records:
            all_keys.update(rec.keys())
        fieldnames = sorted(all_keys)
        with open(nsga2_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(nsga2_records)
        print(f"NSGA‑II per‑query evaluation saved to {nsga2_path}")
    
    records = []
    for name, data in zip(("train", "validation", "test"), partitions):
        results[name] = {"cosine": report(baseline, data), "gp": report(best, data),
                         "queries": len(data["ids"]),
                         "temporal_queries_with_relevant": int((data["total"] > 0).sum())}
        print(name, json.dumps(results[name], allow_nan=False))
        a, b = evaluate(baseline, data), evaluate(best, data)
        for i, identifier in enumerate(data["ids"]):
            rec = {"partition": name, "query_id": identifier,
                   "relevant_in_gallery": int(data["total"][i])}
            for metric in a:
                for prefix, values in (("cosine", a), ("gp", b)):
                    value = values[metric][i]
                    rec[f"{prefix}_{metric}"] = float(value) if np.isfinite(value) else ""
            records.append(rec)
    model = {
        "format_version": VERSION, "descriptor_dim": DIM, "features": FEATURES,
        "objective": args.objective, "pool": pool, "graph_k": args.graph_k,
        "tree": best, "expression": expression(best), "seed": args.seed,
        "parameters": {"queries": args.queries, "population": args.population,
                       "generations": args.generations, "penalty": args.penalty,
                       "gap_hours": args.gap_hours, "evaluation_k": min(10, pool)},
        "split": [{"name": n, "gallery_size": len(g),
                   "start": datetime.fromtimestamp(int(times[g].min()), timezone.utc).isoformat(),
                   "end": datetime.fromtimestamp(int(times[g].max()), timezone.utc).isoformat(),
                   "query_ids": d["ids"]}
                  for n, g, d in zip(("train", "validation", "test"), galleries, partitions)],
        "metrics": results,
        "note": "Temporal grades and coherence are proxies, not physical relevance.",
    }
    save_json(args.model, model)
    evaluation = args.evaluation or str(Path(args.model).with_suffix(".evaluation.csv"))
    save_csv(evaluation, records)
    print(f"Model: {args.model}\nEvaluation: {evaluation}")


def search(args):
    db = Database(args.db)
    path = Path(args.query).expanduser().resolve()
    q = descriptor(path)
    try:
        rel = path.relative_to(db.root).as_posix()
        query_id = rel[:-len(SUFFIX)] if rel.endswith(SUFFIX) else None
    except ValueError:
        query_id = None
    pool, graph_k, tree = args.pool, args.graph_k, ["v", 0]
    if args.model:
        model = json.loads(Path(args.model).read_text(encoding="utf-8"))
        if (model.get("format_version") != VERSION or model.get("features") != FEATURES
                or model.get("descriptor_dim") != DIM):
            raise ValueError("Incompatible model. Retrain using V2.")
        pool, graph_k, tree = model["pool"], model["graph_k"], model["tree"]
    if args.top > pool:
        raise ValueError("--top cannot exceed candidate pool")
    indices, cosine = db.initial_search(q, pool, query_id)
    f, _ = ranking_features(q, db.X[indices], cosine, graph_k)
    gp = scores(tree, f)
    order = np.argsort(-gp, kind="stable")
    records = []
    for rank, i in enumerate(order[:args.top], 1):
        row = int(indices[i])
        rec = {"rank": rank, "initial_rank": int(i + 1),
               "rank_change": int(i + 1 - rank), "image_id": db.ids[row],
               "descriptor_file": str(db.root / db.paths[row]),
               "gp_score": float(gp[i]), "cosine_similarity": float(cosine[i])}
        records.append(rec)
        print(f"{rank:3d} (was {i+1:3d}) {db.ids[row]} "
              f"GP={gp[i]:.8f} cosine={cosine[i]:.8f}")
    print("Expression:", expression(tree))
    print(f"Changed positions in full candidate pool: {np.count_nonzero(order != np.arange(len(order)))}")
    if args.output:
        save_csv(args.output, records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--db", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--objective", choices=["coherence", "temporal"], default="temporal")
    t.add_argument("--queries", type=int, default=300)
    t.add_argument("--pool", type=int, default=200)
    t.add_argument("--graph-k", type=int, default=15)
    t.add_argument("--population", type=int, default=200)
    t.add_argument("--generations", type=int, default=50)
    t.add_argument("--penalty", type=float, default=1e-5)
    t.add_argument("--gap-hours", type=float, default=24)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--splits", help="Directory containing train/val/test .npy split files")
    t.add_argument("--nsga2", action="store_true", help="Enable NSGA‑II multi‑objective optimisation")
    t.add_argument("--evaluation")
    t.set_defaults(func=train)
    s = commands.add_parser("search")
    s.add_argument("--db", required=True)
    s.add_argument("--model")
    s.add_argument("--query", required=True)
    s.add_argument("--pool", type=int, default=200)
    s.add_argument("--graph-k", type=int, default=15)
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--output")
    s.set_defaults(func=search)
    args = p.parse_args()
    if args.pool < 10 or args.graph_k < 1:
        p.error("--pool must be >= 10 and --graph-k >= 1")
    if args.command == "train":
        if (args.queries < 15 or args.population < 2 or args.generations < 1
                or not np.isfinite(args.penalty) or args.penalty < 0
                or not np.isfinite(args.gap_hours) or args.gap_hours < 3):
            p.error("Need queries >= 15, population >= 2, generations >= 1, "
                    "finite penalty >= 0 and gap-hours >= 3")
    elif args.top < 1:
        p.error("--top must be >= 1")
    args.func(args)


if __name__ == "__main__":
    main()
