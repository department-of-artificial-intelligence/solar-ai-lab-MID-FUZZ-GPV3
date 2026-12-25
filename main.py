import argparse
import hashlib
import json
import operator
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

SPLITS = {
    "train": ("2014_01_01_00_10_09", "2014_09_14_21_44_50", 22784, 1200),
    "validation": ("2014_09_14_22_05_05", "2014_11_08_18_55_12", 4882, 400),
    "test": ("2014_11_08_19_04_57", "2014_12_28_08_04_54", 4531, 400),
}
QUERY_SEED = 42
SECTORS = 12
LEVELS = 12

TOP_K = 200
NEIGHBOURS = 15
SUPPORT_SIZE = 20
FEATURES = [
    "cosine", "local_cosine", "neighbor_jaccard", "top20_support", "local_density",
    "rank_prior", "sector_energy_match", "reciprocal_query", "local_density_relative",
    "mutual_neighbor_ratio",
]

LINEAR_SEED = 7741

POPULATION = 200
GENERATIONS = 50
TOURNAMENT = 3
P_CROSSOVER = 0.7
P_MUTATION = 0.4
MAX_DEPTH = 8
MAX_NODES = 60
AMPLITUDES = [0.005, -0.005, 0.02, -0.02, 0.08, -0.08, 0.32, -0.32]
NODE_PENALTY = 1e-5

SELECTION = "distinct"
FINALISTS = 50

DISCOUNT = 1 / np.log2(np.arange(2, 12))


def image_id(name):
    return re.search(r"\d{4}(_\d{2}){5}", name).group()


def load_descriptors(folder):
    vectors = {}
    for path in Path(folder).rglob("*.csv"):
        name = image_id(path.name)
        if name in vectors:
            raise ValueError(f"two descriptors for {name}, keep one descriptor type per folder")
        x = np.loadtxt(path, delimiter=",", dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(x.astype(np.float64))
        if x.size != SECTORS * LEVELS or not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"bad descriptor: {path}")
        vectors[name] = (x / norm).astype(np.float32)
    return vectors


def timestamps(ids):
    return np.array([datetime.strptime(i, "%Y_%m_%d_%H_%M_%S") for i in ids], dtype="datetime64[s]")


def grades(gap):
    minutes = np.abs(gap) / np.timedelta64(1, "m")
    return np.select([minutes <= 30, minutes <= 60, minutes <= 180], [3, 2, 1], 0)


def min_max(v):
    low, high = float(v.min()), float(v.max())
    if high - low < 1e-8:
        return np.zeros_like(v)
    return np.clip((v - low) / (high - low), 0, 1)


def features(query, images, cosine):
    k = len(images)
    nodes = np.vstack([query, images])
    sim = np.clip(nodes @ nodes.T, -1, 1)
    np.fill_diagonal(sim, -np.inf)
    nearest = np.argsort(-sim, axis=1, kind="stable")[:, :NEIGHBOURS]
    edge = np.zeros(sim.shape, dtype=bool)
    np.put_along_axis(edge, nearest, True, axis=1)

    from_query, to_query = edge[0, 1:], edge[1:, 0]
    links = edge[1:]

    common = (links & edge[0]).sum(axis=1)
    union = 2 * NEIGHBOURS - from_query - to_query.astype(int) - common
    jaccard = common / np.maximum(union, 1)

    in_top = np.arange(k) < SUPPORT_SIZE
    support = links[:, 1:SUPPORT_SIZE + 1].sum(axis=1) / (SUPPORT_SIZE - in_top)

    density = np.take_along_axis(sim, nearest, axis=1)[1:].mean(axis=1)
    mutual = (links & edge.T[1:]).sum(axis=1) / NEIGHBOURS

    energy = (nodes ** 2).reshape(-1, SECTORS, LEVELS).sum(axis=2)
    sector_match = np.clip(1 - 0.5 * np.abs(energy[1:] - energy[0]).sum(axis=1), 0, 1)

    return np.column_stack([
        cosine, min_max(cosine), jaccard, support, density, 1 - np.arange(k) / (k - 1),
        sector_match, from_query & to_query, min_max(density), mutual,
    ]).astype(np.float32)


class Split:

    def __init__(self, ids, vectors, queries):
        row = {name: i for i, name in enumerate(ids)}
        times = timestamps(ids)
        z, gain, ideal = [], [], []
        for name in queries:
            q = row[name]
            cosine = vectors @ vectors[q]
            cosine[q] = -np.inf
            top = np.argsort(-cosine, kind="stable")[:TOP_K]
            z.append(features(vectors[q], vectors[top], np.clip(cosine[top], -1, 1)))

            g = 2.0 ** grades(times - times[q]) - 1
            g[q] = 0
            gain.append(g[top])
            ideal.append(np.sort(g)[::-1][:10] @ DISCOUNT)

        self.z = np.array(z)
        self.gain = np.array(gain)
        self.ideal = np.array(ideal)
        if not self.ideal.all():
            raise ValueError("some queries have no image within three hours")

    def ndcg(self, order):
        gain = np.take_along_axis(self.gain, order, axis=1)
        return float(((gain * DISCOUNT).sum(axis=1) / self.ideal).mean())


def load_splits(folder):
    vectors = load_descriptors(folder)
    rng = random.Random(QUERY_SEED)
    data = {}
    for name, (first, last, count, n_queries) in SPLITS.items():
        ids = sorted(i for i in vectors if first <= i <= last)
        if len(ids) != count:
            raise ValueError(f"{name}: expected {count} images, found {len(ids)}")
        queries = rng.sample(ids, n_queries)
        print(f"{name}: {len(ids)} images, {n_queries} queries")
        data[name] = Split(ids, np.stack([vectors[i] for i in ids]), queries)
    return data


def top10(scores):
    order = np.argpartition(-scores, 10, axis=1)
    best = np.sort(order[:, :10], axis=1)
    values = np.take_along_axis(scores, best, axis=1)
    best = np.take_along_axis(best, np.argsort(-values, axis=1, kind="stable"), axis=1)

    eleventh = np.take_along_axis(scores, order[:, 10:11], axis=1)[:, 0]
    tied = np.flatnonzero(values.min(axis=1) == eleventh)
    if len(tied):
        best[tied] = np.argsort(-scores[tied], axis=1, kind="stable")[:, :10]
    return best


def spread(scores):
    return float(np.sqrt(scores.var(axis=1).mean()))


def signature(order):
    return hashlib.sha256(order.astype(np.uint8).tobytes()).hexdigest()


def fit_linear(train, val):
    z = train.z.astype(np.float64)
    n = z.shape[2]
    scale = np.sqrt(z.var(axis=1).mean(axis=0))
    scale[scale < 1e-12] = 1
    z = z / scale

    cosine = np.eye(n)[0]
    rng = np.random.default_rng(LINEAR_SEED)
    starts = [cosine] + [rng.normal(size=n) for _ in range(3)]

    models = []
    for w in starts:
        w = w / np.linalg.norm(w)
        for sweep in range(3):
            steps = 0.35 ** sweep * np.array([-3, -1, -0.3, -0.08, 0.08, 0.3, 1, 3])
            for j in rng.permutation(n):
                score = z @ w
                best, move = train.ndcg(top10(score)), 0
                for step in np.unique(np.append(steps, -w[j])):
                    quality = train.ndcg(top10(score + step * z[:, :, j]))
                    if quality > best:
                        best, move = quality, step
                w[j] += move
                if w.any():
                    w /= np.linalg.norm(w)
                else:
                    w = cosine.copy()
        models.append(w / scale)
    models.append(cosine)

    results = [val.ndcg(top10(val.z @ w)) for w in models]
    return models[int(np.argmax(results))]


def protected_div(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.ones(a.shape), where=np.abs(b) > 1e-6)


FUNCTIONS = {
    "add": (np.add, 2), "sub": (np.subtract, 2), "mul": (np.multiply, 2),
    "div": (protected_div, 2), "min": (np.minimum, 2), "max": (np.maximum, 2),
    "neg": (operator.neg, 1), "abs": (np.abs, 1),
}


def random_tree(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        if rng.random() < 0.85:
            return ("v", rng.randrange(len(FEATURES)))
        return ("c", round(rng.uniform(-2, 2), 4))
    name = rng.choice(list(FUNCTIONS))
    children = [random_tree(rng, depth - 1) for _ in range(FUNCTIONS[name][1])]
    return (name, *children)


def is_leaf(tree):
    return tree[0] in ("v", "c")


def size(tree):
    return 1 if is_leaf(tree) else 1 + sum(size(t) for t in tree[1:])


def depth(tree):
    return 1 if is_leaf(tree) else 1 + max(depth(t) for t in tree[1:])


def evaluate(tree, z):
    def walk(t):
        if t[0] == "v":
            return z[..., t[1]]
        if t[0] == "c":
            return t[1]
        func = FUNCTIONS[t[0]][0]
        return func(*[walk(child) for child in t[1:]])

    with np.errstate(all="ignore"):
        out = np.broadcast_to(walk(tree), z.shape[:-1])
        out = np.clip(np.nan_to_num(out, nan=-1e6), -1e6, 1e6)
    return out.astype(np.float64)


def to_text(tree):
    if tree[0] == "v":
        return FEATURES[tree[1]]
    if tree[0] == "c":
        return str(tree[1])
    args = ", ".join(to_text(t) for t in tree[1:])
    return f"{tree[0]}({args})"


def paths(tree, prefix=()):
    yield prefix
    if not is_leaf(tree):
        for i, child in enumerate(tree[1:], 1):
            yield from paths(child, prefix + (i,))


def subtree(tree, path):
    for i in path:
        tree = tree[i]
    return tree


def replace(tree, path, new):
    if not path:
        return new
    i = path[0]
    return tree[:i] + (replace(tree[i], path[1:], new),) + tree[i + 1:]


def within_limits(new, old):
    return new if depth(new) <= MAX_DEPTH and size(new) <= MAX_NODES else old


def crossover(rng, a, b):
    where = rng.choice(list(paths(a)))
    donor = subtree(b, rng.choice(list(paths(b))))
    return within_limits(replace(a, where, donor), a)


def mutate(rng, tree):
    where = rng.choice(list(paths(tree)))
    return within_limits(replace(tree, where, random_tree(rng, 2)), tree)


@dataclass
class Candidate:
    tree: tuple
    nodes: int
    alpha: float
    beta: float
    ndcg: float
    fitness: float
    signature: str
    found: int

    def key(self):
        return -self.fitness, self.nodes, self.found


def corrected(linear, tree_scores, beta):
    return linear + beta * (tree_scores - tree_scores[:, :1])


class Evaluator:

    def __init__(self, train, weights):
        self.train = train
        self.linear = train.z @ weights
        self.linear_spread = spread(self.linear)
        self.seen = {}

    def score(self, tree):
        out = evaluate(tree, self.train.z)
        sd = spread(out)
        if sd <= 1e-12:
            return None

        best_ndcg = -1
        for a in AMPLITUDES:
            b = a * self.linear_spread / sd
            order = top10(corrected(self.linear, out, b))
            ndcg = self.train.ndcg(order)
            if ndcg > best_ndcg:
                best_ndcg, alpha, beta, best_order = ndcg, a, b, order

        nodes = size(tree)
        fitness = best_ndcg - NODE_PENALTY * nodes
        return Candidate(tree, nodes, alpha, beta, best_ndcg, fitness,
                         signature(best_order), len(self.seen))

    def fitness(self, tree):
        if tree not in self.seen:
            self.seen[tree] = self.score(tree)
        candidate = self.seen[tree]
        return candidate.fitness if candidate else -np.inf

    def pool(self):
        return sorted((c for c in self.seen.values() if c), key=Candidate.key)


def evolve(evaluator, seed):
    rng = random.Random(seed)
    population = [("v", 0)] + [random_tree(rng, 3) for _ in range(POPULATION - 1)]

    def tournament():
        return max(rng.sample(population, TOURNAMENT), key=evaluator.fitness)

    for generation in range(GENERATIONS + 1):
        elite = max(population, key=evaluator.fitness)
        if generation % 10 == 0:
            print(f"  generation {generation:2d}: fitness {evaluator.fitness(elite):.6f}, "
                  f"{len(evaluator.seen)} trees")
        if generation == GENERATIONS:
            break

        children = [elite]
        while len(children) < POPULATION:
            child = tournament()
            if rng.random() < P_CROSSOVER:
                child = crossover(rng, child, tournament())
            if rng.random() < P_MUTATION:
                child = mutate(rng, child)
            children.append(child)
        population = children


def select_finalists(pool, linear_signature):
    if SELECTION == "fitness":
        return pool[:FINALISTS]

    seen = {linear_signature}
    chosen, skipped = [], []
    for c in pool:
        if len(chosen) == FINALISTS:
            break
        if c.signature in seen:
            skipped.append(c)
        else:
            seen.add(c.signature)
            chosen.append(c)
    chosen += skipped[:FINALISTS - len(chosen)]
    return sorted(chosen, key=Candidate.key)


def validate(finalists, val, weights):
    linear = val.z @ weights
    best = None
    best_fitness = val.ndcg(top10(linear))
    best_nodes = 0
    rankings = set()
    for c in finalists:
        order = top10(corrected(linear, evaluate(c.tree, val.z), c.beta))
        rankings.add(signature(order))
        fitness = val.ndcg(order) - NODE_PENALTY * c.nodes
        if fitness > best_fitness or (fitness == best_fitness and c.nodes < best_nodes):
            best, best_fitness, best_nodes = c, fitness, c.nodes
    print(f"  {len(rankings)} distinct validation rankings among {len(finalists)} finalists")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("descriptors", help="folder with Fuzzy-MID csv files")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--out", default="result.json")
    args = parser.parse_args()

    data = load_splits(args.descriptors)
    train, val, test = data["train"], data["validation"], data["test"]

    print("Fitting the linear score")
    weights = fit_linear(train, val)

    print(f"Evolving corrections, seed {args.seed}")
    start = time.time()
    evaluator = Evaluator(train, weights)
    evolve(evaluator, args.seed)
    pool = evaluator.pool()
    print(f"  {len(pool)} eligible trees in {time.time() - start:.0f} s")

    finalists = select_finalists(pool, signature(top10(evaluator.linear)))
    winner = validate(finalists, val, weights)

    linear = test.z @ weights
    scores = {"cosine": test.z[:, :, 0], "linear": linear, "linear_gp": linear}
    if winner:
        scores["linear_gp"] = corrected(linear, evaluate(winner.tree, test.z), winner.beta)
    ndcg = {name: test.ndcg(top10(s)) for name, s in scores.items()}

    print("Correction:", to_text(winner.tree) if winner else "none, Linear kept")
    for name, value in ndcg.items():
        print(f"  {name:10s} nDCG@10 {value:.6f}")

    result = {
        "seed": args.seed,
        "selection": SELECTION,
        "weights": dict(zip(FEATURES, weights.tolist())),
        "tree": winner.tree if winner else None,
        "beta": float(winner.beta) if winner else 0.0,
        "test_ndcg10": ndcg,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
