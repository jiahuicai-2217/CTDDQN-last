"""GACTPlanner dependency for the dynamic GA baseline."""
import random
import numpy as np
from fair_baseline_common import dijkstra_path, concat_paths

INF = 1e30

class GACTPlanner:
    def __init__(self, pop_size=12, generations=10, elite_ratio=0.15,
                 tournament_k=3, mutation_rate=0.25, seed=0):
        self.pop_size = int(pop_size)
        self.generations = int(generations)
        self.elite_ratio = float(elite_ratio)
        self.tournament_k = int(tournament_k)
        self.mutation_rate = float(mutation_rate)
        self.rng = random.Random(seed)

    def _rand_wp(self, env):
        return -1 if self.rng.random() < 0.45 else self.rng.randint(0, env.num_sats - 1)

    def _rand_compute(self, env):
        return -1 if self.rng.random() < 0.45 else self.rng.randint(0, env.num_sats - 1)

    def _init_pop(self, env):
        return [(self._rand_wp(env), self._rand_wp(env), self._rand_compute(env)) for _ in range(self.pop_size)]

    def _tournament(self, pop, fit):
        best, bestf = None, None
        for _ in range(self.tournament_k):
            i = self.rng.randrange(len(pop))
            if best is None or fit[i] < bestf:
                best, bestf = pop[i], fit[i]
        return best

    def _crossover(self, a, b):
        return tuple(a[i] if self.rng.random() < 0.5 else b[i] for i in range(3))

    def _mutate(self, env, chrom):
        if self.rng.random() > self.mutation_rate:
            return chrom
        chrom = list(chrom)
        idx = self.rng.randrange(3)
        if idx == 0:
            chrom[0] = self._rand_wp(env)
        elif idx == 1:
            chrom[1] = self._rand_wp(env)
        else:
            chrom[2] = self._rand_compute(env)
        return tuple(chrom)

    def _clean_wps(self, env, start, dest, wp1, wp2):
        wps = []
        for w in (wp1, wp2):
            if w in (-1, None):
                continue
            if not (0 <= int(w) < env.num_sats):
                continue
            if int(w) in (start, dest):
                continue
            if int(w) not in wps:
                wps.append(int(w))
        return wps

    def _decode_nodes(self, start, dest, wps):
        nodes = [start] + list(wps) + [dest]
        out = [nodes[0]]
        for x in nodes[1:]:
            if x != out[-1]:
                out.append(x)
        return out

    def _evaluate(self, env, start, dest, chrom, cache):
        wp1, wp2, comp_node = chrom
        wps = self._clean_wps(env, start, dest, wp1, wp2)
        base_nodes = self._decode_nodes(start, dest, wps)
        base_paths, base_cost, ok = [], 0.0, True
        for a, b in zip(base_nodes[:-1], base_nodes[1:]):
            c, p = dijkstra_path(env, a, b, data_factor=1.0, cache=cache)
            if c >= INF:
                ok = False; break
            base_cost += c; base_paths.append(p)
        if not ok:
            return INF, None
        best_total = float(base_cost)
        best_plan = {"path": concat_paths(base_paths), "compute_node": -1, "total_time": float(base_cost)}

        if comp_node != -1 and 0 <= int(comp_node) < env.num_sats and env.compute_capacity[int(comp_node)] > 0:
            comp_node = int(comp_node)
            for ins in range(len(base_nodes) - 1):
                prefix_nodes = base_nodes[:ins + 1]
                suffix_nodes = base_nodes[ins + 1:]
                prefix_paths, prefix_cost, ok1 = [], 0.0, True
                for a, b in zip(prefix_nodes[:-1], prefix_nodes[1:]):
                    c, p = dijkstra_path(env, a, b, data_factor=1.0, cache=cache)
                    if c >= INF:
                        ok1 = False; break
                    prefix_cost += c; prefix_paths.append(p)
                if not ok1:
                    continue
                c1, p1 = dijkstra_path(env, prefix_nodes[-1], comp_node, data_factor=1.0, cache=cache)
                if c1 >= INF:
                    continue
                comp_t = env.compute_time_here(comp_node, data_factor=1.0)
                df_after = float(env.compression_ratio)
                c2, p2 = dijkstra_path(env, comp_node, suffix_nodes[0], data_factor=df_after, cache=cache)
                if c2 >= INF:
                    continue
                suffix_paths, suffix_cost, ok2 = [p2], c2, True
                for a, b in zip(suffix_nodes[:-1], suffix_nodes[1:]):
                    c, p = dijkstra_path(env, a, b, data_factor=df_after, cache=cache)
                    if c >= INF:
                        ok2 = False; break
                    suffix_cost += c; suffix_paths.append(p)
                if not ok2:
                    continue
                total = prefix_cost + c1 + comp_t + suffix_cost
                if total < best_total:
                    best_total = float(total)
                    best_plan = {"path": concat_paths(prefix_paths + [p1] + suffix_paths),
                                 "compute_node": int(comp_node), "total_time": float(total)}
        return best_total, best_plan

    def solve(self, env, start, dest):
        cache = {}
        pop = self._init_pop(env)
        elite_n = max(1, int(self.elite_ratio * self.pop_size))
        best_f, best_plan = INF, None
        for _ in range(self.generations):
            fitness = []
            for chrom in pop:
                f, plan = self._evaluate(env, start, dest, chrom, cache)
                fitness.append(f)
                if f < best_f:
                    best_f, best_plan = f, plan
            idx = sorted(range(len(pop)), key=lambda i: fitness[i])
            elites = [pop[i] for i in idx[:elite_n]]
            new_pop = elites[:]
            while len(new_pop) < self.pop_size:
                p1 = self._tournament(pop, fitness)
                p2 = self._tournament(pop, fitness)
                child = self._mutate(env, self._crossover(p1, p2))
                new_pop.append(child)
            pop = new_pop
        if best_plan is None:
            cost, path = dijkstra_path(env, start, dest, data_factor=1.0, cache={})
            best_plan = {"path": path, "compute_node": -1, "total_time": float(cost)}
        return best_plan
