"""One H-GMA job: hypergraph tuple search (BreakingBAD), Node2Vec embedding,
Wasserstein-Procrustes alignment and bipartite matching (graphMatching).

The plaintext and the released encodings are turned into relationship graphs
by the exhaustive 2/3/4-tuple search of the BreakingBAD artifact, which grows
as O(n^4) in the number of records.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from pluribus_helpers.dataset import DatasetAdapter, DatasetSpec


def _edge_list(tuples: np.ndarray) -> np.ndarray:
    edges: list[np.ndarray] = []
    if tuples.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    for row in tuples[:, :4].astype(np.int64, copy=False):
        members = row[row >= 0]
        for left in range(len(members)):
            for right in range(left + 1, len(members)):
                edges.append(np.asarray((members[left], members[right]), dtype=np.int64))
    return np.unique(np.stack(edges), axis=0) if edges else np.empty((0, 2), dtype=np.int64)


def _pad_for_packing(values: np.ndarray) -> np.ndarray:
    remainder = values.shape[1] % 64
    if remainder == 0:
        return values.astype(bool, copy=False)
    return np.pad(values, ((0, 0), (0, 64 - remainder)), constant_values=0).astype(bool)


def _embed(edge_path: Path, *, config: dict[str, Any], workers: int, seed: int):
    from graphMatching.embedders.node2vec import N2VEmbedder

    embedder = N2VEmbedder(
        walk_length=int(config["walk_length"]), n_walks=int(config["walks_per_node"]),
        p=float(config["p"]), q=float(config["q"]), dim_embeddings=int(config["dimensions"]),
        context_size=int(config["context"]), epochs=int(config["epochs"]), seed=seed, workers=workers,
        verbose=bool(config.get("verbose", False)),
    )
    embedder.train(str(edge_path))
    return embedder.get_vectors()


def _save_unit_weight_edges(path: Path, edges: np.ndarray) -> None:
    """Write an unweighted graph in the weighted edge-list format of the embedder."""
    weighted = np.column_stack((edges, np.ones(len(edges), dtype=np.int64)))
    np.savetxt(path, weighted, delimiter="\t", fmt=("%d", "%d", "%d"))


def _no_edges(reason, common, **counts):
    return {"attack": "hgma", "status": "no_edges", "success_rate": None, "reason": reason, **common, **counts}


def run_job(job: dict[str, Any], released: np.ndarray, released_ids: np.ndarray,
            plaintext_cache: dict | None = None) -> dict[str, Any]:
    """Attack ``released`` (row-aligned with the plaintext file) and return the result record.

    ``plaintext_cache`` keeps the plaintext graph and embedding between jobs
    with the same plaintext settings.
    """
    import numba as nb
    from BreakingBAD.bad_utils import pack_rows, run_hgma_top_n_wrapper, run_hgma_wrapper

    plaintext_cache = {} if plaintext_cache is None else plaintext_cache
    seed = int(job["seed"])
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    workers = max(1, int(job["workers"]))
    nb.set_num_threads(workers)
    started = perf_counter()

    plain_path = Path(job["plain_data"])
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    record_id = str(job["record_id"])
    qids = tuple(job["quasi_identifiers"])
    population_records = int(job["population_records"])
    attack_records = min(int(job["maximum_records"]), population_records)
    overlap = float(job["overlap"])
    threshold = int(job["plaintext_tuple_threshold"])

    plain_frame = pd.read_csv(plain_path, sep="\t", nrows=population_records, dtype=str)
    released = np.asarray(released, dtype=bool)
    released_ids = np.asarray(released_ids, dtype=str)
    if len(plain_frame) != population_records or released.shape[0] != population_records:
        raise ValueError("plain and released inputs must contain population_records rows")
    plain = DatasetAdapter(DatasetSpec(qids, record_id)).adapt(plain_frame)
    if tuple(released_ids) != plain.ids:
        raise ValueError("plain and released records must be row-aligned by identifier")

    rng = np.random.default_rng(seed)
    base_selection = np.sort(rng.choice(population_records, size=attack_records, replace=False))
    release_count = max(2, int(round(overlap * attack_records)))
    release_selection = base_selection[np.sort(rng.choice(attack_records, size=release_count, replace=False))]

    plain_matrix, _ = plain.plain_matrix()
    plain_matrix = plain_matrix[base_selection]
    plain_ids = np.asarray(plain.ids)[base_selection]
    permutation = np.random.default_rng(seed + 2).permutation(release_count)
    encoded_matrix = released[release_selection][permutation]
    encoded_ids = released_ids[release_selection][permutation]

    embedding_config = dict(job["embedding"])
    cache_key = (str(plain_path.resolve()), record_id, qids, population_records, attack_records, seed, workers,
                 threshold, json.dumps(embedding_config, sort_keys=True))
    cached = plaintext_cache.setdefault(cache_key, {})
    common = dict(population_records=population_records, attack_records=attack_records,
                  released_attack_records=release_count, overlap=overlap, plaintext_tuple_threshold=threshold,
                  complexity_warning="Exact exhaustive tuple search is O(n^4).")

    tuple_started = perf_counter()
    plain_graph_cache_hit = "tuple_count" in cached
    if not plain_graph_cache_hit:
        plain_tuples = run_hgma_wrapper(pack_rows(_pad_for_packing(plain_matrix)), threshold, nb.get_num_threads())
        cached["tuple_count"] = len(plain_tuples)
        cached["edges"] = _edge_list(plain_tuples)
        del plain_tuples
    plain_tuple_count, plain_edges = cached["tuple_count"], cached["edges"]
    if plain_tuple_count == 0:
        return _no_edges("No plaintext tuples satisfy the threshold; alignment was not run.", common,
                         plain_tuples=0, plain_edges=0, total_seconds=perf_counter() - started)

    # The encoded search keeps the best multiplier x (plaintext tuple count) tuples.
    top_n = max(1, int(math.ceil(float(job["encoded_tuple_multiplier"]) * plain_tuple_count)))
    encoded_tuples = run_hgma_top_n_wrapper(pack_rows(_pad_for_packing(encoded_matrix)), top_n, nb.get_num_threads())
    tuple_seconds = perf_counter() - tuple_started
    encoded_edges = _edge_list(encoded_tuples)
    counts = dict(plain_tuples=plain_tuple_count, encoded_tuples=len(encoded_tuples),
                  plain_edges=len(plain_edges), encoded_edges=len(encoded_edges), tuple_seconds=tuple_seconds)
    if plain_edges.size == 0 or encoded_edges.size == 0:
        return _no_edges("A relationship graph has no edges; alignment was not run.", common, **counts,
                         total_seconds=perf_counter() - started)

    plain_edge_path = output_dir / "plain_hypergraph.edg"
    encoded_edge_path = output_dir / "encoded_hypergraph.edg"
    _save_unit_weight_edges(plain_edge_path, plain_edges)
    _save_unit_weight_edges(encoded_edge_path, encoded_edges)
    embedding_started = perf_counter()
    plain_embedding_cache_hit = "embeddings" in cached
    if not plain_embedding_cache_hit:
        cached["embeddings"], cached["order"] = _embed(plain_edge_path, config=embedding_config,
                                                       workers=workers, seed=seed)
    plain_embeddings, plain_order = cached["embeddings"], cached["order"]
    encoded_embeddings, encoded_order = _embed(encoded_edge_path, config=embedding_config,
                                               workers=workers, seed=seed + 1)
    embedding_seconds = perf_counter() - embedding_started
    plain_order_ids = [plain_ids[int(index)] for index in plain_order]
    encoded_order_ids = [encoded_ids[int(index)] for index in encoded_order]

    alignment_started = perf_counter()
    import torch

    from graphMatching.aligners.wasserstein_procrustes import WassersteinAligner
    from graphMatching.matchers.bipartite import MinWeightMatcher

    # The aligner samples with torch.randperm, which its seed argument does not seed.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    alignment = dict(job["alignment"])
    aligner = WassersteinAligner(
        reg_init=float(alignment["reg_init"]), reg_ws=float(alignment["reg_ws"]),
        batchsize=min(int(alignment["batchsize"]), len(plain_embeddings), len(encoded_embeddings)),
        lr=float(alignment["learning_rate"]), n_iter_init=int(alignment["initial_iterations"]),
        n_iter_ws=int(alignment["wasserstein_iterations"]), n_epoch=int(alignment["epochs"]),
        lr_decay=float(alignment["learning_rate_decay"]), apply_sqrt=bool(alignment["sqrt"]),
        early_stopping=int(alignment["early_stopping"]), seed=seed, verbose=bool(alignment.get("verbose", False)),
    )
    transform = aligner.align(plain_embeddings, encoded_embeddings)
    encoded_aligned = np.dot(encoded_embeddings, transform.T)
    alignment_seconds = perf_counter() - alignment_started

    matching_started = perf_counter()
    mapping = MinWeightMatcher("cosine", workers=workers).match(
        encoded_aligned, encoded_order_ids, plain_embeddings, plain_order_ids,
    )
    # Matcher keys and values carry a two-character side prefix before the record identifier.
    correct = sum(key[2:] == value[2:] for key, value in mapping.items())
    return {
        "attack": "hgma", "status": "complete", "success_rate": correct / release_count, "correct": correct,
        "mapped": len(mapping), **common, **counts,
        "embedding_seconds": embedding_seconds, "alignment_seconds": alignment_seconds,
        "matching_seconds": perf_counter() - matching_started, "total_seconds": perf_counter() - started,
        "search": "exact_exhaustive_2_3_4_tuple",
        "search_space_tuples_per_side": sum(math.comb(attack_records, size) for size in (2, 3, 4)),
        "plain_graph_cache_hit": plain_graph_cache_hit, "plain_embedding_cache_hit": plain_embedding_cache_hit,
    }
