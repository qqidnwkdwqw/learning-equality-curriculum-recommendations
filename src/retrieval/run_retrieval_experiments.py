# 复用全局候选和 Embedding，独立保存召回对照与缓存。
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from src.data.data_loader import load_competition_data
from src.retrieval.candidate_store import load_candidates
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.embedding_store import load_embeddings
from src.retrieval.experiment_reranking import cross_fitted_ranking, pair_features
from src.retrieval.retrieval_experiments import (
    Ranking, evaluate_ranking, hierarchy_vectors, reciprocal_rank_fusion,
    relevant_indices, rerank, same_language_dense, title_bm25, title_overlap, title_terms,
)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cached(cache, fingerprint, name, calculate):
    path = cache / f"{name}-{fingerprint}.npz"
    started = perf_counter()
    reused = path.is_file()
    if reused:
        with np.load(path, allow_pickle=False) as data:
            ranking = Ranking(data["indices"], data["scores"])
    else:
        print(f"计算 {name} ...", flush=True)
        ranking = calculate()
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez(temporary, indices=ranking.indices, scores=ranking.scores)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return ranking, {"reused": reused, "seconds": perf_counter() - started}


def main(threads=8, rerank_depth=60, rerank_pools=("rrf",)):
    root = Path(__file__).resolve().parents[2]
    config = load_embedding_config(root / "configs/embedding.toml")
    model_dir = f"{config.model.name.replace('/', '--')}--{config.model.revision.replace('/', '--')}"
    output = root / config.storage.output_dir
    candidate_dir = output / "candidates" / model_dir
    embedding_dir = output / "embeddings" / model_dir
    raw = root / "data/raw"
    started = perf_counter()
    data = load_competition_data(raw, validation_ratio=0.2, random_seed=42)
    cached = load_candidates(candidate_dir)
    embeddings = load_embeddings(embedding_dir, config)
    if not embeddings["metadata"]["normalize_embeddings"]:
        raise ValueError("召回对照需要已归一化的向量。")

    dev_count = len(data.development_topic_ids)
    topic_ids = data.development_topic_ids + data.validation_topic_ids
    content_ids = cached["content_ids"]
    topic_info = data.topics_by_id.loc[topic_ids]
    content_info = data.contents_by_id.loc[content_ids]
    topic_languages = topic_info["language"].to_numpy(dtype=str)
    content_languages = content_info["language"].fillna("").str.strip().to_numpy(dtype=str)
    topic_titles = topic_info["title"].fillna("").tolist()
    content_titles = content_info["title"].fillna("").tolist()
    topic_rows = {tid: i for i, tid in enumerate(embeddings["topic_ids"])}
    content_rows = {cid: i for i, cid in enumerate(embeddings["content_ids"])}
    base_rows = {tid: i for i, tid in enumerate(cached["topic_ids"])}
    queries = embeddings["topic_embeddings"][[topic_rows[tid] for tid in topic_ids]]
    contents = embeddings["content_embeddings"][[content_rows[cid] for cid in content_ids]]
    parent_by_id = data.topics_by_id["parent"].dropna().to_dict()
    rows = [base_rows[tid] for tid in topic_ids]
    baseline = Ranking(cached["topk_indices"][rows], cached["topk_scores"][rows])
    depth = baseline.indices.shape[1]
    if not 1 <= rerank_depth <= depth:
        raise ValueError(f"重排深度必须在 1 到 {depth} 之间。")
    relevant = relevant_indices(data.topic_to_content_ids, topic_ids, content_ids)
    candidate_metadata = cached["metadata"]
    del cached, content_info

    input_files = [
        *(raw / name for name in ("topics.csv", "content.csv", "correlations.csv")),
        candidate_dir / "candidates.npz", embedding_dir / config.storage.topic_file,
        embedding_dir / config.storage.content_file,
    ]
    digests = {path.name: _digest(path) for path in input_files}
    split = {"random_seed": 42, "validation_ratio": 0.2, "depth": depth}
    kernel = _digest(Path(__file__).with_name("retrieval_experiments.py"))
    key = {"inputs": digests, "split": split, "kernel": kernel, "threads": threads,
           "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
    cache = output / "retrieval_experiments" / model_dir
    timings = {}
    results = {}

    def record(name, ranking):
        start = perf_counter()
        results[name] = evaluate_ranking(ranking, relevant, dev_count)
        results[name]["evaluation_seconds"] = perf_counter() - start
        result = results[name]
        print(f"{name} Dev={result['development']['mean_f2']:.6f} "
              f"Val={result['validation']['mean_f2']:.6f} "
              f"Pool Recall={result['validation_pool_recall']:.6f}", flush=True)

    def dense_search(vectors):
        return same_language_dense(vectors, contents, topic_languages, content_languages, depth)

    def dense_hierarchy():
        vectors = hierarchy_vectors(embeddings["topic_embeddings"], topic_rows, parent_by_id, topic_ids)
        return dense_search(vectors)

    record("global_dense", baseline)
    del baseline
    with threadpool_limits(limits=threads):
        dense, timings["same_language_dense"] = _cached(
            cache, fingerprint, "same_language_dense", lambda: dense_search(queries)
        )
        record("same_language_dense", dense)
        hierarchy, timings["same_language_hierarchy"] = _cached(
            cache, fingerprint, "same_language_hierarchy", dense_hierarchy
        )
        record("same_language_hierarchy", hierarchy)
        del embeddings
        dense_name = max(("same_language_dense", "same_language_hierarchy"),
                         key=lambda name: results[name]["development"]["mean_f2"])
        source = dense if dense_name == "same_language_dense" else hierarchy
        del dense, hierarchy

        started_title = perf_counter()
        topic_terms = [set(title_terms(title)) for title in topic_titles]
        content_terms = [set(title_terms(title)) for title in content_titles]
        overlap = title_overlap(topic_terms, content_terms, source.indices)
        for weight in (0.02, 0.05):
            record(f"title_match_{weight}", rerank(source, source.scores + weight * overlap))
        del overlap
        timings["title_match_seconds"] = perf_counter() - started_title

        sparse, timings["title_bm25"] = _cached(
            cache, fingerprint, "title_bm25",
            lambda: title_bm25(topic_titles, content_titles, topic_languages, content_languages, depth)
        )
        record("title_bm25", sparse)
        best_fusion = None
        fusion_name = None
        for weight in (0.25, 0.5, 1.0):
            tick = perf_counter()
            fusion = reciprocal_rank_fusion(source, sparse, weight, depth)
            name = f"rrf_{weight}"
            timings[name] = perf_counter() - tick
            record(name, fusion)
            if fusion_name is None or results[name]["development"]["mean_f2"] > results[fusion_name]["development"]["mean_f2"]:
                fusion_name = name
                best_fusion = fusion

        titles_by_id = data.topics_by_id["title"].fillna("").to_dict()
        parent_terms = [set(title_terms(titles_by_id.get(parent_by_id.get(tid), ""))) for tid in topic_ids]
        groups = topic_info["channel"].fillna("").to_numpy(dtype=str)[:dev_count]
        pool_sources = {"rrf": best_fusion, "bm25": sparse}
        for pool_name in rerank_pools:
            tick = perf_counter()
            ranked = pool_sources[pool_name]
            pool = Ranking(ranked.indices[:, :rerank_depth], ranked.scores[:, :rerank_depth])
            record(f"{pool_name}_same_pool_top{rerank_depth}", pool)
            features = pair_features(pool, source, sparse, queries, contents,
                                     topic_terms, content_terms, parent_terms)
            reranked = cross_fitted_ranking(pool, features, relevant[:dev_count], groups)
            name = f"supervised_{pool_name}_top{rerank_depth}"
            record(name, reranked)
            timings[f"{name}_seconds"] = perf_counter() - tick
            del features, reranked

    dev_languages = topic_languages[:dev_count]
    same_language = sum(np.count_nonzero(content_languages[list(truth)] == language)
                        for truth, language in zip(relevant[:dev_count], dev_languages))
    links = sum(map(len, relevant[:dev_count]))
    preferred = max(results, key=lambda name: results[name]["development"]["mean_f2"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = {
        "run_id": stamp,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                        "processor": platform.processor(), "threads": threads},
        "candidate_metadata": candidate_metadata,
        "input_sha256": digests,
        "split": split,
        "development_topic_count": dev_count,
        "validation_topic_count": len(topic_ids) - dev_count,
        "development_same_language_links": int(same_language),
        "development_total_links": links,
        "development_same_language_ratio": same_language / links,
        "dense_source_selected_by_development": dense_name,
        "fusion_source_selected_by_development": fusion_name,
        "rerank_depth": rerank_depth,
        "rerank_pools": rerank_pools,
        "selected_by_development": preferred,
        "timings": timings,
        "elapsed_seconds": perf_counter() - started,
        "results": results,
    }
    directory = root / "experiments" / "results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"retrieval_{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    print(f"Development 选中：{preferred}。报告：{path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行独立召回与重排对照。")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rerank-depth", type=int, default=60)
    parser.add_argument("--rerank-pools", nargs="+", choices=("rrf", "bm25"), default=("rrf",))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads 必须大于 0")
    main(args.threads, args.rerank_depth, tuple(dict.fromkeys(args.rerank_pools)))
