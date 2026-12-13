# EXP-010：复用已有检索与评估模块，比较频道隔离下的六组方案。
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from src.data.data_loader import load_competition_data
from src.data.channel_split import split_by_channel
from src.retrieval.multifield_bm25 import field_bm25, fuse_field_rankings, apply_language_fallback
from src.retrieval.retrieval_experiments import evaluate_ranking, relevant_indices
from src.retrieval.run_multifield_bm25_experiments import _digest, _git_commit
from src.retrieval.title_bm25 import Ranking, title_bm25, title_terms
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.embedding_store import load_embeddings
from src.retrieval.retrieval_experiments import same_language_dense, reciprocal_rank_fusion
from src.retrieval.experiment_reranking import pair_features, cross_fitted_ranking
from src.retrieval.learning_to_rank import union_pool, source_features, oracle_f2, cross_fitted_lambdarank, probability_cutoff


def main(threads=8, split='channel', embedding_config='configs/embedding.toml', include_text=True):
    if threads < 1:
        raise ValueError("threads 必须大于 0")
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    raw = root / "data/raw"
    data = load_competition_data(raw, validation_ratio=0.2, random_seed=42)
    ids = data.development_topic_ids + data.validation_topic_ids
    if split == 'channel':
        dev, val = split_by_channel(data.topics_by_id, ids)
    else:
        dev = np.arange(len(data.development_topic_ids))
        val = np.arange(len(dev), len(ids))
    order = np.r_[dev, val]
    ids = [ids[i] for i in order]
    topics = data.topics_by_id.loc[ids]
    contents = data.contents
    tl = topics["language"].to_numpy(dtype=str)
    cl = contents["language"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    titles = topics["title"].fillna("").astype(str).tolist()
    descriptions = topics["description"].fillna("").astype(str).tolist()
    documents = contents["title"].fillna("").astype(str).tolist()
    truth = relevant_indices(data.topic_to_content_ids, ids, contents["id"].tolist())
    n = len(dev)
    channels = topics["channel"].astype(str).str.strip().to_numpy()
    groups_dev, groups_val = set(channels[:n]), set(channels[n:])
    if split == 'channel':
        assert not groups_dev & groups_val
    results, timings = {}, {}

    def record(name, ranking, depth):
        tick = perf_counter()
        pool = Ranking(ranking.indices[:, :depth], ranking.scores[:, :depth])
        result = evaluate_ranking(pool, truth, n)
        result["development_oracle_f2"] = oracle_f2(Ranking(pool.indices[:n], pool.scores[:n]), truth[:n])
        result["validation_oracle_f2"] = oracle_f2(Ranking(pool.indices[n:], pool.scores[n:]), truth[n:])
        result["evaluation_seconds"] = perf_counter() - tick
        results[f"{name}_top{depth}"] = result
        print(name, depth, "Dev", result["development"]["mean_f2"],
              "Val", result["validation"]["mean_f2"], flush=True)

    def timed(name, fn):
        tick = perf_counter()
        result = fn()
        timings[name] = perf_counter() - tick
        return result

    with threadpool_limits(limits=threads):
        baseline = timed("raw_title", lambda: title_bm25(titles, documents, tl, cl, 300))
        for depth in (120, 300):
            record("raw_title", baseline, depth)
        del baseline
        title = timed("title_field", lambda: field_bm25(titles, documents, tl, cl, 300))
        description = timed("description_field", lambda: field_bm25(descriptions, documents, tl, cl, 300))
        normalized = timed("normalized_title", lambda: apply_language_fallback(
            fuse_field_rankings({"title": title}, {"title": 1.0}, 300), tl, cl))
        for depth in (120, 300):
            record("normalized_title", normalized, depth)
        del normalized
        # 固定 EXP-009 选出的权重，不根据新 Validation 重新选择。
        fused = timed("topic_description", lambda: apply_language_fallback(
            fuse_field_rankings({"title": title, "description": description},
                                {"title": 1.0, "description": 0.25}, 300), tl, cl))
        for depth in (120, 300):
            record("topic_description", fused, depth)

        config = load_embedding_config(root / embedding_config)
        model_dir = f"{config.model.name.replace('/', '--')}--{config.model.revision.replace('/', '--')}"
        emb_dir = root / config.storage.output_dir / "embeddings" / model_dir
        emb = load_embeddings(emb_dir, config)
        if not emb["metadata"]["normalize_embeddings"]:
            raise ValueError("需要归一化 Embedding")
        tr = {tid: i for i, tid in enumerate(emb["topic_ids"])}
        cr = {cid: i for i, cid in enumerate(emb["content_ids"])}
        queries = emb["topic_embeddings"][[tr[tid] for tid in ids]]
        vectors = emb["content_embeddings"][[cr[cid] for cid in contents["id"]]]
        del emb
        dense = timed("dense", lambda: same_language_dense(queries, vectors, tl, cl, 300))
        content_desc = contents["description"].fillna("").astype(str).tolist()
        sources = {"title": title, "topic_description": description, "dense": dense,
                   "content_description": timed("content_description", lambda: field_bm25(titles, content_desc, tl, cl, 300)),
                   "both_description": timed("both_description", lambda: field_bm25(descriptions, content_desc, tl, cl, 300))}
        if include_text:
            texts = contents["text"].fillna("").astype(str).tolist()
            sources["text"] = timed("text", lambda: field_bm25(titles, texts, tl, cl, 300))
        # 先比较宽池，再在固定300池训练，避免全量500池特征内存过高。
        broad = timed("multi_source_pool", lambda: apply_language_fallback(union_pool(sources, 500), tl, cl))
        for depth in (120, 300, 500):
            record("multi_source", broad, depth)
        qt = [set(title_terms(x)) for x in titles]
        ct = [set(title_terms(x)) for x in documents]
        parent_titles = data.topics_by_id["title"].fillna("").to_dict()
        pt = [set(title_terms(parent_titles.get(p, ""))) for p in topics["parent"]]
        # 同池对照；不使用 Validation 选择排序参数。
        pool = Ranking(broad.indices[:, :300].copy(), broad.scores[:, :300].copy())
        del broad
        features = timed("source_features", lambda: source_features(pool, sources))
        extra = timed("pair_features", lambda: pair_features(pool, dense, fused, queries, vectors, qt, ct, pt))
        features = np.concatenate((features, extra), axis=-1)
        del extra
        ranked = timed("lambdarank", lambda: cross_fitted_lambdarank(pool, features, truth[:n], channels[:n], threads))
        del features
        record("lambdarank", ranked, 300)
        # 概率校准只作为探索性组合，非严格嵌套 OOF。
        results["lambdarank_expected_f2"] = timed("probability_cutoff", lambda: probability_cutoff(ranked, truth, n, channels[:n]))
        results["lambdarank_expected_f2"]["development_pool_recall"] = results["lambdarank_top300"]["development_pool_recall"]
        results["lambdarank_expected_f2"]["validation_pool_recall"] = results["lambdarank_top300"]["validation_pool_recall"]
        embedding_hashes = {p: _digest(emb_dir / p) for p in
                            (config.storage.topic_file, config.storage.content_file, "metadata.json")}

    # 记录划分组成和跨频道共享 Content，后者不是频道划分所排除的变量。
    dev_links = set().union(*truth[:n])
    val_links = set().union(*truth[n:])
    languages = {lang: {"development": int(np.sum(tl[:n] == lang)),
                        "validation": int(np.sum(tl[n:] == lang))}
                 for lang in sorted(set(tl))}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = {
        "experiment": "EXP-015-022", "embedding_config": embedding_config, "include_text": include_text, "embedding_sha256": embedding_hashes, "run_id": stamp, "commit": _git_commit(root),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "threads": threads},
        "protocol": {"seed": 42, "target_validation_ratio": 0.2,
                     "split_candidates": 128, "development_topics": n,
                     "validation_topics": len(val), "validation_ratio": len(val)/len(ids),
                     "development_channels": sorted(groups_dev),
                     "validation_channels": sorted(groups_val),
                     "split": split, "channel_overlap": len(groups_dev & groups_val), "languages": languages,
                     "topic_order_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     "shared_labeled_content_count": len(dev_links & val_links),
                     "validation_labeled_content_count": len(val_links),
                     "field_depth": 300, "description_weight": 0.25},
        "input_sha256": {name: _digest(raw / name) for name in
                         ("topics.csv", "content.csv", "correlations.csv")},
        "source_sha256": {p: _digest(root / p) for p in (
            "src/data/channel_split.py", "src/data/data_loader.py",
            "src/retrieval/run_ltr_experiments.py", "src/retrieval/learning_to_rank.py", "src/retrieval/title_bm25.py",
            "src/retrieval/multifield_bm25.py", "src/retrieval/retrieval_experiments.py",
            "src/retrieval/threshold_experiments.py", "src/retrieval/adaptive_count.py",
            "src/retrieval/experiment_reranking.py", "src/retrieval/embedding_store.py")},
        "selected_by_development": max(results, key=lambda k: results[k]["development"]["mean_f2"]),
        "timings": timings, "results": results, "elapsed_seconds": perf_counter() - started,
    }
    directory = root / "experiments/results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ltr_{split}_{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("报告：", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--split", choices=("channel", "language"), default="channel")
    parser.add_argument("--embedding-config", default="configs/embedding.toml")
    parser.add_argument("--skip-text", action="store_true")
    args = parser.parse_args()
    main(args.threads, args.split, args.embedding_config, not args.skip_text)
