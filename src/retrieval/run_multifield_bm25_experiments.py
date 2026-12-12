# EXP-009：多字段 BM25 的字段消融与归一化融合实验。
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
import sklearn
from threadpoolctl import threadpool_limits

from src.data.data_loader import load_competition_data
from src.retrieval.multifield_bm25 import (
    apply_language_fallback,
    field_bm25,
    fuse_field_rankings,
)
from src.retrieval.retrieval_experiments import evaluate_ranking, relevant_indices
from src.retrieval.title_bm25 import Ranking, title_bm25


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_commit(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _cached(cache: Path, fingerprint: str, name: str, calculate):
    path = cache / f"{name}-{fingerprint}.npz"
    started = perf_counter()
    reused = path.is_file()

    if reused:
        with np.load(path, allow_pickle=False) as stored:
            ranking = Ranking(stored["indices"], stored["scores"])
    else:
        print(f"构建字段索引并检索：{name}", flush=True)
        ranking = calculate()
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(
                temporary,
                indices=ranking.indices,
                scores=ranking.scores,
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    return ranking, {
        "reused": reused,
        "seconds": perf_counter() - started,
        "cache_file": str(path),
    }


def _combine(
    field_rankings: dict[str, Ranking],
    weights: dict[str, float],
    topic_languages,
    content_languages,
    depth: int,
) -> Ranking:
    fused = fuse_field_rankings(field_rankings, weights, depth=depth)
    return apply_language_fallback(
        fused,
        topic_languages=topic_languages,
        content_languages=content_languages,
    )


def main(threads: int = 8, depth: int = 300, batch_size: int = 128,
         include_text: bool = True):
    if type(threads) is not int or threads <= 0:
        raise ValueError("threads 必须是正整数。")
    if type(depth) is not int or depth <= 0:
        raise ValueError("depth 必须是正整数。")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size 必须是正整数。")

    root = Path(__file__).resolve().parents[2]
    raw = root / "data" / "raw"
    started = perf_counter()

    print("加载比赛数据与固定验证划分...", flush=True)
    data = load_competition_data(
        raw,
        validation_ratio=0.2,
        random_seed=42,
    )
    dev_count = len(data.development_topic_ids)
    topic_ids = data.development_topic_ids + data.validation_topic_ids
    topic_info = data.topics_by_id.loc[topic_ids]
    content_info = data.contents

    topic_languages = topic_info["language"].to_numpy(dtype=str)
    content_languages = (
        content_info["language"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    )

    topic_fields = {
        "title": topic_info["title"].fillna("").astype(str).tolist(),
        "description": topic_info["description"].fillna("").astype(str).tolist(),
    }
    topic_fields["title_description"] = [
        f"{title}\n{description}".strip()
        for title, description in zip(
            topic_fields["title"],
            topic_fields["description"],
        )
    ]

    content_fields = {
        "title": content_info["title"].fillna("").astype(str).tolist(),
        "description": content_info["description"].fillna("").astype(str).tolist(),
        "kind": content_info["kind"].fillna("").astype(str).tolist(),
    }
    if include_text:
        content_fields["text"] = content_info["text"].fillna("").astype(str).tolist()

    content_ids = content_info["id"].astype(str).tolist()
    relevant = relevant_indices(
        data.topic_to_content_ids,
        topic_ids,
        content_ids,
    )

    # 每个字段组合独立建立 BM25 索引，避免把不同字段原始分数直接相加。
    field_specs = {
        "title_title": ("title", "title"),
        "title_description": ("title", "description"),
        "description_title": ("description", "title"),
        "description_description": ("description", "description"),
        "title_kind": ("title", "kind"),
    }
    if include_text:
        field_specs.update({
            "title_text": ("title", "text"),
            "title_description_text": ("title_description", "text"),
        })

    input_files = [
        raw / "topics.csv",
        raw / "content.csv",
        raw / "correlations.csv",
    ]
    input_sha256 = {path.name: _digest(path) for path in input_files}

    source_files = [
        Path(__file__),
        Path(__file__).with_name("multifield_bm25.py"),
        Path(__file__).with_name("title_bm25.py"),
        Path(__file__).with_name("retrieval_experiments.py"),
    ]
    source_sha256 = {path.name: _digest(path) for path in source_files}
    split = {
        "validation_ratio": 0.2,
        "random_seed": 42,
        "development_topic_count": dev_count,
        "validation_topic_count": len(topic_ids) - dev_count,
        "candidate_depth": depth,
    }
    fingerprint_payload = {
        "inputs": input_sha256,
        "sources": source_sha256,
        "split": split,
        "field_specs": field_specs,
        "batch_size": batch_size,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]

    cache = root / "data" / "processed" / "multifield_bm25_cache"
    timings = {}
    field_rankings = {}
    results = {}

    def record(name: str, ranking: Ranking):
        result = evaluate_ranking(ranking, relevant, dev_count)
        valid = (ranking.indices >= 0) & np.isfinite(ranking.scores)
        lexical_hits = valid & (ranking.scores > 0)
        result["candidate_topic_coverage"] = float(
            np.mean(np.any(lexical_hits, axis=1))
        )
        result["no_lexical_match_topic_count"] = int(
            np.count_nonzero(~np.any(lexical_hits, axis=1))
        )
        results[name] = result
        print(
            f"{name}: "
            f"Dev F2={result['development']['mean_f2']:.6f}, "
            f"Val F2={result['validation']['mean_f2']:.6f}, "
            f"Val Pool Recall={result['validation_pool_recall']:.6f}",
            flush=True,
        )

    with threadpool_limits(limits=threads):
        # 原正式标题 BM25 作为对照，保留原始回退行为。
        baseline, timings["baseline_title_bm25"] = _cached(
            cache,
            fingerprint,
            "baseline_title_bm25",
            lambda: title_bm25(
                topic_fields["title"],
                content_fields["title"],
                topic_languages,
                content_languages,
                depth=depth,
            ),
        )
        record("baseline_title_bm25", baseline)

        # 各字段单独检索，缓存可供后续权重实验复用。
        for name, (query_field, document_field) in field_specs.items():
            ranking, timing = _cached(
                cache,
                fingerprint,
                name,
                lambda q=query_field, d=document_field: field_bm25(
                    topic_fields[q],
                    content_fields[d],
                    topic_languages,
                    content_languages,
                    depth=depth,
                    batch_size=batch_size,
                ),
            )
            field_rankings[name] = ranking
            timings[name] = timing
            record(
                f"single_{name}",
                apply_language_fallback(
                    ranking,
                    topic_languages,
                    content_languages,
                ),
            )

        # 字段权重只在 Development 上选择；Validation 仅报告。
        combinations = {}

        for weight in (0.25, 0.5, 1.0):
            combinations[f"content_description_w{weight}"] = {
                "title_title": 1.0,
                "title_description": weight,
            }
            combinations[f"topic_description_w{weight}"] = {
                "title_title": 1.0,
                "description_title": weight,
            }
            combinations[f"both_description_w{weight}"] = {
                "title_title": 1.0,
                "title_description": weight,
                "description_title": weight,
                "description_description": weight * 0.5,
            }

        if include_text:
            for weight in (0.1, 0.25, 0.5):
                combinations[f"text_augmented_w{weight}"] = {
                    "title_title": 1.0,
                    "title_description": 0.5,
                    "description_title": 0.25,
                    "description_description": 0.125,
                    "title_text": weight,
                    "title_description_text": weight * 0.5,
                }

        for weight in (0.05, 0.1, 0.25):
            combinations[f"kind_augmented_w{weight}"] = {
                "title_title": 1.0,
                "title_kind": weight,
            }

        for name, weights in combinations.items():
            selected = {
                field_name: field_rankings[field_name]
                for field_name in weights
            }
            tick = perf_counter()
            fused = _combine(
                selected,
                weights,
                topic_languages,
                content_languages,
                depth,
            )
            timings[name] = {"seconds": perf_counter() - tick}
            record(name, fused)

    baseline_f2 = results["baseline_title_bm25"]["validation"]["mean_f2"]
    selected_name = max(
        results,
        key=lambda name: results[name]["development"]["mean_f2"],
    )
    selected_result = results[selected_name]
    report = {
        "experiment": "EXP-009",
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        "commit": _git_commit(root),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "processor": platform.processor(),
            "threads": threads,
        },
        "protocol": split,
        "input_sha256": input_sha256,
        "source_sha256": source_sha256,
        "cache_fingerprint": fingerprint,
        "field_specs": field_specs,
        "fusion_method": (
            "per-topic, per-field BM25 score divided by that field's top score; "
            "weighted sum over the union of field candidates"
        ),
        "fallback_policy": (
            "only after retrieval or fusion, add same-language first Content; "
            "if the language has no Content, use global first Content"
        ),
        "selected_by_development": selected_name,
        "baseline_validation_f2": baseline_f2,
        "selected_validation_f2": selected_result["validation"]["mean_f2"],
        "validation_f2_delta_vs_baseline": (
            selected_result["validation"]["mean_f2"] - baseline_f2
        ),
        "timings": timings,
        "elapsed_seconds": perf_counter() - started,
        "results": results,
    }

    output_dir = root / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"multifield_bm25_{report['run_id']}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nEXP-009 完成。")
    print(f"Development 选出的方案：{selected_name}")
    print(f"Baseline Validation F2：{baseline_f2:.6f}")
    print(
        "所选方案 Validation F2："
        f"{selected_result['validation']['mean_f2']:.6f}"
    )
    print(
        "Validation F2 差值："
        f"{report['validation_f2_delta_vs_baseline']:+.6f}"
    )
    print(f"实验报告：{report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行 EXP-009 多字段 BM25 对照实验。")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--skip-text",
        action="store_true",
        help="跳过 Content.text 索引；默认会测试正文检索。",
    )
    args = parser.parse_args()
    main(
        threads=args.threads,
        depth=args.depth,
        batch_size=args.batch_size,
        include_text=not args.skip_text,
    )
