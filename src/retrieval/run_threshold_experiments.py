# 复用现有候选缓存，一次完成多组阈值实验并持久化结果
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from src.data.data_loader import load_competition_data
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.candidate_store import load_candidates
from src.retrieval.threshold_experiments import prepare, compare


def main():
    root = Path(__file__).resolve().parents[2]
    config = load_embedding_config(root / "configs/embedding.toml")
    data = load_competition_data(root / "data/raw", validation_ratio=0.2, random_seed=42)
    output = root / config.storage.output_dir
    model_dir = config.model.name.replace("/", "--") + "--" + config.model.revision.replace("/", "--")
    candidates = load_candidates(output / "candidates" / model_dir)
    languages = data.topics.set_index("id")["language"]
    # 仅统计 Development 标签的同语言比例，作为下一轮召回实验依据
    content_languages = data.contents.set_index("id")["language"].to_dict()
    topic_languages = languages.to_dict()
    same = total = 0
    for tid in data.development_topic_ids:
        for cid in data.topic_to_content_ids[tid]:
            total += 1
            same += int(topic_languages[tid] == content_languages[cid])
    print(f"Development 同语言关联比例：{same / total:.6f}", flush=True)
    start = perf_counter()
    dev = prepare(candidates, data.topic_to_content_ids, data.development_topic_ids)
    val = prepare(candidates, data.topic_to_content_ids, data.validation_topic_ids)
    results = compare(dev, val, languages.loc[data.development_topic_ids].tolist(),
                      languages.loc[data.validation_topic_ids].tolist())
    # 仅依据 Development 选择候选方案，Validation 不参与自动选择
    winner = max(results, key=lambda item: item["development"]["mean_f2"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    report = {
        "run_id": stamp, "commit": commit.stdout.strip() or None,
        "candidate_metadata": candidates["metadata"],
        "validation_ratio": 0.2, "random_seed": 42,
        "development_same_language_ratio": same / total,
        "development_topic_count": len(data.development_topic_ids),
        "validation_topic_count": len(data.validation_topic_ids),
        "elapsed_seconds": perf_counter() - start,
        "selected_by_development": winner,
        "results": results
    }
    # 小型实验报告可入库；每次运行使用独立文件名
    directory = root / "experiments" / "results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"threshold_{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in results:
        print(f"{item['method']} min={item['minimum']} Dev={item['development']['mean_f2']:.6f} "
              f"Val={item['validation']['mean_f2']:.6f}", flush=True)
    print(f"Development 选中：{winner['method']} min={winner['minimum']}")
    print(f"实验报告：{path}")


if __name__ == "__main__":
    main()
