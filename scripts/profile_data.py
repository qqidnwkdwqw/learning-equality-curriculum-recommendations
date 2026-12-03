"""分析比赛数据之间的关联、语言分布和标注规模。"""

import argparse
import csv
from collections import Counter
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    """读取 CSV，统一处理 UTF-8 BOM。"""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def show_counter(title: str, counter: Counter, limit: int = 15) -> None:
    """按数量降序展示统计结果。"""
    print(f"\n{title}")
    for key, count in counter.most_common(limit):
        print(f"  {key}: {count:,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="分析 Topics、Content 与 Correlations 的数据关系。"
    )
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "raw",
        help="比赛原始数据目录。",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser().resolve()

    topics = read_csv(data_dir / "topics.csv")
    contents = read_csv(data_dir / "content.csv")
    correlations = read_csv(data_dir / "correlations.csv")

    topic_map = {row["id"]: row for row in topics}
    content_map = {row["id"]: row for row in contents}

    # 解析每个主题对应的正确内容 ID。
    topic_to_contents: dict[str, list[str]] = {}
    all_linked_content_ids = set()

    for row in correlations:
        content_ids = row["content_ids"].split()
        topic_to_contents[row["topic_id"]] = content_ids
        all_linked_content_ids.update(content_ids)

    train_topic_ids = set(topic_to_contents)
    missing_topic_ids = train_topic_ids - topic_map.keys()
    missing_content_ids = all_linked_content_ids - content_map.keys()

    print("=" * 72)
    print("数据关系概览")
    print("=" * 72)
    print(f"Topics 行数：{len(topics):,}")
    print(f"Content 行数：{len(contents):,}")
    print(f"Correlations 行数：{len(correlations):,}")
    print(f"Correlations 中不同 Topic 数：{len(train_topic_ids):,}")
    print(f"Correlations 中不同 Content 数：{len(all_linked_content_ids):,}")
    print(f"关联记录引用了不存在的 Topic 数：{len(missing_topic_ids):,}")
    print(f"关联记录引用了不存在的 Content 数：{len(missing_content_ids):,}")

    # 统计每个 Topic 对应的正确 Content 数量。
    counts = [len(ids) for ids in topic_to_contents.values()]
    counts_sorted = sorted(counts)

    def percentile(values: list[int], fraction: float) -> int:
        if not values:
            return 0
        index = round((len(values) - 1) * fraction)
        return values[index]

    print("\n每个 Topic 对应的 Content 数量")
    print(f"  最少：{min(counts):,}")
    print(f"  中位数：{percentile(counts_sorted, 0.50):,}")
    print(f"  P90：{percentile(counts_sorted, 0.90):,}")
    print(f"  P95：{percentile(counts_sorted, 0.95):,}")
    print(f"  最多：{max(counts):,}")
    print(f"  平均：{sum(counts) / len(counts):.2f}")

    topic_language_counts = Counter(
        topic_map[topic_id]["language"]
        for topic_id in train_topic_ids
        if topic_id in topic_map
    )
    content_language_counts = Counter(row["language"] for row in contents)

    show_counter("训练 Topic 的语言分布（前 20）", topic_language_counts, 20)
    show_counter("Content 的语言分布（前 20）", content_language_counts, 20)

    # 统计真实标注关联中 Topic 与 Content 的语言关系。
    same_language = 0
    different_language = 0
    missing_language = 0

    for topic_id, content_ids in topic_to_contents.items():
        topic = topic_map.get(topic_id)
        if topic is None:
            missing_language += len(content_ids)
            continue

        for content_id in content_ids:
            content = content_map.get(content_id)
            if content is None:
                missing_language += 1
            elif topic["language"] == content["language"]:
                same_language += 1
            else:
                different_language += 1

    total_language_pairs = same_language + different_language
    print("\n真实标注关联中的语言匹配情况")
    print(f"  Topic-Content 同语言关联数：{same_language:,}")
    print(f"  Topic-Content 跨语言关联数：{different_language:,}")
    print(f"  缺少对应记录的关联数：{missing_language:,}")
    if total_language_pairs:
        print(
            "  同语言比例："
            f"{same_language / total_language_pairs:.2%}"
        )

    # 分析 Content 类型与正文缺失的关系。
    kind_counts = Counter(row["kind"] for row in contents)
    kind_text_missing = Counter(
        row["kind"]
        for row in contents
        if not row["text"].strip()
    )
    show_counter("Content 资源类型分布", kind_counts, 30)

    print("\n不同资源类型的正文缺失情况")
    for kind, total in kind_counts.most_common(30):
        missing = kind_text_missing[kind]
        print(f"  {kind}: {missing:,}/{total:,} ({missing / total:.2%})")

    # 统计 has_content 在全部主题和训练主题中的分布。
    show_counter(
        "全部 Topic 的 has_content 分布",
        Counter(row["has_content"] for row in topics),
    )
    show_counter(
        "训练 Topic 的 has_content 分布",
        Counter(
            topic_map[topic_id]["has_content"]
            for topic_id in train_topic_ids
            if topic_id in topic_map
        ),
    )

    print("\n统计完成。以上结果用于决定候选过滤和文本字段策略。")


if __name__ == "__main__":
    main()
