"""检查 Learning Equality 比赛数据集的字段、行数和样例。"""

import argparse
import csv
from pathlib import Path


DATA_FILES = (
    "topics.csv",
    "content.csv",
    "correlations.csv",
    "sample_submission.csv",
)


def inspect_csv(file_path: Path, preview_count: int = 3) -> None:
    """读取 CSV 并输出字段、数据量、缺失值和少量样例。"""

    print("\n" + "=" * 80)
    print(f"文件：{file_path.name}")
    print("=" * 80)

    missing_counts: dict[str, int] = {}
    preview_rows: list[dict[str, str]] = []
    row_count = 0

    # 使用 utf-8-sig 兼容带 BOM 的 CSV 文件。
    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            print("未检测到有效表头。")
            return

        print(f"字段：{reader.fieldnames}")
        missing_counts = {field: 0 for field in reader.fieldnames}

        # 完整遍历一次，统计行数和各字段缺失情况。
        for row in reader:
            row_count += 1

            for field in reader.fieldnames:
                value = row.get(field)
                if value is None or not value.strip():
                    missing_counts[field] += 1

            if len(preview_rows) < preview_count:
                preview_rows.append(row)

    print(f"数据行数：{row_count:,}")
    print("各字段缺失数量：")

    for field, count in missing_counts.items():
        print(f"  {field}: {count:,}")

    print(f"前 {len(preview_rows)} 条样例：")

    for index, row in enumerate(preview_rows, start=1):
        print(f"  样例 {index}:")
        for field, value in row.items():
            # 长文本只展示开头，避免终端输出过长。
            display_value = value if value is not None else ""
            if len(display_value) > 180:
                display_value = display_value[:180] + "..."
            print(f"    {field}: {display_value}")


def main() -> None:
    """检查比赛原始数据目录。"""

    project_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="检查 Learning Equality 比赛 CSV 数据。"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "raw",
        help="比赛原始 CSV 所在目录，默认是 data/raw。",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()

    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")

    print(f"数据目录：{data_dir}")

    missing_files = [
        name for name in DATA_FILES
        if not (data_dir / name).is_file()
    ]

    if missing_files:
        print("\n以下文件未找到：")
        for name in missing_files:
            print(f"  - {name}")

    for file_name in DATA_FILES:
        file_path = data_dir / file_name

        if file_path.is_file():
            inspect_csv(file_path)
        else:
            print(f"\n跳过：{file_path}")


if __name__ == "__main__":
    main()
