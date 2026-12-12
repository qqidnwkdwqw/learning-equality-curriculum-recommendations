# 将已校准的 BM25 源码和元数据打包为 Kaggle 输入 Dataset。
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = (
    ROOT_DIR / "data" / "processed" / "submission"
    / "title_bm25_top120" / "submission_metadata.json"
)
DEFAULT_OUTPUT = ROOT_DIR / "data" / "processed" / "kaggle_bundle"
REQUIRED_INPUTS = (
    "topics.csv",
    "content.csv",
    "correlations.csv",
    "sample_submission.csv"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True, stderr=subprocess.STDOUT
    ).strip()


def _validate_inputs(root: Path, metadata_path: Path) -> tuple[dict, str]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到校准元数据：{metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("retrieval_method") != "same_language_title_bm25":
        raise ValueError("校准元数据不是同语言标题 BM25。")
    if metadata.get("candidate_top_k") != 120:
        raise ValueError("当前 Kaggle Bundle 只接受 Top-120 校准结果。")
    if metadata.get("min_candidates") != 1:
        raise ValueError("校准元数据必须设置 min_candidates=1。")
    if metadata.get("max_candidates") != 120:
        raise ValueError("校准元数据必须设置 max_candidates=120。")

    selection = metadata.get("selection", {})
    if selection.get("method") not in {"relative", "fixed"}:
        raise ValueError("selection.method 必须是 relative 或 fixed。")
    parameter = selection.get("parameter")
    if isinstance(parameter, bool) or not isinstance(parameter, (int, float)):
        raise ValueError("selection.parameter 必须是数值。")

    for split in ("development_metrics", "validation_metrics"):
        split_metrics = metadata.get(split)
        if not isinstance(split_metrics, dict):
            raise ValueError(f"校准元数据缺少 {split}。")
        if split_metrics.get("zero_prediction_topic_count") != 0:
            raise ValueError(f"{split} 必须记录 zero_prediction_topic_count=0。")
        if split_metrics.get("zero_prediction_ratio") != 0:
            raise ValueError(f"{split} 必须记录 zero_prediction_ratio=0。")

    root = root.resolve()
    current_commit = _git(root, "rev-parse", "HEAD")
    metadata_commit = metadata.get("code_commit")
    if not metadata_commit or metadata_commit != current_commit:
        raise ValueError(
            "校准元数据的 code_commit 与当前 HEAD 不一致；"
            "请先同步代码并重新运行 build_submission。"
        )

    if _git(root, "status", "--porcelain"):
        raise ValueError("Git 工作区不干净；请先处理本地改动，再打包。")

    raw_dir = root / "data" / "raw"
    expected_hashes = metadata.get("input_sha256", {})
    for filename in REQUIRED_INPUTS:
        path = raw_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少校准输入文件：{path}")
        expected = expected_hashes.get(filename)
        if not expected or _sha256(path) != expected:
            raise ValueError(f"{filename} 与本次校准元数据的 SHA-256 不一致。")

    if not (root / "src" / "retrieval" / "kaggle_inference.py").is_file():
        raise FileNotFoundError("缺少 src/retrieval/kaggle_inference.py。")
    if not (root / "src" / "retrieval" / "title_bm25.py").is_file():
        raise FileNotFoundError("缺少 src/retrieval/title_bm25.py。")

    return metadata, current_commit


def prepare_bundle(
    root: Path = ROOT_DIR,
    metadata_path: Path = DEFAULT_METADATA,
    output_dir: Path = DEFAULT_OUTPUT
) -> Path:
    root = Path(root).resolve()
    metadata_path = Path(metadata_path).resolve()
    output_dir = Path(output_dir).resolve()

    metadata, commit = _validate_inputs(root, metadata_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kaggle_bundle_", dir=output_dir) as temp:
        staging = Path(temp) / "bundle"
        shutil.copytree(
            root / "src",
            staging / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        shutil.copy2(metadata_path, staging / "submission_metadata.json")

        source_hashes = {
            path.relative_to(staging).as_posix(): _sha256(path)
            for path in sorted((staging / "src").rglob("*.py"))
        }
        manifest = {
            "bundle_version": 1,
            "code_commit": commit,
            "retrieval_method": metadata["retrieval_method"],
            "candidate_top_k": metadata["candidate_top_k"],
            "selection": metadata["selection"],
            "metadata_sha256": _sha256(staging / "submission_metadata.json"),
            "source_file_count": len(source_hashes),
            "source_sha256": source_hashes
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        (staging / "README.txt").write_text(
            "Learning Equality BM25 inference bundle. "
            "Contains project src/, calibrated submission_metadata.json and manifest.json. "
            "No training correlations, embeddings, cached candidates or raw competition data.\n",
            encoding="utf-8"
        )

        archive_path = output_dir / "kaggle_source_bundle.zip"
        temporary_archive = output_dir / "kaggle_source_bundle.tmp.zip"
        with zipfile.ZipFile(
            temporary_archive, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(staging).as_posix())
        temporary_archive.replace(archive_path)

    print(f"Bundle：{archive_path}")
    print(f"大小：{archive_path.stat().st_size / (1024 * 1024):.2f} MiB")
    print(f"代码 Commit：{commit}")
    print(f"源码文件数：{manifest['source_file_count']}")
    print(f"Development F2：{metadata['development_metrics']['mean_f2']:.6f}")
    print(f"Validation F2：{metadata['validation_metrics']['mean_f2']:.6f}")
    print(f"Validation 零预测 Topic：{metadata['validation_metrics']['zero_prediction_topic_count']}")
    return archive_path


def main():
    parser = argparse.ArgumentParser(
        description="Package the calibrated BM25 source for Kaggle Notebook input."
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prepare_bundle(ROOT_DIR, args.metadata, args.output_dir)


if __name__ == "__main__":
    main()
