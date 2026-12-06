from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.retrieval.embedding_config import load_embedding_config


# 生成测试用 TOML 配置文件
def _write_config(
    config_path: Path,
    batch_size: int = 8,
    model_name: str = '"fake-model"',
    model_revision: str = '"test-revision"',
    device: str = '"cpu"',
    output_dir: str = '"data/processed"',
    normalize_embeddings: str = "true",
    topic_file: str = '"topic_embeddings.npz"',
    content_file: str = '"content_embeddings.npz"'
) -> None:
    content = f"""
[model]
name = {model_name}
revision = {model_revision}
device = {device}
max_seq_length = 512

[encoding]
batch_size = {batch_size}
normalize_embeddings = {normalize_embeddings}
show_progress_bar = false
topic_prefix = "query: "
content_prefix = "passage: "

[storage]
output_dir = {output_dir}
topic_file = {topic_file}
content_file = {content_file}
"""
    config_path.write_text(content, encoding="utf-8")


# 测试正常读取配置
def test_load_embedding_config(tmp_path):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path)
    config = load_embedding_config(config_path)

    assert config.model.name == "fake-model"
    assert config.model.revision == "test-revision"
    assert config.model.device == "cpu"
    assert config.model.max_seq_length == 512
    assert config.encoding.batch_size == 8
    assert config.encoding.normalize_embeddings is True
    assert config.encoding.show_progress_bar is False
    assert config.encoding.topic_prefix == "query: "
    assert config.encoding.content_prefix == "passage: "
    assert config.storage.output_dir == "data/processed"
    assert config.storage.topic_file == "topic_embeddings.npz"
    assert config.storage.content_file == "content_embeddings.npz"


# 测试配置文件不存在
def test_missing_config_file(tmp_path):
    config_path = tmp_path / "missing.toml"
    with pytest.raises(FileNotFoundError):
        load_embedding_config(config_path)


# 测试非法批处理大小
@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size(tmp_path, batch_size):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path, batch_size=batch_size)
    with pytest.raises(ValueError, match="batch_size"):
        load_embedding_config(config_path)


# 测试非法最大输入长度
def test_invalid_max_seq_length(tmp_path):
    config_path = tmp_path / "embedding.toml"
    content = """
[model]
name = "fake-model"
revision = "test-revision"
device = "cpu"
max_seq_length = 0

[encoding]
batch_size = 8
normalize_embeddings = true
show_progress_bar = false
topic_prefix = "query: "
content_prefix = "passage: "

[storage]
output_dir = "data/processed"
topic_file = "topic_embeddings.npz"
content_file = "content_embeddings.npz"
"""
    config_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="max_seq_length"):
        load_embedding_config(config_path)


# 测试字符串字段类型错误
@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "123"),
        ("model_revision", "123"),
        ("device", "123"),
        ("output_dir", "123"),
        ("topic_file", "123")
    ]
)
def test_invalid_string_field_type(tmp_path, field, value):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path, **{field: value})
    with pytest.raises(ValueError):
        load_embedding_config(config_path)


# 测试运行设备不能为空
def test_empty_device(tmp_path):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path, device='""')
    with pytest.raises(ValueError, match="运行设备不能为空"):
        load_embedding_config(config_path)


# 测试布尔字段类型错误
def test_invalid_boolean_field_type(tmp_path):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path, normalize_embeddings="1")
    with pytest.raises(ValueError, match="normalize_embeddings"):
        load_embedding_config(config_path)


# 测试向量文件名不能包含目录路径
@pytest.mark.parametrize(
    "topic_file",
    [
        '"../topic_embeddings.npz"',
        '"folder/topic_embeddings.npz"',
        '"folder\\\\topic_embeddings.npz"'
    ]
)
def test_invalid_output_filename(tmp_path, topic_file):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path, topic_file=topic_file)
    with pytest.raises(ValueError, match="有效的 .npz 文件名"):
        load_embedding_config(config_path)


# 测试 Topic 和 Content 不能使用相同文件名
def test_duplicate_output_filenames(tmp_path):
    config_path = tmp_path / "embedding.toml"
    _write_config(
        config_path,
        topic_file='"same.npz"',
        content_file='"same.npz"'
    )
    with pytest.raises(ValueError, match="不能相同"):
        load_embedding_config(config_path)


# 测试缺少必要配置字段
def test_missing_required_field(tmp_path):
    config_path = tmp_path / "embedding.toml"
    content = """
[model]
name = "fake-model"
revision = "test-revision"
device = "cpu"
max_seq_length = 512

[encoding]
batch_size = 8
normalize_embeddings = true
show_progress_bar = false
topic_prefix = "query: "
content_prefix = "passage: "

[storage]
output_dir = "data/processed"
topic_file = "topic_embeddings.npz"
"""
    config_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="配置格式错误"):
        load_embedding_config(config_path)


# 测试配置对象创建后不能修改
def test_config_is_immutable(tmp_path):
    config_path = tmp_path / "embedding.toml"
    _write_config(config_path)
    config = load_embedding_config(config_path)
    with pytest.raises(FrozenInstanceError):
        config.model.device = "cuda"
