
import json
from dataclasses import replace
import numpy as np
import pytest

from src.retrieval.embedding_config import (
    EmbeddingConfig,
    ModelSettings,
    EncodingSettings,
    StorageSettings
)

from src.retrieval.embedding_store import (
    save_embeddings,
    load_embeddings
)


# 构造测试配置
@pytest.fixture
def config(tmp_path):
    return EmbeddingConfig(
        model=ModelSettings(
            name="intfloat/multilingual-e5-small",
            revision="test-revision",
            device="cpu",
            max_seq_length=256
        ),
        encoding=EncodingSettings(
            batch_size=2,
            normalize_embeddings=True,
            show_progress_bar=False,
            topic_prefix="query: ",
            content_prefix="passage: "
        ),
        storage=StorageSettings(
            output_dir=str(tmp_path/"processed"),
            topic_file="topics.npz",
            content_file="contents.npz"
        )
    )


# 构造测试向量
@pytest.fixture
def embedding_data():
    topic_ids=["t1","t2"]
    topic_embeddings=np.array([
        [0.1,0.2,0.3],
        [0.4,0.5,0.6]
    ])

    content_ids=["c1","c2","c3"]
    content_embeddings=np.array([
        [0.2,0.3,0.4],
        [0.5,0.6,0.7],
        [0.8,0.9,1.0]
    ])

    return (
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings
    )


# 测试保存和目录创建
def test_save_embeddings(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    assert output_dir.exists()
    assert output_dir.name=="intfloat--multilingual-e5-small--test-revision"
    assert (output_dir/"topics.npz").is_file()
    assert (output_dir/"contents.npz").is_file()
    assert (output_dir/"metadata.json").is_file()


# 测试保存后能否正确读取
def test_load_embeddings(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    data=load_embeddings(output_dir,config)

    # 检查 ID 是否对应
    assert data["topic_ids"]==topic_ids
    assert data["content_ids"]==content_ids

    # 检查矩阵是否一致
    np.testing.assert_array_equal(
        data["topic_embeddings"],
        topic_embeddings.astype(np.float32)
    )
    np.testing.assert_array_equal(
        data["content_embeddings"],
        content_embeddings.astype(np.float32)
    )

    # 检查元数据
    assert data["metadata"]["model_name"]==config.model.name
    assert data["metadata"]["model_revision"]==config.model.revision
    assert data["metadata"]["dimension"]==3
    assert data["metadata"]["topic_count"]==2
    assert data["metadata"]["content_count"]==3


# 测试重复 ID
def test_duplicate_ids(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data
    topic_ids=["t1","t1"]

    with pytest.raises(ValueError,match="重复 ID"):
        save_embeddings(
            topic_ids,
            topic_embeddings,
            content_ids,
            content_embeddings,
            config
        )


# 测试 ID 数量和向量数量不一致
def test_invalid_embedding_count(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    topic_embeddings=topic_embeddings[:1]

    with pytest.raises(ValueError,match="数量与向量数量不一致"):
        save_embeddings(
            topic_ids,
            topic_embeddings,
            content_ids,
            content_embeddings,
            config
        )


# 测试 Topic 和 Content 向量维度不一致
def test_different_embedding_dimensions(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    content_embeddings=np.ones((3,4))

    with pytest.raises(ValueError,match="向量维度不一致"):
        save_embeddings(
            topic_ids,
            topic_embeddings,
            content_ids,
            content_embeddings,
            config
        )


# 测试 Embedding 中存在非法数值
def test_invalid_embedding_values(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    topic_embeddings[0,0]=np.nan

    with pytest.raises(ValueError,match="非法数值"):
        save_embeddings(
            topic_ids,
            topic_embeddings,
            content_ids,
            content_embeddings,
            config
        )


# 测试读取不存在的目录
def test_missing_embedding_directory(config,tmp_path):
    with pytest.raises(FileNotFoundError):
        load_embeddings(tmp_path/"missing",config)


# 测试缺少元数据文件
def test_missing_metadata(config,tmp_path):
    model_dir=tmp_path/"model"
    model_dir.mkdir()

    with pytest.raises(FileNotFoundError,match="元数据文件"):
        load_embeddings(model_dir,config)


# 测试缺少向量文件
def test_missing_embedding_file(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    (output_dir/"contents.npz").unlink()

    with pytest.raises(FileNotFoundError,match="找不到向量文件"):
        load_embeddings(output_dir,config)


# 测试元数据中的向量数量不一致
def test_metadata_count_mismatch(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    metadata_path=output_dir/"metadata.json"

    with metadata_path.open("r",encoding="utf-8") as file:
        metadata=json.load(file)

    metadata["topic_count"]=100

    with metadata_path.open("w",encoding="utf-8") as file:
        json.dump(metadata,file)

    with pytest.raises(ValueError,match="Topic 数量不一致"):
        load_embeddings(output_dir,config)



# 测试读取向量时检查影响编码结果的配置是否一致
@pytest.mark.parametrize(
    "section,field,value",
    [
        ("model","max_seq_length",128),
        ("encoding","normalize_embeddings",False),
        ("encoding","topic_prefix","search: "),
        ("encoding","content_prefix","document: ")
    ]
)
def test_encoding_config_mismatch(
    config,
    embedding_data,
    section,
    field,
    value
):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    section_config=getattr(config,section)
    changed_section=replace(section_config,**{field:value})
    changed_config=replace(config,**{section:changed_section})

    with pytest.raises(
        ValueError,
        match=f"元数据中的 {field} 与当前配置不一致"
    ):
        load_embeddings(output_dir,changed_config)


# 测试模型名称不一致
def test_model_name_mismatch(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    metadata_path=output_dir/"metadata.json"

    with metadata_path.open("r",encoding="utf-8") as file:
        metadata=json.load(file)

    metadata["model_name"]="another/model"

    with metadata_path.open("w",encoding="utf-8") as file:
        json.dump(metadata,file)

    with pytest.raises(ValueError,match="模型名称与当前配置不一致"):
        load_embeddings(output_dir,config)


# 测试模型版本不一致
def test_model_revision_mismatch(config,embedding_data):
    topic_ids,topic_embeddings,content_ids,content_embeddings=embedding_data

    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    metadata_path=output_dir/"metadata.json"

    with metadata_path.open("r",encoding="utf-8") as file:
        metadata=json.load(file)

    metadata["model_revision"]="another-revision"

    with metadata_path.open("w",encoding="utf-8") as file:
        json.dump(metadata,file)

    with pytest.raises(ValueError,match="模型版本与当前配置不一致"):
        load_embeddings(output_dir,config)
