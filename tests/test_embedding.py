# pyright: reportArgumentType=false
import numpy as np
import pytest

import src.retrieval.embedding as embedding_module

from dataclasses import replace
from src.retrieval.embedding_config import (
    EmbeddingConfig,
    ModelSettings,
    EncodingSettings,
    StorageSettings
)

from src.retrieval.embedding import (
    load_embedding_model,
    encode_texts,
    embed_topic_texts,
    embed_content_texts
)


# 构造测试配置
@pytest.fixture
def config():
    return EmbeddingConfig(
        model=ModelSettings(
            name="fake-model",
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
            output_dir="data/processed",
            topic_file="topic_embeddings.npz",
            content_file="content_embeddings.npz"
        )
    )


# 构造模拟 Embedding 模型
class FakeEmbeddingModel:
    def __init__(self, result=None, dimension=3):
        self.device="cpu"
        self.max_seq_length=512
        self.result=result
        self.dimension=dimension
        self.last_texts=None
        self.last_options=None

    def get_embedding_dimension(self):
        return self.dimension

    def encode(
        self,
        texts,
        batch_size,
        show_progress_bar,
        convert_to_numpy,
        normalize_embeddings
    ):
        self.last_texts=texts
        self.last_options={
            "batch_size":batch_size,
            "show_progress_bar":show_progress_bar,
            "convert_to_numpy":convert_to_numpy,
            "normalize_embeddings":normalize_embeddings
        }

        if self.result is not None:
            return self.result

        return np.array(
            [[len(text),1,2] for text in texts],
            dtype=np.float64
        )


# 测试模型加载
def test_load_embedding_model(config,monkeypatch):
    captured={}

    class FakeSentenceTransformer:
        def __init__(self,name,revision,device):
            captured["name"]=name
            captured["revision"]=revision
            captured["device"]=device
            self.max_seq_length=512

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformer",
        FakeSentenceTransformer
    )

    model=load_embedding_model(config)

    assert captured["name"]=="fake-model"
    assert captured["revision"]=="test-revision"
    assert captured["device"]=="cpu"
    assert model.max_seq_length==256


# 测试传入错误的配置对象
def test_invalid_config():
    with pytest.raises(ValueError):
        load_embedding_model(None) # type: ignore


# 测试配置的最大输入长度超过模型限制
def test_model_length_limit(config,monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self,name,revision,device):
            self.max_seq_length=128

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformer",
        FakeSentenceTransformer
    )

    with pytest.raises(ValueError,match="超过模型"):
        load_embedding_model(config)


# 测试批量文本编码
def test_encode_texts(config):
    model=FakeEmbeddingModel()

    result=encode_texts(
        texts=["hello","world"],
        model=model, # type: ignore
        config=config
    )

    assert result.shape==(2,3)
    assert result.dtype==np.float32
    assert model.last_options["batch_size"]==2 # type: ignore
    assert model.last_options["show_progress_bar"] is False # type: ignore
    assert model.last_options["convert_to_numpy"] is True # type: ignore
    assert model.last_options["normalize_embeddings"] is True # type: ignore


# 测试空文本列表
def test_encode_empty_texts(config):
    model=FakeEmbeddingModel()

    result=encode_texts(
        texts=[],
        model=model,
        config=config
    )

    assert result.shape==(0,3)
    assert result.dtype==np.float32
    assert model.last_texts is None


# 测试模型无法获取有效向量维度
def test_encode_empty_texts_invalid_dimension(config):
    model=FakeEmbeddingModel(dimension=None)

    with pytest.raises(ValueError,match="向量维度"):
        encode_texts([],model,config)


# 测试输入不是列表
def test_encode_invalid_input(config):
    model=FakeEmbeddingModel()

    with pytest.raises(ValueError,match="必须是列表"):
        encode_texts(("hello","world"),model,config)


# 测试空文本或非法文本
@pytest.mark.parametrize(
    "texts",
    [
        [""],
        ["   "],
        [123]
    ]
)
def test_encode_invalid_text(config,texts):
    model=FakeEmbeddingModel()

    with pytest.raises(ValueError,match="文本为空或格式错误"):
        encode_texts(texts,model,config)


# 测试模型返回非法向量
@pytest.mark.parametrize(
    "result,error",
    [
        (np.array([1,2,3]),"二维数组"),
        (np.array([[1,2,3]]),"数量不一致"),
        (np.empty((2,0)),"维度为零"),
        (np.array([[np.nan,1,2],[1,2,3]]),"非法数值")
    ]
)
def test_invalid_embeddings(config,result,error):
    model=FakeEmbeddingModel(result=result)

    with pytest.raises(ValueError,match=error):
        encode_texts(
            texts=["hello","world"],
            model=model,
            config=config
        )


# 测试 Topic 前缀和 ID 对应关系
def test_embed_topic_texts(config):
    model=FakeEmbeddingModel()

    topic_texts={
        "t2":"Title: Geometry",
        "t1":"Title: Mathematics"
    }

    ids,embeddings=embed_topic_texts(
        topic_texts,
        model,
        config
    )

    assert ids==["t2","t1"]
    assert model.last_texts==[
        "query: Title: Geometry",
        "query: Title: Mathematics"
    ]
    assert embeddings.shape==(2,3)
    assert embeddings.dtype==np.float32


# 测试 Content 前缀和 ID 对应关系
def test_embed_content_texts(config):
    model=FakeEmbeddingModel()

    content_texts={
        "c1":"Title: Geometry",
        "c2":"Title: Algebra"
    }

    ids,embeddings=embed_content_texts(
        content_texts,
        model,
        config
    )

    assert ids==["c1","c2"]
    assert model.last_texts==[
        "passage: Title: Geometry",
        "passage: Title: Algebra"
    ]
    assert embeddings.shape==(2,3)


# 测试空字典
def test_embed_empty_dict(config):
    model=FakeEmbeddingModel()

    ids,embeddings=embed_topic_texts(
        {},
        model,
        config
    )

    assert ids==[]
    assert embeddings.shape==(0,3)


# 测试输入不是字典
def test_embed_invalid_dict(config):
    model=FakeEmbeddingModel()

    with pytest.raises(ValueError,match="必须是 ID 到文本的字典"):
        embed_topic_texts(
            ["Title: Mathematics"],
            model, # type: ignore
            config
        )


# 测试非法 ID
def test_embed_invalid_id(config):
    model=FakeEmbeddingModel()

    with pytest.raises(ValueError,match="样本 ID"):
        embed_topic_texts(
            {"":"Title: Mathematics"},
            model, # type: ignore
            config
        )


# 测试空文本
def test_embed_empty_text(config):
    model=FakeEmbeddingModel()

    with pytest.raises(ValueError,match="文本为空或格式错误"):
        embed_topic_texts(
            {"t1":"   "},
            model,
            config
        )
