import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.retrieval.run_evaluation as run_evaluation


# 构造评估测试数据
@pytest.fixture
def evaluation_data():
    candidates={
        "topic_ids":["t2","t1"],
        "content_ids":["c1","c2","c3"],
        "topk_indices":np.array([
            [1,0,2],
            [2,0,1]
        ],dtype=np.int32),
        "metadata":{
            "model_name":"test/model",
            "model_revision":"test-revision",
            "max_seq_length":512,
            "normalize_embeddings":True,
            "topic_prefix":"query: ",
            "content_prefix":"passage: ",
            "top_k":3
        }
    }

    topic_to_content_ids={
        "t1":["c1"],
        "t2":["c2"]
    }

    # 只评估 t1，t2 不参与本次评估
    validation_topic_ids=["t1"]

    return candidates,topic_to_content_ids,validation_topic_ids


# 测试只评估测试集 Topic，并正确调用指标计算模块
def test_evaluate_validation_set(evaluation_data):
    candidates,topic_to_content_ids,validation_topic_ids=evaluation_data

    results=run_evaluation.evaluate_validation_set(
        candidates,
        topic_to_content_ids,
        validation_topic_ids,
        k_values=(1,2)
    )

    assert results["topic_count"]==1

    metrics=results["metrics"]

    # t1 的候选顺序为 c3、c1、c2
    assert metrics["f2@1"]==pytest.approx(0.0)
    assert metrics["f2@2"]==pytest.approx(5/6)
    assert metrics["precision@2"]==pytest.approx(0.5)
    assert metrics["recall@2"]==pytest.approx(1.0)
    assert metrics["mrr@2"]==pytest.approx(0.5)
    assert metrics["ndcg@2"]==pytest.approx(1/np.log2(3))


# 测试测试集 Topic 缺少真实关联标签
def test_missing_validation_labels(evaluation_data):
    candidates,topic_to_content_ids,validation_topic_ids=evaluation_data
    topic_to_content_ids.pop("t1")

    with pytest.raises(ValueError,match="缺少真实关联标签"):
        run_evaluation.evaluate_validation_set(
            candidates,
            topic_to_content_ids,
            validation_topic_ids,
            k_values=(1,2)
        )


# 测试测试集 Topic 不存在于候选结果中
def test_missing_validation_candidate(evaluation_data):
    candidates,topic_to_content_ids,_=evaluation_data
    topic_to_content_ids["t3"]=["c1"]

    with pytest.raises(ValueError,match="测试集 Topic 不存在于候选结果中"):
        run_evaluation.evaluate_validation_set(
            candidates,
            topic_to_content_ids,
            ["t3"],
            k_values=(1,2)
        )


# 测试候选结果与当前 Embedding 配置不一致时拒绝评估
def test_candidate_config_mismatch(evaluation_data):
    candidates,_,_=evaluation_data

    config=SimpleNamespace(
        model=SimpleNamespace(
            name="test/model",
            revision="test-revision",
            max_seq_length=512
        ),
        encoding=SimpleNamespace(
            normalize_embeddings=True,
            topic_prefix="query: ",
            content_prefix="passage: "
        )
    )

    candidates["metadata"]["topic_prefix"]="search: "

    with pytest.raises(ValueError,match="topic_prefix 与当前 Embedding 配置不一致"):
        run_evaluation._validate_candidate_config(candidates,config)


# 测试候选结果中的 Topic / Content ID 顺序必须与当前数据一致
@pytest.mark.parametrize(
    "field,ids,error",
    [
        ("topics",["t1","t2"],"Topic ID 或顺序"),
        ("contents",["c2","c1","c3"],"Content ID 或顺序")
    ]
)
def test_candidate_data_alignment_mismatch(
    evaluation_data,
    field,
    ids,
    error
):
    candidates,_,_=evaluation_data

    data=SimpleNamespace(
        topics=pd.DataFrame({"id":["t2","t1"]}),
        contents=pd.DataFrame({"id":["c1","c2","c3"]})
    )
    setattr(data,field,pd.DataFrame({"id":ids}))

    with pytest.raises(ValueError,match=error):
        run_evaluation._validate_candidate_data_alignment(
            candidates,
            data
        )


# 测试评估入口能读取候选、计算指标并保存结果
def test_main_saves_validation_metrics(tmp_path,monkeypatch,evaluation_data):
    candidates,topic_to_content_ids,validation_topic_ids=evaluation_data

    # 模拟数据加载结果
    data=SimpleNamespace(
        topics=pd.DataFrame({"id":candidates["topic_ids"]}),
        contents=pd.DataFrame({"id":candidates["content_ids"]}),
        development_topic_ids=["t2"],
        validation_topic_ids=validation_topic_ids,
        topic_to_content_ids=topic_to_content_ids
    )

    # 模拟 Embedding 配置
    config=SimpleNamespace(
        model=SimpleNamespace(
            name="test/model",
            revision="test-revision",
            max_seq_length=512
        ),
        encoding=SimpleNamespace(
            normalize_embeddings=True,
            topic_prefix="query: ",
            content_prefix="passage: "
        ),
        storage=SimpleNamespace(
            output_dir="data/processed"
        )
    )

    # 将项目根目录指向临时目录
    fake_file=tmp_path/"src"/"retrieval"/"run_evaluation.py"
    monkeypatch.setattr(run_evaluation,"__file__",str(fake_file))
    monkeypatch.setattr(run_evaluation,"K_VALUES",(1,2))

    # 替换外部数据读取，避免测试依赖真实数据集和候选文件
    monkeypatch.setattr(
        run_evaluation,
        "load_competition_data",
        lambda *args,**kwargs:data
    )
    monkeypatch.setattr(
        run_evaluation,
        "load_embedding_config",
        lambda path:config
    )

    loaded_dirs=[]
    def fake_load_candidates(candidate_dir):
        loaded_dirs.append(candidate_dir)
        return candidates

    monkeypatch.setattr(
        run_evaluation,
        "load_candidates",
        fake_load_candidates
    )

    run_evaluation.main()

    # 检查候选文件读取目录
    model_dir="test--model--test-revision"
    expected_candidate_dir=(
        tmp_path/"data"/"processed"/"candidates"/model_dir
    )
    assert loaded_dirs==[expected_candidate_dir]

    # 检查评估结果文件
    result_path=(
        tmp_path/"data"/"processed"/"evaluation"/model_dir
        /"validation_metrics.json"
    )
    assert result_path.is_file()

    with result_path.open("r",encoding="utf-8") as file:
        result_data=json.load(file)

    assert result_data["model_name"]=="test/model"
    assert result_data["model_revision"]=="test-revision"
    assert result_data["topic_count"]==1
    assert result_data["candidate_top_k"]==3
    assert result_data["k_values"]==[1,2]
    assert result_data["metrics"]["f2@2"]==pytest.approx(5/6)
