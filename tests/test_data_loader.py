import pandas as pd
import pytest

from src.data.data_loader import load_competition_data


def create_sample_data(tmp_path):
    # 构造少量 Topic 样本，模拟真实数据结构
    topics = pd.DataFrame([
        {
            "id": "t1", "title": "Topic 1",
            "description": None, "channel": "ch1",
            "category": "source", "level": 1,
            "language": "en", "parent": None,
            "has_content": True
        },
        {
            "id": "t2", "title": "Topic 2",
            "description": None, "channel": "ch1",
            "category": "source", "level": 1,
            "language": "en", "parent": None,
            "has_content": True
        },
        {
            "id": "t3", "title": "Topic 3",
            "description": None, "channel": "ch2",
            "category": "source", "level": 2,
            "language": "en", "parent": None,
            "has_content": True
        },
        {
            "id": "t4", "title": "Topic 4",
            "description": None, "channel": "ch2",
            "category": "source", "level": 2,
            "language": "es", "parent": None,
            "has_content": True
        },
        {
            "id": "t5", "title": "Topic 5",
            "description": None, "channel": "ch3",
            "category": "source", "level": 1,
            "language": "es", "parent": None,
            "has_content": False
        },
    ])

    # 构造 Content 样本
    contents = pd.DataFrame([
        {
            "id": "c1", "title": "Content A",
            "description": None, "kind": "video",
            "text": None, "language": "en",
            "copyright_holder": None, "license": None
        },
        {
            "id": "c2", "title": "Content B",
            "description": None, "kind": "document",
            "text": "Sample text", "language": "en",
            "copyright_holder": None, "license": None
        },
        {
            "id": "c3", "title": "Content C",
            "description": None, "kind": "exercise",
            "text": None, "language": "es",
            "copyright_holder": None, "license": None
        },
    ])

    # 构造 Topic 与 Content 的关联
    correlations = pd.DataFrame([
        {"topic_id": "t1", "content_ids": "c1 c2"},
        {"topic_id": "t2", "content_ids": "c2"},
        {"topic_id": "t3", "content_ids": "c1 c3"},
        {"topic_id": "t4", "content_ids": "c3"},
    ])

    # 保存临时 CSV 文件
    topics.to_csv(tmp_path / "topics.csv", index=False)
    contents.to_csv(tmp_path / "content.csv", index=False)
    correlations.to_csv(
        tmp_path / "correlations.csv",
        index=False
    )


def test_load_data_and_relationships(tmp_path):
    # 测试数据读取和关联关系解析
    create_sample_data(tmp_path)

    data = load_competition_data(tmp_path)

    assert len(data.topics) == 5
    assert len(data.contents) == 3

    assert data.topic_to_content_ids["t1"] == ["c1", "c2"]
    assert data.topic_to_content_ids["t2"] == ["c2"]

    assert "t5" in data.unlabeled_topic_ids


def test_split_is_complete_and_disjoint(tmp_path):
    # 测试训练集和测试集没有重叠或遗漏
    create_sample_data(tmp_path)

    data = load_competition_data(tmp_path)

    train_ids = set(data.development_topic_ids)
    test_ids = set(data.validation_topic_ids)

    assert train_ids.isdisjoint(test_ids)

    assert train_ids | test_ids == set(data.labeled_topic_ids)

    assert "t5" not in train_ids
    assert "t5" not in test_ids


def test_split_is_reproducible(tmp_path):
    # 测试相同随机种子能否产生相同划分
    create_sample_data(tmp_path)

    data1 = load_competition_data(
        tmp_path,
        random_seed=42
    )

    data2 = load_competition_data(
        tmp_path,
        random_seed=42
    )

    assert data1.development_topic_ids == data2.development_topic_ids
    assert data1.validation_topic_ids == data2.validation_topic_ids


def test_unknown_content_id_raises_error(tmp_path):
    # 测试关联表引用不存在的 Content ID 时能否报错
    create_sample_data(tmp_path)

    correlations = pd.DataFrame([
        {"topic_id": "t1", "content_ids": "c999"}
    ])

    correlations.to_csv(
        tmp_path / "correlations.csv",
        index=False
    )

    with pytest.raises(ValueError):
        load_competition_data(tmp_path)


def test_unlabeled_topic_can_have_content_true(tmp_path):
    # 无公开关联标签不等于 has_content 必须为 False
    create_sample_data(tmp_path)

    topics = pd.read_csv(tmp_path / "topics.csv")

    topics.loc[topics["id"] == "t5", "has_content"] = True

    topics.to_csv(
        tmp_path / "topics.csv",
        index=False
    )

    data = load_competition_data(tmp_path)

    assert "t5" in data.unlabeled_topic_ids
