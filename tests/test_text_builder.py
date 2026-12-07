
import pandas as pd
import pytest

from src.data.text_builder import (
    build_topic_texts,
    build_content_texts
)


def test_build_topic_texts():
    # 构造 Topic 测试数据
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": "Similar Triangles",
            "description": "Learn triangle similarity."
        }
    ])

    result = build_topic_texts(topics)

    # 检查字段是否正确组合
    assert result["t1"] == (
        "Title: Similar Triangles\n"
        "Description: Learn triangle similarity."
    )


def test_topic_missing_description():
    # 测试描述缺失时是否能够正常处理
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": "Similar Triangles",
            "description": None
        }
    ])

    result = build_topic_texts(topics)

    assert result["t1"] == "Title: Similar Triangles"


def test_topic_empty_text_uses_ancestor_hierarchy():
    # 测试 Topic 自身文本为空时，按层级补充祖先标题
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": None,
            "description": None,
            "parent": "t2"
        },
        {
            "id": "t2",
            "title": "Cedec",
            "description": None,
            "parent": "t3"
        },
        {
            "id": "t3",
            "title": "Ganar - Habilidades para el Trabajo",
            "description": None,
            "parent": None
        }
    ])

    result = build_topic_texts(topics)

    assert result["t1"] == (
        "Topic hierarchy: Ganar - Habilidades para el Trabajo > Cedec"
    )


def test_topic_empty_text_uses_ancestor_description():
    # 测试祖先标题缺失时，使用祖先描述补充上下文
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": None,
            "description": None,
            "parent": "t2"
        },
        {
            "id": "t2",
            "title": None,
            "description": "Work skills",
            "parent": None
        }
    ])

    result = build_topic_texts(topics)

    assert result["t1"] == "Topic hierarchy: Work skills"


def test_topic_with_text_does_not_append_parent():
    # 测试 Topic 自身有文本时，不拼接父级信息
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": "Similar Triangles",
            "description": None,
            "parent": "t2"
        },
        {
            "id": "t2",
            "title": "Mathematics",
            "description": None,
            "parent": None
        }
    ])

    result = build_topic_texts(topics)

    assert result["t1"] == "Title: Similar Triangles"


def test_topic_empty_text_stops_on_parent_cycle():
    # 测试父级关系存在循环时，不会无限查找
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": None,
            "description": None,
            "parent": "t2"
        },
        {
            "id": "t2",
            "title": "Parent",
            "description": None,
            "parent": "t3"
        },
        {
            "id": "t3",
            "title": "Root",
            "description": None,
            "parent": "t2"
        }
    ])

    result = build_topic_texts(topics)

    assert result["t1"] == "Topic hierarchy: Root > Parent"


def test_build_content_texts():
    # 构造 Content 测试数据
    contents = pd.DataFrame([
        {
            "id": "c1",
            "title": "Similar Triangles",
            "description": "Introduction to similarity.",
            "kind": "video",
            "text": "Corresponding angles are equal."
        }
    ])

    result = build_content_texts(contents)

    # 检查所有字段是否正确组合
    assert result["c1"] == (
        "Title: Similar Triangles\n"
        "Description: Introduction to similarity.\n"
        "Resource type: video\n"
        "Content: Corresponding angles are equal."
    )


def test_content_missing_fields():
    # 测试 Content 部分字段缺失时的处理
    contents = pd.DataFrame([
        {
            "id": "c1",
            "title": "Similar Triangles",
            "description": None,
            "kind": "video",
            "text": None
        }
    ])

    result = build_content_texts(contents)

    assert result["c1"] == (
        "Title: Similar Triangles\n"
        "Resource type: video"
    )


def test_missing_required_column():
    # 测试缺少必要字段时是否能够正确报错
    topics = pd.DataFrame([
        {
            "id": "t1",
            "title": "Similar Triangles"
        }
    ])

    with pytest.raises(ValueError):
        build_topic_texts(topics)
