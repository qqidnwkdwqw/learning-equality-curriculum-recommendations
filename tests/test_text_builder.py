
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
