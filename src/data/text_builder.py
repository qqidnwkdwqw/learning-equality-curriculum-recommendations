# 将每一条 topic 和 content 样本的各个字段拼凑成自然语言文本

import pandas as pd

# 处理字段值：缺失值转换为空字符串，否则去掉首尾空白
def _clean_field(value)->str:
    if pd.isna(value):
        return ""
    return str(value).strip()

# 将某一行数据的所有需要的字段拼接成一个字符串
def _format_fields(
    fields: list[tuple[str,object]]
)->str:
    text_parts=[]
    # 逐个拼接字段名和字段值，拼成文本
    for field_name,value in fields:
        # 检查字段值
        value = _clean_field(value)
        # 跳过缺失或空白字段
        if not value:
            continue
        text_parts.append(f"{field_name}: {value}")
    # 用换行符拼接
    return "\n".join(text_parts)

# 获取祖先 Topic 的文本层级
def _build_topic_hierarchy(
    parent_id: object,
    topics_by_id: pd.DataFrame,
    topic_id: str
)->str:
    hierarchy=[]
    visited={topic_id}
    current_id=_clean_field(parent_id)

    # 沿 parent 向上查找，直到根节点或异常情况
    while current_id and current_id not in visited:
        visited.add(current_id)
        if current_id not in topics_by_id.index:
            break

        parent=topics_by_id.loc[current_id]
        parent_title=_clean_field(parent["title"])
        parent_description=_clean_field(parent["description"])
        ancestor_text=parent_title or parent_description

        if ancestor_text:
            hierarchy.append(ancestor_text)

        current_id=_clean_field(parent["parent"])

    # 调整为从根节点到直接父级的顺序
    hierarchy.reverse()
    return " > ".join(hierarchy)

# 构建topic文本：拼接topic的Title和Description字段
def build_topic_texts(
    topics: pd.DataFrame   
)->dict[str,str]:
     # 检查必要字段
    required_columns = ["id", "title", "description"]
    missing = set(required_columns) - set(topics.columns)

    if missing:
        raise ValueError(
            f"Topic 数据缺少字段：{sorted(missing)}"
        )

    # 建立 ID 索引，供空文本 Topic 查找祖先
    topics_by_id=None
    if "parent" in topics.columns:
        topics_by_id=topics.set_index("id",drop=False)

    topic_texts = {}
    # 逐行遍历topics，拼接形成键值对: topic_id -> 拼接文本字符串
    for row in topics.itertuples(index=False):
        topic_id=row.id
        fields=[
            ("Title",row.title),
            ("Description",row.description)
        ]
        topic_text=_format_fields(fields)

        # 仅当 Topic 自身没有有效文本时，使用祖先层级补充上下文
        if not topic_text and topics_by_id is not None:
            hierarchy=_build_topic_hierarchy(
                row.parent,
                topics_by_id,
                topic_id
            )
            if hierarchy:
                topic_text=f"Topic hierarchy: {hierarchy}"

        topic_texts[topic_id]=topic_text # type: ignore
    return topic_texts

# 构建 Content 文本
def build_content_texts(
    contents: pd.DataFrame
) -> dict[str, str]:

    # 检查必要字段
    required_columns = [
        "id", "title", "description", "kind", "text"
    ]

    missing = set(required_columns) - set(contents.columns)

    if missing:
        raise ValueError(
            f"Content 数据缺少字段：{sorted(missing)}"
        )

    content_texts = {}

    # 逐行读取 Content 数据
    for row in contents.itertuples(index=False):

        # 获取 Content ID
        content_id = row.id

        # 选择需要参与文本构建的字段
        fields = [
            ("Title", row.title),
            ("Description", row.description),
            ("Resource type", row.kind),
            ("Content", row.text)
        ]

        # 构建当前 Content 的文本
        content_texts[content_id] = _format_fields(fields) # type: ignore

    return content_texts


# 拼接优化写法
# 仅供参考的向量化写法（速度极快）
# def build_topic_texts_fast(topics: pd.DataFrame) -> dict[str, str]:
#     # 1. 批量填充 NaN 并去空格
#     t = topics["title"].fillna("").astype(str).str.strip()
#     d = topics["description"].fillna("").astype(str).str.strip()
    
#     # 2. 批量拼接 (这里需要判断如果 d 为空，就不拼接 Description)
#     # 用 numpy.where 进行条件替换
#     import numpy as np
#     texts = np.where(
#         d == "", 
#         "Title: " + t, 
#         "Title: " + t + "\nDescription: " + d
#     )
    
#     # 3. 直接生成字典返回
#     return dict(zip(topics["id"], texts))
