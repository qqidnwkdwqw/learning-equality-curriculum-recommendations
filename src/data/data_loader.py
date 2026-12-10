from dataclasses import dataclass
from pathlib import Path
import numpy as np 
import pandas as pd 

@dataclass 
class CompetitionData:
     # 原始 Topic 和 Content 数据
    topics: pd.DataFrame
    contents: pd.DataFrame
    # 以 ID 为索引的数据表，方便后续快速查询
    topics_by_id: pd.DataFrame
    contents_by_id: pd.DataFrame
    # topic id 和 content id 映射字典
    topic_to_content_ids: dict[str,list[str]]
    # correlations 中存在的topic的id列表
    labeled_topic_ids: list[str]
    # correlations 中不存在的topic的id列表
    unlabeled_topic_ids: list[str]
    # development 和 validation 的 Topic ID 列表
    development_topic_ids: list[str]
    validation_topic_ids: list[str]

# 校验 CSV 文件是否缺少必要的列（特征）
def _validate_columns(
    dataframe: pd.DataFrame, # 数据表
    required_columns: list[str], # 必要的特征字段名
    filename: str  # CSV文件名
)->None:
    missing=set(required_columns)-set(dataframe.columns)  # 缺失的特征
    if missing:
        raise ValueError(
            f"{filename}缺少字段：{sorted(missing)}"
        )

# ID 校验
def _validate_ids(
    dataframe: pd.DataFrame,
    column: str,  # 某一列的列名,这里校验id就传id列列名
    filename: str
)->None:
    # id列都不能缺失
    if dataframe[column].isna().any():
        raise ValueError(
            f"{filename}的{column}字段存在缺失值"
        )
    # 统一转换为字符串，并清除首尾空格
    dataframe[column]=dataframe[column].astype(str).str.strip()
    # 检查是否存在id为空
    if dataframe[column].eq("").any():
        raise ValueError(
            f"{filename}的{column}存在空ID"
        )
    # duplicated() 方法检查是否有重复id
    if dataframe[column].duplicated().any():
        raise ValueError(
            f"{filename}的{column}存在重复ID"
        )

# 处理 topic 的 has_content 字段，只接受严格的 True 和 False （数据集已经是，但还是进行校验）
def _normalize_has_content(
    topics: pd.DataFrame
)->None:
    # has_content 缺失值校验
    if topics["has_content"].isna().any():
        raise ValueError(
            "topics.csv 的 has_content 存在缺失值"
        )
    # has_content 统一转换成小写字符串
    values=topics["has_content"].astype(str).str.strip().str.lower()
    # 只接受 true 和 false 两种取值
    invalid=~values.isin(["true","false"])
    if invalid.any():
        raise ValueError(
            "has_content 存在非法取值："
            f"{values[invalid].unique().tolist()}"
        )
    # 将字符串统一转换为真正的python布尔值
    topics["has_content"]=values.map({
        "true":True,
        "false":False
    })


# 把 correlations.csv中的 topic 和 content 的对应关系转换为python字典
def _parse_correlations(
    correlations: pd.DataFrame,
    topic_ids: set[str],  # topics.csv中的全部topic_id
    content_ids: set[str]
) -> dict[str, list[str]]:
    _validate_columns(
        correlations,
        ["topic_id","content_ids"],
        "correlations.csv"
    )
    _validate_ids(
        correlations,
        "topic_id",
        "correlations.csv"
    )
    topic_to_content_ids={}
    # 逐行遍历 correlations ，解析每一条 Topic 与 Content 的关联关系
    for row in correlations.itertuples(index=False):
        topic_id=row.topic_id  # 获取该行topic_id
        # 检查改topic_id是否对应content_id
        if pd.isna(row.content_ids):
            raise ValueError(
                f"Topic {topic_id} 的 Content 关联缺失"
            )
        # 将 content_ids 分割为多个字符串，组合成一个字符串列表
        content_list=str(row.content_ids).split()
        # 不允许一条关联记录中重复出现相同 Content ID
        if len(content_list)!=len(set(content_list)):
            raise ValueError(
                f"Topic {topic_id} 存在重复 Content ID"
            )
        # correlations中存在的topic_id都必须对应content_id
        if not content_list:
            raise ValueError(
                f"Topic {topic_id} 没有关联 Content"
            )
        # 检查 Topic ID 是否存在于 topics.csv
        if topic_id not in topic_ids:
            raise ValueError(
                f"找不到 Topic ID：{topic_id}"
            )

        # 检查关联的 Content ID 是否全部存在
        unknown_ids = set(content_list) - content_ids
        if unknown_ids:
            raise ValueError(
                f"Topic {topic_id} 引用了不存在的 Content："
                f"{sorted(unknown_ids)[:5]}"
            )

        # 保存对应关系字典
        topic_to_content_ids[topic_id]=content_list
    return topic_to_content_ids

# 按照不同语种划分 development 和 validation（样本数大于1的语种尽量分布在两个集合中）
def _split_topics_by_language(
    topics: pd.DataFrame,
    labeled_topic_ids: list[str],  # 有标签的topic_id
    validation_ratio: float =0.2,  
    random_seed: int = 42
)-> tuple[list[str],list[str]]:
    if not 0<validation_ratio<1:
        raise ValueError(
            "validation_ratio 必须在 0 和 1 之间"
        )
    # 创建随机数生成器，保证划分结果可以复现
    rng = np.random.default_rng(random_seed)
    # 只考虑有标签的topic_id
    labeled_topics=topics[topics["id"].isin(labeled_topic_ids)]
    development_ids = []  # 训练集
    validation_ids = []  # 验证集

    # 按语种划分(第一个量表示对应语言，用不上故写为_,第二个量group为该语言对应的所有条目，依旧为pandas.DataFrame)
    for _,group in labeled_topics.groupby("language",sort=True):
        ids=group["id"].tolist()
        # 随机打乱，避免原始数据排列顺序造成影响
        rng.shuffle(ids)
        count=len(ids)
        # 若某种语言只有一个样本，则直接加入训练集
        if count==1:
            development_ids.extend(ids)
            continue
        # 验证集样本数
        validation_count=round(count*validation_ratio)
        # 规定 development 和 validation 至少各有一个样本
        validation_count=max(1,validation_count)  # 验证集下限为1
        validation_count=min(count-1,validation_count)  # 验证集上限为count-1

        validation_ids.extend(ids[:validation_count])  # 验证集
        development_ids.extend(ids[validation_count:])

    # development 和 validation 分别再次打乱，避免最终 ID 列表按语言排列
    rng.shuffle(development_ids)
    rng.shuffle(validation_ids)

    return development_ids,validation_ids

def load_competition_data(
    data_dir: str | Path ="data/raw",  # 数据集所在目录
    validation_ratio: float =0.2,
    random_seed: int =42
)->CompetitionData:
    # 将数据目录转换为 Path 对象
    data_dir=Path(data_dir)
    # 获取数据集路径
    topics_path=data_dir/"topics.csv"
    contents_path=data_dir/"content.csv"
    correlations_path=data_dir/"correlations.csv"
    # 检查文件是否存在（path.exists()）
    for path in [topics_path,contents_path,correlations_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"找不到数据文件：{path}"
            )
    # 读取 CSV 为dataframe格式（pd.read_csv()），ID 字段统一按照字符串处理
    topics=pd.read_csv(topics_path,dtype={"id":str,"language":str})
    contents=pd.read_csv(contents_path,dtype={"id":str})
    correlations=pd.read_csv(correlations_path,dtype={"topic_id":str,"content_ids":str})
    # 检查 Topic 数据表的必要字段
    _validate_columns(
        topics,
        [
            "id", "title", "description",
            "channel", "category", "level",
            "language", "parent", "has_content"
        ],
        "topics.csv"
    )
     # 检查 Content 数据表的必要字段
    _validate_columns(
        contents,
        [
            "id", "title", "description",
            "kind", "text", "language",
            "copyright_holder", "license"
        ],
        "content.csv"
    )
     # 检查主键
    _validate_ids(topics,"id","topics.csv")
    _validate_ids(contents, "id", "content.csv")

    # 检查topics的language字段
    if topics["language"].isna().any():
        raise ValueError("topics.csv 的 language 存在缺失值")
    topics["language"] = topics["language"].str.strip()
    if topics["language"].eq("").any():
        raise ValueError("topics.csv 的 language 存在空值")
    
    # 统一 has_content 的布尔值格式
    _normalize_has_content(topics)

    # 建立 ID 集合，用于快速检查关联关系
    topic_ids=set(topics["id"])
    content_ids=set(contents["id"])

    # 建立 Topic -> Content 映射
    topic_to_content_ids=_parse_correlations(correlations,topic_ids,content_ids)
    # 获取有标签的topic
    labeled_topic_ids=list(topic_to_content_ids.keys())
    # 获取没有标签的topic
    labeled_set=set(labeled_topic_ids)  # 去重
    unlabeled_topic_ids=[
        topic_id
        for topic_id in topics["id"]  # 保证输出顺序，应该遍历Pandas Series
        if topic_id not in labeled_set
    ]

    # 检查有标签的topic样本的has_content字段是否为True
    has_content=topics.set_index("id")["has_content"]  # 建立id和has_content字段的哈希表
    for topic_id in labeled_topic_ids:
        if not has_content.loc[topic_id]:
            raise ValueError(
                f"Topic {topic_id} 有关联标签，"
                "但 has_content 为 False"
            )    

    # 建立以 ID 为索引的数据表
    # 后续可以通过 topics_by_id.loc[topic_id] 快速获取记录
    topics_by_id=topics.set_index("id",drop=False)  # 保留主键
    contents_by_id=contents.set_index("id",drop=False)

     # 按语言划分 development 和 validation
    development_ids, validation_ids=_split_topics_by_language(topics,labeled_topic_ids,validation_ratio,random_seed)
    return CompetitionData(
        topics=topics,
        contents=contents,
        topics_by_id=topics_by_id,
        contents_by_id=contents_by_id,
        topic_to_content_ids=topic_to_content_ids,
        labeled_topic_ids=labeled_topic_ids,
        unlabeled_topic_ids=unlabeled_topic_ids,
        development_topic_ids=development_ids,
        validation_topic_ids=validation_ids
    )












    
