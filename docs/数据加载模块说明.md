# data_loader.py 模块说明

> 对应代码：`src/data/data_loader.py`  
> 对应测试：`tests/test_data_loader.py`  
> 模块职责：读取比赛原始 CSV，检查数据基本完整性，整理 Topic 与 Content 的关联，并生成后续模块使用的数据结构。

---

## 1. 数据来源

模块默认从项目根目录下的 `data/raw/` 读取三个文件：

| 文件 | 读取内容 | 用途 |
|---|---|---|
| `topics.csv` | Topic 全部字段 | 主题信息及语言等元数据 |
| `content.csv` | Content 全部字段 | 学习资源信息及正文 |
| `correlations.csv` | `topic_id`、`content_ids` | Topic 与正确 Content 的关联标签 |

读取时，ID 相关字段按字符串处理，避免 ID 被当作数字或其他类型解析。

`sample_submission.csv` 不在本模块中读取。它属于提交格式样例，不参与当前数据加载和训练集、测试集划分。

调用方式：

```python
from src.data.data_loader import load_competition_data

data = load_competition_data()
```

也可以指定数据目录、测试集比例和随机种子：

```python
data = load_competition_data(
    data_dir="data/raw",
    validation_ratio=0.2,
    random_seed=42
)
```

---

## 2. 已实现的数据校验

数据加载过程中会执行以下检查。发现不符合要求的数据时，函数会抛出 `ValueError` 或 `FileNotFoundError`，而不是继续使用异常数据。

### 2.1 文件存在性检查

检查以下三个文件是否存在：

- `topics.csv`
- `content.csv`
- `correlations.csv`

缺少任意一个文件都会抛出 `FileNotFoundError`，并指出对应路径。

### 2.2 必要字段检查

通过 `_validate_columns()` 检查后续代码需要的字段是否存在。

| 数据表 | 必要字段 |
|---|---|
| Topics | `id`、`title`、`description`、`channel`、`category`、`level`、`language`、`parent`、`has_content` |
| Content | `id`、`title`、`description`、`kind`、`text`、`language`、`copyright_holder`、`license` |
| Correlations | `topic_id`、`content_ids` |

这里只检查必要字段是否存在，不检查所有文本字段是否都有内容。标题、描述和正文等字段允许缺失，后续文本构建模块再决定如何处理。

### 2.3 ID 检查

通过 `_validate_ids()` 检查以下主键字段：

- `topics.csv` 的 `id`
- `content.csv` 的 `id`
- `correlations.csv` 的 `topic_id`

每个字段都会检查：

1. 是否存在缺失值。
2. 是否存在空 ID。
3. 是否存在重复 ID。

检查前会将 ID 转换为字符串，并去除首尾空格。

### 2.4 Topic 语言字段检查

检查 `topics.csv` 的 `language` 字段：

- 不允许缺失值。
- 去除首尾空格。
- 不允许处理后为空字符串。

该字段后续用于按语言划分训练集和测试集。

### 2.5 has_content 字段检查与转换

通过 `_normalize_has_content()` 检查 `topics.csv` 的 `has_content`：

- 不允许缺失值。
- 统一转换为小写字符串后，只接受 `true` 和 `false`。
- 将字符串转换为 Python 的 `True` 和 `False` 布尔值，并写回 DataFrame。

### 2.6 Correlations 关联检查

通过 `_parse_correlations()` 将关联数据解析为字典，同时检查：

1. 关联表是否包含 `topic_id` 和 `content_ids`。
2. `topic_id` 是否缺失、为空或重复。
3. `content_ids` 是否缺失。
4. 按空白字符拆分后，单条关联记录中是否存在重复 Content ID。
5. 每个 Topic 是否至少关联一个 Content。
6. 关联的 Topic ID 是否存在于 `topics.csv`。
7. 关联的所有 Content ID 是否都存在于 `content.csv`。

所有检查通过后，才保存该条 Topic 与 Content 的对应关系。

同一个 Content ID 可以出现在不同 Topic 的关联列表中；代码只禁止同一条 Topic 关联记录内部重复出现相同 Content ID。

### 2.7 has_content 与关联标签的一致性检查

对于出现在 `correlations.csv` 中的 Topic，检查其 `has_content` 是否为 `True`。

这里需要区分两个概念：

- 是否出现在 `correlations.csv`：表示当前数据是否提供了该 Topic 的关联标签。
- `has_content`：表示 Topics 数据中的字段值。

没有出现在 `correlations.csv` 中，不会仅凭这一点判定 `has_content` 必须为 `False`。模块只检查已有标签的 Topic 是否与 `has_content=True` 一致。

---

## 3. 加载后生成的数据

所有结果通过 `CompetitionData` 数据类统一返回。

| 属性 | 类型 | 内容与用途 |
|---|---|---|
| `topics` | `pd.DataFrame` | 读取并完成必要字段处理后的 Topic 全量数据 |
| `contents` | `pd.DataFrame` | 读取并完成 ID 处理后的 Content 全量数据 |
| `topics_by_id` | `pd.DataFrame` | 以 Topic ID 作为索引的 Topic 数据表 |
| `contents_by_id` | `pd.DataFrame` | 以 Content ID 作为索引的 Content 数据表 |
| `topic_to_content_ids` | `dict[str, list[str]]` | Topic ID 到其关联 Content ID 列表的映射 |
| `labeled_topic_ids` | `list[str]` | 出现在 `correlations.csv` 中的 Topic ID |
| `unlabeled_topic_ids` | `list[str]` | 未出现在 `correlations.csv` 中的 Topic ID |
| `development_topic_ids` | `list[str]` | 划分得到的训练集 Topic ID |
| `validation_topic_ids` | `list[str]` | 划分得到的测试集 Topic ID |

### 3.1 Topic 与 Content 的关联字典

`topic_to_content_ids` 是后续监督训练和评估需要使用的核心数据。

结构示例：

```python
{
    "t1": ["c1", "c2"],
    "t2": ["c3"],
    "t3": ["c1", "c4"]
}
```

表示：

- Topic `t1` 对应 Content `c1`、`c2`。
- Topic `t2` 对应 Content `c3`。
- Topic `t3` 对应 Content `c1`、`c4`。

可以通过 Topic ID 获取其正确关联的 Content ID：

```python
content_ids = data.topic_to_content_ids["t1"]
```

该字典只包含 `correlations.csv` 中提供了关联记录的 Topic。

### 3.2 有标签与无标签 Topic

`labeled_topic_ids` 来源于 `topic_to_content_ids` 的键，也就是当前具有公开关联标签的 Topic。

`unlabeled_topic_ids` 则通过遍历 `topics.csv` 中的全部 Topic ID，并排除有标签的 ID 得到。该列表保留原始 Topics 数据中的顺序。

注意：无标签 Topic 不应被直接当作没有正确 Content 的负样本。它表示当前没有对应的公开关联标签。

### 3.3 以 ID 为索引的数据表

`topics_by_id` 和 `contents_by_id` 使用 Pandas 的 `set_index()` 建立 ID 索引，并通过 `drop=False` 保留原 ID 列。

查询示例：

```python
topic = data.topics_by_id.loc["t1"]
content = data.contents_by_id.loc["c1"]
```

这两个对象仍然是 Pandas DataFrame，不是单独的 Python 字典。后续模块可以按 ID 查询对应的完整记录，不必每次从头筛选原始数据表。

---

## 4. 训练集和测试集划分

通过 `_split_topics_by_language()` 对有标签的 Topic 进行划分。

### 4.1 划分范围

只使用 `labeled_topic_ids` 对应的 Topic 参与训练集和测试集划分。无标签 Topic 不参与本地监督验证集划分。

### 4.2 按语言分组

先根据 Topic 的 `language` 字段分组，再在每个语言组内部随机打乱并划分。

这样可以尽量让不同语言的样本分布在训练集和测试集中，避免完全按照原始文件顺序切分。

### 4.3 划分比例

默认参数：

- `validation_ratio=0.2`
- `random_seed=42`

每个语言组的测试集数量按该组样本数与测试集比例计算，并进行上下限约束：

- 样本数大于 1 时，训练集和测试集至少各有 1 个样本。
- 某种语言只有 1 个样本时，该样本放入训练集。

所有语言组划分完成后，再分别打乱训练集和测试集的 ID 列表。

随机数生成器使用 `np.random.default_rng(random_seed)`，相同数据、相同参数下可以复现划分结果。

### 4.4 训练集和测试集的使用边界

`topic_to_content_ids` 保存了当前全部有标签 Topic 的关联信息，其中也包含测试集 Topic 的标签。

因此，后续训练和预测代码必须遵守以下边界：

- 模型训练、参数拟合和训练阶段的监督信息只能使用训练集 Topic 的标签。
- 测试集 Topic 的真实关联只能在预测完成后用于计算评估指标。
- 不得使用测试集真实关联构造候选、训练模型或调整预测结果。

本地测试集是从当前公开标注数据中划分得到的验证数据，不等同于 Kaggle 最终评测使用的隐藏测试数据。

---

## 5. 当前校验范围与未覆盖内容

本模块的校验目标是保证数据读取、ID 关联和划分所需的基本条件成立，不代表已经完成全部数据质量检查。

目前没有检查以下内容：

- Topic 和 Content 的标题、描述、正文是否为空或是否符合语义要求。
- Content 的 `language` 是否缺失或为空。
- `parent` 引用的父 Topic 是否存在，以及父级关系是否形成循环。
- `level` 是否处于预期范围。
- Topic 与 Content 的语言是否一致。
- 文本长度、编码质量及特殊字符情况。
- `category`、`kind` 等字段的取值是否属于预设类别。

这些内容应根据后续模块的实际需求分别检查，不在当前数据加载模块中提前加入不必要的限制。

如果后续数据集版本或字段发生变化，应先确认新增字段是否为后续流程所必需，再决定是否补充字段检查或数据校验。

---

## 6. 测试覆盖

对应测试文件：`tests/test_data_loader.py`

当前包含 5 项测试：

| 测试函数 | 检查内容 |
|---|---|
| `test_load_data_and_relationships` | 数据读取、关联字典构建及无标签 Topic 识别 |
| `test_split_is_complete_and_disjoint` | 训练集和测试集无重叠，且完整覆盖有标签 Topic |
| `test_split_is_reproducible` | 相同随机种子产生相同划分 |
| `test_unknown_content_id_raises_error` | 关联表引用不存在的 Content ID 时抛出异常 |
| `test_unlabeled_topic_can_have_content_true` | 无公开关联标签的 Topic 可以具有 `has_content=True` |

运行测试：

```powershell
python -m pytest tests/test_data_loader.py -v
```

当前测试主要覆盖核心数据流程和关键边界情况，并未覆盖上文列出的全部校验分支。

---

## 7. 后续模块如何使用

后续模块应优先使用本模块已经生成的数据，不重复读取 CSV 或重新解析关联关系。

| 后续任务 | 使用的数据 |
|---|---|
| 构建 Topic 文本 | `data.topics` |
| 构建 Content 文本 | `data.contents` |
| 按 ID 查询 Topic | `data.topics_by_id.loc[topic_id]` |
| 按 ID 查询 Content | `data.contents_by_id.loc[content_id]` |
| 获取 Topic 的正确关联 Content | `data.topic_to_content_ids[topic_id]` |
| 获取有标签的 Topic | `data.labeled_topic_ids` |
| 获取无公开标签的 Topic | `data.unlabeled_topic_ids` |
| 训练模型 | `data.development_topic_ids` 及对应训练标签 |
| 本地评估 | `data.validation_topic_ids` 及其标签（仅用于评分） |

**模块边界：** `data_loader.py` 负责读取、基础校验、关联整理和训练集/测试集 ID 划分；文本拼接、Embedding、相似度计算、召回和评估分别由后续模块负责。
