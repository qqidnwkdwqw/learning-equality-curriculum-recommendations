# Baseline 流程说明

本文档用于记录比赛 Baseline 各处理阶段的实现方式、输入输出和关键处理操作。随着后续模块完成，再逐步补充对应章节；目前只记录已经实现的文本构建部分。

## 1. 文本构建

对应模块：`src/data/text_builder.py`  
对应测试：`tests/test_text_builder.py`

### 1.1 处理目的

将 Topics 和 Content 数据表中的多个字段分别整理成自然语言文本，为后续 Embedding 向量计算提供统一输入。

这里是**每条样本单独生成一个字符串**，不是把全部 Topic 或 Content 数据拼成一个大字符串。

### 1.2 使用字段

| 数据类型 | 字段 | 拼接时使用的字段名称 |
|---|---|---|
| Topic | `title` | `Title` |
| Topic | `description` | `Description` |
| Content | `title` | `Title` |
| Content | `description` | `Description` |
| Content | `kind` | `Resource type` |
| Content | `text` | `Content` |

Topic 暂时只使用标题和描述；Content 使用标题、描述、资源类型和正文。其他字段暂不参与本阶段的文本构建。

### 1.3 具体处理方式

1. **清理字段值**：通过 `_clean_field()` 处理每个字段。缺失值转换为空字符串；非缺失值转换为字符串，并去除首尾空白。
2. **组织字段**：通过 `_format_fields()` 遍历需要使用的字段，将每个有效字段组织为“字段名称: 字段值”的形式。
3. **跳过空字段**：字段清理后为空字符串时，不将该字段加入结果，避免生成无意义的字段标签。
4. **连接文本**：使用换行符 `\n` 连接同一条样本中的有效字段，形成该样本最终的文本。
5. **保留 ID 对应关系**：分别以 Topic ID 和 Content ID 为字典键，保存对应的拼接文本。

### 1.4 拼接结果示例

Topic 样本：

```text
Title: Similar Triangles
Description: Learn triangle similarity.
```

Content 样本：

```text
Title: Similar Triangles
Description: Introduction to similarity.
Resource type: video
Content: Corresponding angles are equal.
```

如果某个字段缺失或清理后为空，该字段整行跳过。例如 Content 的描述和正文都缺失时，仍可保留标题和资源类型。

### 1.5 输入与输出

| 函数 | 输入 | 输出 |
|---|---|---|
| `_clean_field()` | 单个字段值 | 清理后的字符串 |
| `_format_fields()` | 字段名称与字段值组成的列表 | 多字段拼接后的字符串 |
| `build_topic_texts()` | Topic DataFrame | `dict[str, str]`，即 Topic ID → 拼接文本 |
| `build_content_texts()` | Content DataFrame | `dict[str, str]`，即 Content ID → 拼接文本 |

两个构建函数都会先检查必要字段是否存在。缺少必要列时抛出 `ValueError`。

### 1.6 当前处理边界

本阶段只负责字段清理和文本组织：

- 不计算 Embedding。
- 不进行 Topic 与 Content 的相似度计算。
- 不执行候选召回或排序。
- 不在这里处理模型输入长度截断。
- 不修改原始 DataFrame，而是返回 ID 与文本的映射字典。

后续 Embedding 阶段读取这两个字典，将文本批量编码为向量。若需要调整字段选择、拼接顺序或文本格式，应在验证集上比较效果后再决定。

---

后续完成 Embedding、相似度计算、召回、评估和提交生成后，再依次补充对应章节。
