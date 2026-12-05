# Learning Equality — Curriculum Recommendations

> 独立的 Kaggle 比赛项目，用于实现 Topic 与 Content 检索，并验证可迁移到原多模态 AI 项目的算法改进。

## 项目用途

本仓库用于参加 **Kaggle — Learning Equality: Curriculum Recommendations**。比赛任务是根据 Topic 的主题信息，从 Content 学习资源中检索相关内容。

比赛代码独立开发，不直接依赖原多模态项目。先在本仓库实现和验证算法；只有经过实验确认有效、且具有通用价值的改进，才考虑迁移回原项目。

## 相关项目

| 项目 | 地址 |
|---|---|
| 原多模态 AI 项目 | https://github.com/qqidnwkdwqw/multimodal-ai-assistant |
| 本比赛仓库 | https://github.com/qqidnwkdwqw/learning-equality-curriculum-recommendations |
| Kaggle 比赛 | https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations |

## 两个项目的关系

- 两个仓库独立运行、独立管理依赖，不建立本地路径依赖。
- 尽量保持模块职责、输入输出设计和代码风格一致。
- 比赛中新增或调整的模块先在本仓库实现和测试。
- 通过验证集实验确认效果后，再记录它与原项目对应模块的区别及迁移方法。
- 比赛专用的数据处理、验证集划分和提交逻辑留在本仓库。

## 当前已实现的模块

| 模块 | 文件 | 功能 |
|---|---|---|
| 数据加载 | `src/data/data_loader.py` | 读取 CSV、基础校验、整理 Topic-Content 标签关联，并划分训练集和测试集 |
| 文本构建 | `src/data/text_builder.py` | 分别将每条 Topic 和 Content 的指定字段整理为文本字符串 |

模块说明及整体流程见：

- [数据加载模块说明](docs/数据加载模块说明.md)
- [基线流程说明](docs/基线流程说明.md)

当前尚未实现 Embedding、相似度计算、候选召回、评估和提交生成。后续完成后，再将实际实现方式补充到基线流程说明中。

## 数据分析与决策

在设计检索方案前，先对比赛数据的规模、字段缺失、语言分布、标签关联数量和资源类型进行分析。

- [数据分析与基线决策](docs/数据分析与基线决策.md)

重新检查原始 CSV 数据：

```powershell
python scripts/inspect_data.py
python scripts/profile_data.py
```

比赛数据放在本地 `data/raw/`，该目录由 `.gitignore` 排除，不提交原始数据文件。

## 当前仓库结构

以下为当前 Git 中实际跟踪的主要文件；`data/` 是本地数据目录，已被忽略，不属于当前提交内容。

```text
learning-equality-curriculum-recommendations/
├── .gitignore
├── README.md
├── docs/
│   ├── 原多模态项目算法改进记录.md
│   ├── 基线流程说明.md
│   ├── 数据分析与基线决策.md
│   └── 数据加载模块说明.md
├── scripts/
│   ├── inspect_data.py
│   └── profile_data.py
├── src/
│   └── data/
│       ├── data_loader.py
│       └── text_builder.py
└── tests/
    ├── test_data_loader.py
    └── test_text_builder.py
```

## 测试

在项目根目录执行：

```powershell
python -m pytest tests/test_data_loader.py -v
python -m pytest tests/test_text_builder.py -v
```

## 原多模态项目算法改进记录

比赛模块只有在完成对照实验、确认效果后，才记录为对原项目有价值的算法改进。

记录内容包括：

1. 比赛中新增或调整了什么模块。
2. 它对应原项目中的哪个模块，两者有什么区别。
3. 原项目原本如何使用该模块。
4. 比赛中的改进通过什么实验验证，效果如何。
5. 如果迁移回原项目，需要修改或新增哪些代码。

具体记录见：[原多模态项目算法改进记录](docs/原多模态项目算法改进记录.md)。只记录实际验证过的改进，不维护日常进度表。
