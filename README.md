# Learning Equality — Curriculum Recommendations

> 独立的 Kaggle 比赛项目：实现 Topic 与 Content 的语义检索基线，并验证具有通用价值的算法改进。

## 项目用途

本仓库用于参加 **Kaggle — Learning Equality: Curriculum Recommendations**。比赛任务是根据 Topic 的主题信息，从 Content 学习资源中检索相关内容。

比赛代码独立开发，不直接依赖原多模态项目。先在本仓库实现并验证算法；只有经过实验确认有效、且具有通用价值的改进，才考虑迁移回原项目。

## 相关项目

| 项目 | 地址 |
|---|---|
| 原多模态 AI 项目 | https://github.com/qqidnwkdwqw/multimodal-ai-assistant |
| 本比赛仓库 | https://github.com/qqidnwkdwqw/learning-equality-curriculum-recommendations |
| Kaggle 比赛 | https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations |

## 当前基线实现

| 模块 | 核心文件 | 功能 |
|---|---|---|
| 数据加载 | `src/data/data_loader.py` | 读取 CSV、基础校验、整理关联标签、划分训练集和测试集 |
| 文本构建 | `src/data/text_builder.py` | 拼接 Topic 和 Content 字段；Topic 自身文本为空时使用祖先层级补充上下文 |
| Embedding 配置 | `configs/embedding.toml`、`src/retrieval/embedding_config.py` | 集中管理模型、编码和存储参数 |
| Embedding 编码 | `src/retrieval/embedding.py` | 加载多语言模型，批量计算 Topic 和 Content 向量 |
| Embedding 存储 | `src/retrieval/embedding_store.py` | 保存和读取向量矩阵、ID 及元数据 |
| 流程入口 | `src/retrieval/build_embeddings.py` | 串联数据加载、文本构建、向量计算和存储 |

当前配置使用 `intfloat/multilingual-e5-small`，固定模型 revision，CPU 运行，批量编码并进行 L2 归一化。具体参数以 `configs/embedding.toml` 为准。

**已经实现：** 数据加载、文本构建、Embedding 配置、批量编码、矩阵存储和统一执行入口。

**尚未实现：** Topic 与 Content 相似度计算、Top-K 候选召回、评估指标计算和 Kaggle 提交文件生成。完整模块关系和函数接口见[基线实现与模块接口](docs/基线实现与模块接口.md)。

## 快速运行

在项目根目录、已安装项目依赖的 Conda 环境中执行。

检查原始数据：

~~~powershell
python scripts/inspect_data.py
python scripts/profile_data.py
~~~

运行全部单元测试：

~~~powershell
python -m pytest -v
~~~

计算并保存 Topic、Content Embedding：

~~~powershell
python -m src.retrieval.build_embeddings
~~~

首次运行可能需要下载模型。生成的向量文件保存在 `data/processed/embeddings/` 下；整个 `data/` 目录已加入 `.gitignore`，不会随普通 Git 提交上传。

## 文档

| 文档 | 内容 |
|---|---|
| [基线实现与模块接口](docs/基线实现与模块接口.md) | 总体流程图、模块调用关系、核心函数参数与返回值、运行方式 |
| [数据分析与基线决策](docs/数据分析与基线决策.md) | 原始数据统计，以及这些统计如何指导字段、语言、模型和计算方案 |
| [原多模态项目算法改进记录](docs/原多模态项目算法改进记录.md) | 记录经过实验验证、准备迁移回原项目的模块改进 |
| [问题排查记录](docs/问题排查记录.md) | 记录已定位问题的现象、原因和解决方式 |

## 项目协作原则

- 两个仓库独立运行、独立管理依赖，不建立本地路径依赖。
- 尽量保持模块职责、输入输出设计和代码风格一致。
- 比赛中的新模块先在本仓库实现和测试。
- 通过固定训练集和测试集完成对照实验后，再决定是否迁移。
- 比赛专用的数据处理、训练集/测试集划分和提交逻辑留在本仓库。
- 原多模态项目的改进记录只写实际验证过的改动，不维护日常进度表。

## 仓库结构

~~~text
learning-equality-curriculum-recommendations/
├── configs/
│   └── embedding.toml
├── docs/
│   ├── 基线实现与模块接口.md
│   ├── 数据分析与基线决策.md
│   ├── 原多模态项目算法改进记录.md
│   └── 问题排查记录.md
├── scripts/
│   ├── inspect_data.py
│   └── profile_data.py
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   └── text_builder.py
│   └── retrieval/
│       ├── build_embeddings.py
│       ├── embedding.py
│       ├── embedding_config.py
│       └── embedding_store.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_text_builder.py
│   ├── test_embedding_config.py
│   ├── test_embedding.py
│   └── test_embedding_store.py
├── .gitignore
└── README.md
~~~

本地原始数据放在 `data/raw/`，生成的向量放在 `data/processed/`。这两个目录均不提交到 GitHub。
