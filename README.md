# Learning Equality — Curriculum Recommendations

> 独立的 Kaggle 比赛项目：构建 Topic 到 Content 的多语言语义检索基线，并通过固定验证集评估召回效果。

## 项目用途

本仓库用于参加 **Kaggle — Learning Equality: Curriculum Recommendations**。任务是根据课程 Topic 的主题信息，从 Content 学习资源库中检索相关资源。

比赛代码独立开发，不直接依赖原多模态项目。先在本仓库实现和验证算法；只有经过对照实验确认有效、且具有通用价值的改进，才考虑迁移回原项目。

## 相关项目

| 项目 | 地址 |
|---|---|
| 原多模态 AI 项目 | https://github.com/qqidnwkdwqw/multimodal-ai-assistant |
| 本比赛仓库 | https://github.com/qqidnwkdwqw/learning-equality-curriculum-recommendations |
| Kaggle 比赛 | https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations |

## 当前实现状态

| 阶段 | 核心文件 | 当前功能 | 状态 |
|---|---|---|---|
| 数据加载 | `src/data/data_loader.py` | 读取 CSV、校验字段和 ID、解析 Topic-Content 关联、按语言划分有标签 Topic | 已实现 |
| 文本构建 | `src/data/text_builder.py` | 构建 Topic 和 Content 文本；空文本 Topic 使用祖先层级补充上下文 | 已实现 |
| Embedding 配置 | `configs/embedding.toml`、`src/retrieval/embedding_config.py` | 管理模型、编码和存储参数 | 已实现 |
| Embedding 编码 | `src/retrieval/embedding.py` | 加载多语言模型，批量计算 Topic 和 Content 向量 | 已实现 |
| Embedding 存储 | `src/retrieval/embedding_store.py` | 保存和读取向量矩阵、ID 与元数据 | 已实现 |
| 相似度计算 | `src/retrieval/similarity.py` | 分批计算 Topic 与全部 Content 的点积相似度，并提取 Top-K | 已实现 |
| 候选结果存储 | `src/retrieval/candidate_store.py` | 保存和读取候选索引、分数、ID 与元数据 | 已实现 |
| 候选生成入口 | `src/retrieval/build_candidates.py` | 加载 Embedding、计算 Top-K 并保存候选结果 | 已实现 |
| 指标计算 | `src/retrieval/evaluation.py` | 计算 F2、Precision、Recall、MRR 和 nDCG | 已实现 |
| 评估入口 | `src/retrieval/run_evaluation.py` | 加载固定验证集和候选结果，计算并保存评估指标 | 已实现 |
| Kaggle 提交 | `src/retrieval/title_bm25.py`、`src/retrieval/submission.py`、`src/retrieval/build_submission.py`、`src/retrieval/kaggle_inference.py` | 同语言标题 BM25 Top-120、Development 自动选择截断、离线推理 | 第二轮本地验证通过；Notebook 模板已创建，待本地打包验证和 Kaggle 实测 |
| 检索实验 | `src/retrieval/run_threshold_experiments.py`、`src/retrieval/run_retrieval_experiments.py` | 阈值、同语言召回、标题 BM25、RRF 和监督重排对照 | 已在固定 Development / Validation 划分运行 |

**本地基线已完成固定验证集评估。** 对照指标、实验参数和模型版本详见 [实验设计与结果记录](docs/实验设计与结果记录.md)。

Dense Retrieval 对照配置使用 `intfloat/multilingual-e5-small`，固定模型 revision，CPU 运行，批量编码并进行 L2 归一化。具体参数以 `configs/embedding.toml` 为准；当前 BM25 提交主线不依赖该模型。候选生成参数 `TOP_K=300`、`BATCH_SIZE=64` 定义在 `src/retrieval/build_candidates.py` 中。

## 环境准备

- Python 3.11 或更高版本（项目使用标准库 `tomllib` 读取 TOML 配置）。
- 安装项目运行和测试依赖：

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` 列出直接依赖，但暂未锁定完整传递依赖版本；完成首次验证后，再根据实际可用环境生成锁定文件，以提高跨机器复现能力。

## 快速运行

### 1. 准备数据

将 Kaggle 提供的原始 CSV 放入项目根目录的 `data/raw/`：

```text
data/raw/
├── topics.csv
├── content.csv
├── correlations.csv
└── sample_submission.csv
```

检查原始数据：

```powershell
python scripts/inspect_data.py
python scripts/profile_data.py
```

### 2. 运行单元测试

```powershell
python -m pytest -v
```

`tests/test_evaluation.py` 中的 Git 合并冲突标记已经清理，评估指标测试也已整理，并修正了 nDCG 的期望值；候选存储增加了重复索引检查，Embedding 读取增加了编码配置一致性检查。评估入口沿用原有流程，直接读取已经生成的候选结果并计算验证集指标，不要求旧候选元数据包含后来新增的编码配置字段。

### 3. 计算并保存 Embedding

```powershell
python -m src.retrieval.build_embeddings
```

首次运行可能需要下载模型。生成的 Topic、Content 向量及元数据保存在：

```text
data/processed/embeddings/模型名称--模型revision/
├── topic_embeddings.npz
├── content_embeddings.npz
└── metadata.json
```

### 4. 计算相似度并生成 Top-K 候选

```powershell
python -m src.retrieval.build_candidates
```

当前默认对每条 Topic 保留相似度最高的 300 个 Content。相似度计算按 Topic 批次执行，每批与全部 Content 向量计算点积，不创建完整的 Topic × Content 分数矩阵。

候选如果已经成功生成 Embedding 和 Top-K 候选，且模型及编码配置没有变化，不需要重复运行步骤 3、4，直接执行本步骤即可。

结果保存在：

```text
data/processed/candidates/模型名称--模型revision/
├── candidates.npz
└── metadata.json
```

### 5. 运行验证集评估

```powershell
python -m src.retrieval.run_evaluation
```

评估入口使用 `data_loader.py` 按语言划分出的验证集，读取已经保存的候选结果，计算 K=5、10、20、50、100、300 时的 F2、Precision、Recall、MRR 和 nDCG。

结果保存在：

```text
data/processed/evaluation/模型名称--模型revision/
└── validation_metrics.json
```

注意：这里的 validation 是从本地有标签 Topic 中划分出的验证子集，不是 Kaggle 隐藏测试集。当前评估用于比较固定 Top-K 候选数量下的检索效果。

### 6. 校准 BM25 并生成提交文件

当前提交主线使用同语言标题 BM25。程序根据完整 Content 标题建立按语言划分的倒排索引，生成 Top-120 候选；只使用 Development 真实关联，自动选择固定 K 或相对分差。Validation 只用于独立评估。该流程不依赖 Embedding、模型下载或本地候选缓存。

```powershell
python -m src.retrieval.build_submission
```

结果保存至：

```text
data/processed/submission/title_bm25_top120/
├── submission.csv
└── submission_metadata.json
```

元数据记录检索方法、BM25 参数、Development 选出的截断规则、Validation 指标和输入文件 SHA-256。Kaggle 隐藏测试推理使用同一份元数据，但会对当次挂载的 topics.csv、content.csv 和 sample_submission.csv 重新建立候选，不读取本地候选缓存。

## 当前 Baseline 的边界

已经实现的内容：

- 数据读取、校验和有标签 Topic 的语言分组划分。
- Topic、Content 文本构建和多语言 Embedding 编码。
- 向量矩阵与元数据持久化。
- 分批相似度计算和固定 Top-K 候选生成。
- 候选结果持久化。
- 固定验证集上的 F2、Precision、Recall、MRR 和 nDCG 计算。

尚未实现或尚未验证的内容：

- 将 Dense / RRF 混合召回及监督重排接入正式 Kaggle 推理；当前正式主线为同语言标题 BM25。
- 独立频道分组验证，以及更大候选池和逐 Topic 截断策略的系统对照。
- Kaggle Notebook 的本地打包验证、平台运行及 Late Submission 状态确认。

不要把“模块已经实现”写成“算法效果已经验证”。模型、字段、Top-K 和候选策略的优劣，需要以固定验证集上的实际对照结果为依据。

## 文档

| 文档 | 内容 |
|---|---|
| [基线实现与模块接口](docs/基线实现与模块接口.md) | 当前完整执行链、模块职责、函数参数与返回值、调用关系、运行方式 |
| [数据分析与基线决策](docs/数据分析与基线决策.md) | 原始数据统计、字段选择、语言分析、内存估算及当前方案的实现状态 |
| [检索评估流程与指标说明](docs/检索评估流程与指标说明.md) | 候选索引还原、F2、Precision、Recall、MRR、nDCG 的计算过程和评估边界 |
| [原多模态项目算法改进记录](docs/原多模态项目算法改进记录.md) | 记录经过实验验证、具有迁移价值的模块改进 |
| [问题排查记录](docs/问题排查记录.md) | 记录已定位问题的现象、原因、处理办法和验证命令 |

## 项目协作原则

- 两个仓库独立运行、独立管理依赖，不建立本地路径依赖。
- 保持模块职责清晰，通过输入输出接口衔接，不把不同阶段的逻辑堆进单个文件。
- 比赛中的新模块先在本仓库实现和测试。
- 使用固定的数据划分和评估口径进行对照实验，再决定是否迁移。
- 比赛专用的数据处理、训练集/验证集划分和提交逻辑留在本仓库。
- 原多模态项目的改进记录只写实际验证过的改动，不维护日常进度表。
- 数据、Embedding、候选矩阵和评估输出属于本地生成产物，不提交到 GitHub。

## 仓库结构

```text
learning-equality-curriculum-recommendations/
├── configs/
│   └── embedding.toml
├── docs/
│   ├── 基线实现与模块接口.md
│   ├── 数据分析与基线决策.md
│   ├── 检索评估流程与指标说明.md
│   ├── 原多模态项目算法改进记录.md
│   ├── 问题排查记录.md
│   ├── 实验设计与结果记录.md
│   ├── 当前任务交接.md
│   └── Kaggle提交指南.md
├── scripts/
│   ├── inspect_data.py
│   ├── profile_data.py
│   └── prepare_kaggle_bundle.py
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   └── text_builder.py
│   └── retrieval/
│       ├── build_embeddings.py
│       ├── build_candidates.py
│       ├── run_evaluation.py
│       ├── build_submission.py
│       ├── kaggle_inference.py
│       ├── title_bm25.py
│       ├── submission.py
│       ├── embedding.py
│       ├── embedding_config.py
│       ├── embedding_store.py
│       ├── similarity.py
│       ├── candidate_store.py
│       ├── evaluation.py
│       ├── threshold_experiments.py
│       ├── run_threshold_experiments.py
│       ├── title_bm25.py
│       ├── retrieval_experiments.py
│       ├── experiment_reranking.py
│       └── run_retrieval_experiments.py
├── notebooks/
│   └── kaggle_submission.ipynb
├── tests/
│   ├── test_data_loader.py
│   ├── test_text_builder.py
│   ├── test_embedding_config.py
│   ├── test_embedding.py
│   ├── test_embedding_store.py
│   ├── test_similarity.py
│   ├── test_candidate_store.py
│   ├── test_evaluation.py
│   ├── test_run_evaluation.py
│   ├── test_submission.py
│   ├── test_retrieval_experiments.py
│   ├── test_threshold_experiments.py
│   └── test_threshold_metrics.py
├── requirements.txt
├── .gitignore
└── README.md
```

本地原始数据放在 `data/raw/`，生成的 Embedding、候选结果和评估结果放在 `data/processed/`。这些数据目录均加入 `.gitignore`，不随普通 Git 提交上传。

## 实验与 Kaggle 提交

- [实验设计与结果记录](docs/实验设计与结果记录.md)：对照、消融计划及真实指标汇总。
- [当前任务交接](docs/当前任务交接.md)：当前主线、复现入口与未决实验。
- [Kaggle 提交指南](docs/Kaggle提交指南.md)：离线模型及隐藏测试推理入口。

在项目根目录运行对照实验：

```powershell
conda activate mm-assistant
python -m pytest -q
python -m src.retrieval.run_threshold_experiments
python -m src.retrieval.run_retrieval_experiments --threads 8
python -m src.retrieval.run_retrieval_experiments --threads 8 --rerank-depth 120 --rerank-pools rrf bm25
```

阈值实验复用全语言 Top-K 候选，召回实验复用向量并按输入指纹缓存新候选。小型汇总保存至 `experiments/results/`，实验候选位于 `data/processed/retrieval_experiments/`。


当前正式提交方案为同语言标题 BM25 Top-120，并补充了每个 Topic 至少一个 Content ID 的确定性回退。第二轮本地验证已通过（157 项测试通过，Validation Mean F2=0.320031227，零预测为 0）。Kaggle Notebook 与源码 Bundle 打包脚本已加入仓库，等待本地打包验证和平台实测。详见 [当前任务交接](docs/当前任务交接.md)。
