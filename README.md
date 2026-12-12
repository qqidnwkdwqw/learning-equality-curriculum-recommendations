# Learning Equality — Curriculum Recommendations

> 独立的 Kaggle 比赛项目：构建 Topic 到 Content 的多语言检索系统，并通过固定验证集评估召回效果。

## 当前提交主线

当前正式推理方案为**同语言标题 BM25 Top-120 + Development 自动选择截断参数**。第二轮本地验证已通过：157 项测试全部通过，Validation Mean F2=0.320031227，零预测 Topic=0，两个本地推理入口逐字节一致。

下一步是生成 Kaggle 离线推理 Notebook 和源码输入包。Kaggle 比赛页面当前显示 Late Submission，平台是否仍接受提交及是否返回分数，以账号页面为准。

## Kaggle 运行准备

1. 本地重新校准：`python -m src.retrieval.build_submission`
2. 生成源码包：`python -m scripts.prepare_kaggle_bundle`
3. 将 `data/processed/kaggle_bundle/kaggle_source_bundle.zip` 上传为 Kaggle Private Dataset。
4. 创建比赛 Notebook，添加比赛数据和源码 Dataset 两个输入。
5. 选择 CPU、关闭 Internet，运行 `notebooks/kaggle_submission.ipynb`。
6. 检查 `/kaggle/working/submission.csv`，再 Save Version → Save & Run All。

详细步骤和 Codex 验证任务见 [Kaggle 提交指南](docs/Kaggle提交指南.md) 与 [当前任务交接](docs/当前任务交接.md)。

## 项目结构和模块说明

- `src/data/`：比赛数据加载、校验和文本构建。
- `src/retrieval/`：Dense Retrieval、BM25、候选融合、评估、提交生成和离线推理。
- `scripts/`：数据检查与 Kaggle 源码包构建。
- `tests/`：数据、检索、评估和提交模块测试。
- `notebooks/kaggle_submission.ipynb`：Kaggle Code Competition 离线推理模板。
- `docs/`：模块接口、实验记录、提交指南和当前任务交接。

原始数据、Embedding、候选缓存、校准产物和 Bundle 均保存在本地 `data/` 目录，不提交到 GitHub。源码包只包含项目 `src/` 与校准元数据，不包含训练标签或原始数据。

## 关键文档

- [基线实现与模块接口](docs/基线实现与模块接口.md)
- [数据分析与基线决策](docs/数据分析与基线决策.md)
- [检索评估流程与指标说明](docs/检索评估流程与指标说明.md)
- [实验设计与结果记录](docs/实验设计与结果记录.md)
- [Kaggle 提交指南](docs/Kaggle提交指南.md)
- [当前任务交接](docs/当前任务交接.md)
