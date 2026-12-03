# Learning Equality — Curriculum Recommendations

> 独立的 Kaggle 比赛项目，同时用于验证和改进原多模态 AI 项目的检索算法。

## 项目用途

本仓库用于参加 **Learning Equality — Curriculum Recommendations**，围绕 Topic 与 Content 的匹配任务实现检索算法。

比赛代码独立开发。比赛中经过验证、具有通用价值的算法改进，再考虑迁移到原多模态 AI 项目，避免为了比赛直接重构原项目。

## 相关项目

| 项目 | 地址 |
|---|---|
| 原多模态 AI 项目 | https://github.com/qqidnwkdwqw/multimodal-ai-assistant |
| 本比赛仓库 | https://github.com/qqidnwkdwqw/learning-equality-curriculum-recommendations |
| Kaggle 比赛 | https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations |

## 两个项目的关系

- 两个仓库独立运行、独立管理依赖，不建立本地路径依赖。
- 尽量保持模块职责、输入输出设计和代码风格一致。
- 比赛中新增或优化的模块先在本仓库实现和验证。
- 确认效果提升后，记录它与原项目对应模块的区别，以及迁移方法。
- 比赛专用的数据处理和提交逻辑留在比赛仓库。

## 数据与 Baseline 设计

当前数据分析及初始算法决策见：

[数据分析与 Baseline 决策记录](docs/DATA_ANALYSIS_AND_BASELINE_DECISIONS.md)

数据检查脚本：

```powershell
python scripts/inspect_data.py
python scripts/profile_data.py
```

本地比赛数据放在 `data/raw/`，原始数据和大型缓存不提交到 Git。

## 目录结构

```text
learning-equality-curriculum-recommendations/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── DATA_ANALYSIS_AND_BASELINE_DECISIONS.md
│   └── PROJECT_EVOLUTION_LOG.md
├── scripts/
├── src/
├── tests/
├── notebooks/
├── experiments/
├── outputs/
└── README.md
```

## 原项目算法改进记录

每当比赛中新增一个模块，且验证出相对于原项目对应功能有实际提升时，就在：

[PROJECT_EVOLUTION_LOG.md](docs/PROJECT_EVOLUTION_LOG.md)

增加一条记录。只记录有实际意义的模块改动，重点说明：

1. 比赛中新增或优化了什么模块。
2. 它对应原项目中的哪个模块，两者有什么区别。
3. 原项目原本如何使用该模块。
4. 比赛中的改进通过什么实验验证，效果如何。
5. 如果迁移回原项目，需要修改或新增哪些代码。

记录以简洁、便于日后查阅为准，不维护阶段进度表。
