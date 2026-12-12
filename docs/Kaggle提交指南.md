# Kaggle 提交指南

本比赛属于 Code Competition。公开 sample_submission 仅用于本地格式检查，隐藏测试运行会替换数据，因此本地 CSV 不能代替 Notebook 推理。

官方页面：https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations  
官方代码比赛说明：https://www.kaggle.com/docs/competitions  
官方调试说明：https://www.kaggle.com/code-competition-debugging

账号实际提交权限、运行时限及当前环境以登录后的比赛页面为准。

## 1. 本地校准

在项目根目录运行：

```powershell
python -m pytest -q
python -m src.retrieval.build_submission
```

入口使用本地 topics.csv、content.csv、correlations.csv 和 sample_submission.csv：

1. 按 Topic 语言对 Content 标题建立 BM25 倒排索引。
2. 为所有 Topic 生成同语言 Top-120 候选。
3. 使用 Development 标签选择固定 K 或相对分差。
4. 固定选出的参数，在 Validation 上报告 F2、Precision、Recall 和候选池 Recall。
5. 按 sample_submission 原始顺序生成 CSV。

本地结果保存至：

```text
data/processed/submission/title_bm25_top120/
├── submission.csv
└── submission_metadata.json
```

元数据包含检索方法、BM25 参数、截断规则、数据划分、验证指标和输入文件 SHA-256。不要手工修改阈值，也不要用 Validation 标签重新选参。

## 2. Kaggle Notebook 准备

将以下内容作为 Kaggle Dataset 或 Notebook 输入附件：

- 本仓库源码（至少包含 `src/`）。
- 本地生成的 `submission_metadata.json`。
- Kaggle 官方比赛数据。

当前 BM25 推理不需要 SentenceTransformer 模型文件、Embedding 缓存或网络下载。运行时只依赖项目的 NumPy、Pandas 和 scikit-learn 等常规 Python 包。

Notebook 关闭 Internet 后，按实际挂载目录修改路径：

```python
import sys
sys.path.insert(0, "/kaggle/input/your-source")

from src.retrieval.kaggle_inference import main

main(
    data_dir="/kaggle/input/learning-equality-curriculum-recommendations",
    metadata_path="/kaggle/input/your-calibration/submission_metadata.json",
    output_path="/kaggle/working/submission.csv"
)
```

## 3. 推理数据与防泄漏边界

`kaggle_inference.py` 只读取当次挂载的：

- `topics.csv`
- `content.csv`
- `sample_submission.csv`

不会读取 `correlations.csv`，也不会访问本地公开候选缓存。它只为模板指定的 Topic 生成预测，但检索范围是当次输入中的全部 Content。

候选按 Topic 与 Content 的语言相同进行约束。若某个 Topic 没有标题匹配候选，当前版本允许输出空字符串；不要在推理阶段临时强制填充候选，因为这会改变本地校准时的预测规则。

## 4. 提交前检查

保存 Notebook 版本前确认：

- Notebook 能在 Internet 关闭的环境中运行。
- 输入路径和元数据路径正确。
- 输出文件位于 `/kaggle/working/submission.csv`。
- CSV 仅有 `topic_id`、`content_ids` 两列。
- Topic 行数、顺序与 sample_submission 完全一致。
- 所有预测 Content ID 都存在于当次 content.csv。
- 每条预测没有重复 Content ID。
- 所有预测均满足 Topic 与 Content 语言相同。
- 空预测比例、平均预测数量和运行耗时符合预期。

当前入口接入了实验中 Development 选出的 BM25 Top-120 + 截断策略；代码接入不等于 Kaggle 运行成功。必须先完成本地全流程复核，再运行 Kaggle Notebook 并确认提交结果。
