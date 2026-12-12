# Kaggle 提交指南

本比赛属于 Code Competition。公开 sample_submission 仅用于本地格式检查，隐藏测试运行会替换数据，因此本地 CSV 不能代替 Notebook 推理。

- [比赛页面](https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations)
- [Kaggle Code Competition 说明](https://www.kaggle.com/docs/competitions)
- [Kaggle Notebook 说明](https://www.kaggle.com/docs/notebooks)
- [Kaggle Dataset 说明](https://www.kaggle.com/docs/datasets)

比赛页面目前标记为 Late Submission。Notebook 的离线运行和输出文件可以验证，但账号是否还能提交、是否会返回可见分数，以登录后的页面状态为准。

## 1. 本地校准

在项目根目录运行：

```powershell
conda activate mm-assistant
python -m pytest -q
python -m src.retrieval.build_submission
```

入口使用本地 topics.csv、content.csv、correlations.csv 和 sample_submission.csv：

1. 按 Topic 语言对 Content 标题建立 BM25 倒排索引。
2. 为全部 Topic 生成同语言 Top-120 候选。
3. 只使用 Development 标签自动选择固定 K 或相对分差。
4. 固定选出的参数，在 Validation 上报告 F2、Precision、Recall 和候选池 Recall。
5. 按 sample_submission 原始顺序生成本地 CSV。

本地结果保存至：

```text
data/processed/submission/title_bm25_top120/
├── submission.csv
└── submission_metadata.json
```

元数据记录检索方法、BM25 参数、Development 截断规则、回退策略、Development / Validation 指标和输入文件 SHA-256。

## 2. 生成 Kaggle 源码包

同步最新 main 后，确认本地工作区干净，并重新运行上面的校准命令。随后执行：

```powershell
python -m scripts.prepare_kaggle_bundle
```

默认生成：

```text
data/processed/kaggle_bundle/kaggle_source_bundle.zip
```

打包脚本会核对：

- 元数据的 `code_commit` 与当前 Git HEAD 一致。
- Git 工作区干净，避免打包未提交源码。
- 四个原始 CSV 的 SHA-256 与校准元数据一致。
- Development 和 Validation 的零预测数量均为 0。
- 只打包 `src/`、`submission_metadata.json`、`manifest.json` 和简短说明。

源码包不包含 `correlations.csv`、本地原始数据、Embedding、候选缓存或模型文件。

## 3. 创建 Kaggle 输入 Dataset

在 Kaggle 网页端创建一个 Private Dataset，只上传本地生成的：

```text
kaggle_source_bundle.zip
```

建议 Dataset 名称：`learning-equality-bm25-source`。

不要上传整个本地项目目录，也不要将本地训练关联标签打包进去。

## 4. Kaggle Notebook 输入

创建 Notebook 时添加两个输入：

1. 比赛数据集：Learning Equality - Curriculum Recommendations。
2. 刚创建的源码 Dataset：由 `kaggle_source_bundle.zip` 上传生成。

注意：Kaggle 的 Dataset 输入面板可能直接展示 ZIP 内展开的 `src/`、`README.txt`、`manifest.json` 和 `submission_metadata.json`，不一定显示原始 ZIP 文件名。这是可接受的挂载形式，不需要重新上传。Notebook 会自动识别两种情况：

- Dataset 中直接存在 `src/`、`manifest.json` 和 `submission_metadata.json`：直接使用展开目录。
- Dataset 中存在 `kaggle_source_bundle.zip`：解压到 `/kaggle/working/` 后使用。

仓库提供了 Notebook 模板：

```text
notebooks/kaggle_submission.ipynb
```

模板会自动定位两个输入，不要求把个人 Dataset slug 写死。运行时识别源码 Dataset 的实际挂载形式，核对 manifest、元数据和源码哈希，然后调用项目正式入口：

```python
from src.retrieval.kaggle_inference import main

main(
    data_dir=competition_data_dir,
    metadata_path=metadata_path,
    output_path="/kaggle/working/submission.csv"
)
```

不从 GitHub 拉代码，不下载模型，不读取 `correlations.csv`、Embedding 或公开候选缓存。

## 5. Notebook 运行要求

根据比赛页面的 Code Requirements：

- 必须通过 Notebook 提交。
- CPU Notebook 运行时间不超过 9 小时。
- Internet access 必须关闭。
- 输出文件名必须为 `submission.csv`。
- 本项目只使用 CPU，不需要 GPU。

在 Notebook 中选择 **Save Version → Save & Run All**。运行完成后从该版本的 Output 中提交 `submission.csv`，前提是比赛页面仍允许 Late Submission。

## 6. Notebook 内置检查

Notebook 会独立检查：

- 输入目录和源码包是否唯一且完整。
- 源码 Commit 与校准元数据 Commit 是否一致。
- 元数据 SHA-256 与源码文件 SHA-256 是否匹配。
- CSV 列名、Topic 数量和顺序是否与模板一致。
- 每个 Topic 至少预测 1 个、最多预测 120 个 Content。
- Content ID 是否存在、是否重复。
- 正常预测是否满足同语言约束。
- 只有 Topic 语言在 Content 中完全不存在时，才允许使用全局首个 Content 回退。
- 输出文件路径、大小和 SHA-256。

## 7. 结果边界

公开的 `sample_submission.csv` 只有 5 行，是格式示例，不代表隐藏测试规模。Notebook 在评分运行时会使用平台提供的测试输入。

本地 Validation F2 不是 Kaggle Leaderboard 分数。Notebook 全部运行成功也不等于 Late Submission 一定被平台接受；最终以 Kaggle 的提交状态和评分结果为准。
