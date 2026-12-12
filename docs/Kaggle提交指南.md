# Kaggle 提交指南

本比赛属于 Code Competition。公开 sample_submission 仅用于格式检查，隐藏测试运行会替换数据，因此本地 CSV 不能代替 Notebook 推理。

官方页面：https://www.kaggle.com/competitions/learning-equality-curriculum-recommendations
官方代码比赛说明：https://www.kaggle.com/docs/competitions
官方调试说明：https://www.kaggle.com/code-competition-debugging

历史比赛页面显示 Late Submission；账号实际提交权限、运行时限及当前环境以登录后的页面为准。

## 本地准备

运行 pytest 和 build_submission，得到 submission_metadata.json。保存与配置 revision 完全相同的 multilingual-e5-small 完整模型快照（包括 tokenizer 和 sentence-transformers 配置）。将源码、配置、模型和阈值元数据作为 Kaggle Dataset 上传，不能依赖联网下载模型或本地公开候选缓存。

## Notebook

添加比赛数据及上述 Dataset，关闭 Internet。以下路径为示例，按实际挂载目录修改：

```python
import sys
sys.path.insert(0, "/kaggle/input/your-source")
from src.retrieval.kaggle_inference import main

main(
    data_dir="/kaggle/input/learning-equality-curriculum-recommendations",
    model_dir="/kaggle/input/your-model",
    metadata_path="/kaggle/input/your-threshold/submission_metadata.json",
    output_path="/kaggle/working/submission.csv",
    device="cuda"  # GPU 环境；CPU 则改为 cpu
)
```

模型必须与本地校准快照一致；设备可以变化，但可能有浮点误差。推理只编码模板指定的 Topic 与当次全部 Content，不使用隐藏标签。保存版本前检查依赖、内存、运行耗时、CSV 行数和 ID 顺序；然后使用比赛页面的 Notebook 提交流程。

当前入口未在 Kaggle 环境实测，不能保证提交通过。尤其需检查离线依赖、模型挂载路径、空文本、零预测格式及运行时间限制。若官方要求非空预测，须重新使用 --min-candidates 1 校准并生成元数据，不可只在推理阶段强制更改。
