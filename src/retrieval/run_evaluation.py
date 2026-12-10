# 加载候选结果，评估验证集检索效果，并保存评估结果

import json
from pathlib import Path
from src.data.data_loader import load_competition_data
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.candidate_store import load_candidates
from src.retrieval.evaluation import evaluate_retrieval


# 数据集划分配置
VALIDATION_RATIO=0.2
RANDOM_SEED=42

# 需要评估的候选数量
K_VALUES=(5,10,20,50,100,300)


# 检查候选结果是否由当前 Embedding 配置生成
def _validate_candidate_config(
    candidates: dict,
    config
)->None:
    metadata=candidates.get("metadata",{})

    expected_settings={
        "model_name":config.model.name,
        "model_revision":config.model.revision,
        "max_seq_length":config.model.max_seq_length,
        "normalize_embeddings":config.encoding.normalize_embeddings,
        "topic_prefix":config.encoding.topic_prefix,
        "content_prefix":config.encoding.content_prefix
    }

    for key,expected_value in expected_settings.items():
        if metadata.get(key)!=expected_value:
            raise ValueError(
                f"候选结果中的 {key} 与当前 Embedding 配置不一致，"
                "请重新生成候选结果。"
            )


# 检查候选文件中的 ID 及顺序是否与当前数据一致
def _validate_candidate_data_alignment(
    candidates: dict,
    data
)->None:
    expected_topic_ids=data.topics["id"].tolist()
    expected_content_ids=data.contents["id"].tolist()

    if candidates["topic_ids"]!=expected_topic_ids:
        raise ValueError(
            "候选结果中的 Topic ID 或顺序与当前 topics.csv 不一致，"
            "请重新生成 Embedding 和候选结果。"
        )

    if candidates["content_ids"]!=expected_content_ids:
        raise ValueError(
            "候选结果中的 Content ID 或顺序与当前 content.csv 不一致，"
            "请重新生成 Embedding 和候选结果。"
        )


# 使用验证集真实关联评估候选结果
def evaluate_validation_set(
    candidates: dict,
    topic_to_content_ids: dict[str,list[str]],
    validation_topic_ids: list[str],
    k_values: tuple[int,...]=K_VALUES
)->dict:

    return evaluate_retrieval(
        topic_ids=candidates["topic_ids"],
        content_ids=candidates["content_ids"],
        topk_indices=candidates["topk_indices"],
        topic_to_content_ids=topic_to_content_ids,
        test_topic_ids=validation_topic_ids,
        k_values=k_values
    )


def main():
    # 获取项目根目录
    root_dir=Path(__file__).resolve().parents[2]

    # 数据集和配置文件路径
    data_dir=root_dir/"data"/"raw"
    config_path=root_dir/"configs"/"embedding.toml"

    # 加载比赛数据，获取验证集 ID 和真实关联标签
    print("正在加载比赛数据...")
    data=load_competition_data(
        data_dir,
        validation_ratio=VALIDATION_RATIO,
        random_seed=RANDOM_SEED
    )

    # 加载 Embedding 配置
    print("正在加载 Embedding 配置...")
    config=load_embedding_config(config_path)

    # 根据模型名称和版本确定候选结果目录
    model_name=config.model.name.replace("/","--")
    model_revision=config.model.revision.replace("/","--")
    model_dir=f"{model_name}--{model_revision}"

    output_root=Path(config.storage.output_dir)
    if not output_root.is_absolute():
        output_root=root_dir/output_root

    candidate_dir=output_root/"candidates"/model_dir

    # 加载已经保存的 Top-K 候选结果
    print("正在加载 Top-K 候选结果...")
    candidates=load_candidates(candidate_dir)

    # 防止评估时误用其他编码配置生成的旧候选结果
    _validate_candidate_config(candidates,config)

    # 检查候选索引对应的 ID 和顺序仍与当前 CSV 一致
    _validate_candidate_data_alignment(candidates,data)

    print(f"训练集 Topic 数量：{len(data.development_topic_ids)}")
    print(f"验证集 Topic 数量：{len(data.validation_topic_ids)}")
    print(f"Content 数量：{len(candidates['content_ids'])}")
    print(f"候选数量：{candidates['metadata']['top_k']}")

    # 评估验证集
    print("\n正在评估检索效果...")
    results=evaluate_validation_set(
        candidates,
        data.topic_to_content_ids,
        data.validation_topic_ids,
        K_VALUES
    )

    # 输出评估结果
    print("\n验证集评估完成！")
    print(f"参与评估的 Topic 数量：{results['topic_count']}")

    print("\n评估指标：")
    for k in K_VALUES:
        metrics=results["metrics"]
        print(
            f"K={k:<3} "
            f"F2={metrics[f'f2@{k}']:.6f}  "
            f"Precision={metrics[f'precision@{k}']:.6f}  "
            f"Recall={metrics[f'recall@{k}']:.6f}  "
            f"MRR={metrics[f'mrr@{k}']:.6f}  "
            f"nDCG={metrics[f'ndcg@{k}']:.6f}"
        )

    # 创建评估结果存储目录
    result_dir=output_root/"evaluation"/model_dir
    result_dir.mkdir(parents=True,exist_ok=True)

    # 保存评估结果
    result_data={
        "model_name":config.model.name,
        "model_revision":config.model.revision,
        "validation_ratio":VALIDATION_RATIO,
        "random_seed":RANDOM_SEED,
        "topic_count":results["topic_count"],
        "candidate_top_k":candidates["metadata"]["top_k"],
        "k_values":list(K_VALUES),
        "metrics":results["metrics"]
    }

    result_path=result_dir/"validation_metrics.json"
    with result_path.open("w",encoding="utf-8") as file:
        json.dump(
            result_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\n评估结果保存目录：{result_path}")


if __name__=="__main__":
    main()
