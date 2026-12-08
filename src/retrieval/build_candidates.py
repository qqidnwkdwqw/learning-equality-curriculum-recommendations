# 加载 Embedding 矩阵，计算 Top-K 候选，并保存结果

from pathlib import Path
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.embedding_store import load_embeddings
from src.retrieval.similarity import compute_topk_similarities
from src.retrieval.candidate_store import save_candidates


# Top-K 候选数量
TOP_K=300

# 相似度计算时每批处理的 Topic 数量
BATCH_SIZE=64


def main():
    # 获取项目根目录
    root_dir=Path(__file__).resolve().parents[2]

    # Embedding 配置文件路径
    config_path=root_dir/"configs"/"embedding.toml"

    # 加载 Embedding 配置
    print("正在加载 Embedding 配置...")
    config=load_embedding_config(config_path)

    # 根据模型名称和版本确定 Embedding 存储目录
    model_name=config.model.name.replace("/","--")
    model_revision=config.model.revision.replace("/","--")
    model_dir=f"{model_name}--{model_revision}"

    output_root=Path(config.storage.output_dir)
    if not output_root.is_absolute():
        output_root=root_dir/output_root

    embedding_dir=output_root/"embeddings"/model_dir

    # 加载已经保存的 Embedding 矩阵
    print("正在加载 Embedding 矩阵...")
    embeddings=load_embeddings(embedding_dir,config)

    # 相似度使用向量点积计算，要求 Embedding 已经归一化
    if not embeddings["metadata"]["normalize_embeddings"]:
        raise ValueError(
            "当前 Embedding 未进行归一化，不能直接使用点积计算余弦相似度。"
        )

    topic_ids=embeddings["topic_ids"]
    content_ids=embeddings["content_ids"]
    topic_embeddings=embeddings["topic_embeddings"]
    content_embeddings=embeddings["content_embeddings"]

    print(f"Topic 数量：{len(topic_ids)}")
    print(f"Content 数量：{len(content_ids)}")
    print(f"Top-K：{TOP_K}")
    print(f"批处理大小：{BATCH_SIZE}")

    # 计算每条 Topic 对应的 Top-K Content
    print("\n正在计算 Top-K 候选...")
    topk_indices,topk_scores=compute_topk_similarities(
        topic_embeddings,
        content_embeddings,
        top_k=TOP_K,
        batch_size=BATCH_SIZE
    )

    # 释放 Embedding 矩阵，减少后续存储时的内存占用
    del topic_embeddings
    del content_embeddings
    del embeddings

    # 保存候选结果
    print("\n正在保存候选结果...")
    candidate_dir=save_candidates(
        topic_ids,
        content_ids,
        topk_indices,
        topk_scores,
        embedding_dir
    )

    # 输出计算结果
    print("\nTop-K 候选生成完成！")
    print(f"Topic 数量：{len(topic_ids)}")
    print(f"Content 数量：{len(content_ids)}")
    print(f"每条 Topic 候选数量：{topk_indices.shape[1]}")
    print(f"候选矩阵形状：{topk_indices.shape}")
    print(f"保存目录：{candidate_dir}")


if __name__=="__main__":
    main()
