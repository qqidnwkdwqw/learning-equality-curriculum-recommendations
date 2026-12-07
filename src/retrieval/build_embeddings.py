
# 加载数据集，计算 Topic 和 Content 的 Embedding，并保存矩阵

from pathlib import Path
from src.data.data_loader import load_competition_data
from src.data.text_builder import (
    build_topic_texts,
    build_content_texts
)
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.embedding import (
    load_embedding_model,
    embed_topic_texts,
    embed_content_texts
)
from src.retrieval.embedding_store import save_embeddings


def main():
     # 获取项目根目录
    root_dir=Path(__file__).resolve().parents[2]
    # 数据集目录
    data_dir=root_dir/"data"/"raw"
    # embedding配置文件（toml）目录
    config_path=root_dir/"configs"/"embedding.toml"

    # 加载数据集
    print("正在加载比赛数据..")
    data=load_competition_data(data_dir)

    # 加载embedding配置
    config=load_embedding_config(config_path)

    # 加载embedding模型
    print("正在加载 Embedding 模型...")
    model=load_embedding_model(config)

    # 拼接 topic 文本
    print("正在计算 Topic Embedding...")
    topic_texts=build_topic_texts(data.topics)
    # 计算topic的embedding矩阵
    topic_ids,topic_embeddings=embed_topic_texts(topic_texts,model,config)
    del topic_texts  # 删除拼接文本

    # 拼接 content 文本
    print("正在计算 Content Embedding...")
    content_texts=build_content_texts(data.contents)
    # 计算content的embedding矩阵
    content_ids,content_embeddings=embed_content_texts(content_texts,model,config)
    del content_texts  # 删除拼接文本

    del data

    # 保存 Embedding 矩阵
    print("正在保存 Embedding 矩阵...")
    output_dir=save_embeddings(
        topic_ids,
        topic_embeddings,
        content_ids,
        content_embeddings,
        config
    )

    # 输出计算结果
    print("\nEmbedding 计算完成！")
    print(f"Topic 数量：{len(topic_ids)}")
    print(f"Content 数量：{len(content_ids)}")
    print(f"向量维度：{topic_embeddings.shape[1]}")
    print(f"Topic 矩阵形状：{topic_embeddings.shape}")
    print(f"Content 矩阵形状：{content_embeddings.shape}")
    print(f"保存目录：{output_dir}")

if __name__=="__main__":
    main()
