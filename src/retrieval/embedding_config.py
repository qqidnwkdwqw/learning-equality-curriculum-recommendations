# 读取并检查 TOML 配置文件，并转换成 Python 配置对象

from dataclasses import dataclass
from pathlib import Path
import tomllib

# 模型相关配置
@dataclass(frozen=True)
class ModelSettings:
    name: str                 # HuggingFace 模型名称
    revision: str             # 模型版本 Commit Hash，保证结果可复现
    device: str               # 运行设备，如 "cpu" 或 "cuda"
    max_seq_length: int       # 模型最大输入 Token 长度


# 文本编码相关配置
@dataclass(frozen=True)
class EncodingSettings:
    batch_size: int               # 每次推理编码的样本数量
    normalize_embeddings: bool    # 是否对向量做 L2 归一化（用于算余弦相似度）
    show_progress_bar: bool       # 是否在终端显示编码进度条
    topic_prefix: str             # Topic（查询词）输入拼接的前缀（如 "query: "）
    content_prefix: str           # Content（文档块）输入拼接的前缀（如 "passage: "）


# 向量存储相关配置
@dataclass(frozen=True)
class StorageSettings:
    output_dir: str           # 向量文件存放的目录路径
    topic_file: str           # Topic 向量保存的文件名  （.npz）
    content_file: str         # Content 向量保存的文件名（.npz）


# Embedding 完整配置
@dataclass(frozen=True)
class EmbeddingConfig:
    model: ModelSettings      # 模型配置实例
    encoding: EncodingSettings# 编码配置实例
    storage: StorageSettings  # 存储配置实例

def _validate_config(
    config: EmbeddingConfig
)->None:
    # 检查模型名称和版本
    if not isinstance(config.model.name,str):
        raise ValueError("模型名称必须是字符串。")
    if not config.model.name.strip():
        raise ValueError("模型名称不能为空。")
    if not isinstance(config.model.revision,str):
        raise ValueError("模型版本必须是字符串。")
    if not config.model.revision.strip():
        raise ValueError("模型版本不能为空。")
    # 检查运行设备
    if not isinstance(config.model.device,str):
        raise ValueError("运行设备必须是字符串。")
    if not config.model.device.strip():
        raise ValueError("运行设备不能为空。")
    # 检查最大输入长度
    if (
        type(config.model.max_seq_length) is not int
        or config.model.max_seq_length <= 0
    ):
        raise ValueError("max_seq_length 必须是正整数。")
    # 检查批处理大小
    if (
        type(config.encoding.batch_size) is not int
        or config.encoding.batch_size <= 0
    ):
        raise ValueError("batch_size 必须是正整数。")
    # 检查布尔配置
    if type(config.encoding.normalize_embeddings) is not bool:  
        raise ValueError("normalize_embeddings 必须是布尔值。")
    if type(config.encoding.show_progress_bar) is not bool:
        raise ValueError("show_progress_bar 必须是布尔值。")
    # 检查前缀配置
    if not isinstance(config.encoding.topic_prefix, str):
        raise ValueError("topic_prefix 必须是字符串。")
    if not isinstance(config.encoding.content_prefix, str):
        raise ValueError("content_prefix 必须是字符串。")
    # 检查输出目录
    if not isinstance(config.storage.output_dir,str):
        raise ValueError("向量输出目录必须是字符串。")
    if not config.storage.output_dir.strip():
        raise ValueError("向量输出目录不能为空。")

    # 检查输出文件名
    for filename in [
        config.storage.topic_file,
        config.storage.content_file
    ]:
        if not isinstance(filename,str):
            raise ValueError("向量文件名必须是字符串。")
        if (
            not filename.strip()
            or "/" in filename
            or "\\" in filename
            or Path(filename).name != filename  # 检查文件名是不是纯粹的文件名，而不能带文件夹路径
            or Path(filename).suffix.lower() != ".npz"
        ):
            raise ValueError("向量文件必须是有效的 .npz 文件名。")
    # 检查输出文件是否搞混
    if config.storage.topic_file == config.storage.content_file:
        raise ValueError("Topic 和 Content 的输出文件不能相同。")

# 加载 Embedding 配置 (toml -> EmbeddingConfig对象)
def load_embedding_config(
    config_path: str | Path  # toml文件
)->EmbeddingConfig:
    config_path=Path(config_path)
    # 检查toml文件是否存在
    if not config_path.is_file():
        raise FileNotFoundError(
            f"找不到 Embedding 配置文件：{config_path}"
        )

    # 读取 toml 配置文件
    with config_path.open("rb") as file:
        raw_config=tomllib.load(file)  # 将toml文件解析为python嵌套字典
    try:
        config=EmbeddingConfig(
            model=ModelSettings(**raw_config["model"]),
            encoding=EncodingSettings(**raw_config["encoding"]),
            storage=StorageSettings(**raw_config["storage"])
        )
    except (KeyError,TypeError) as error:
        raise ValueError(f"Embedding 配置格式错误：{error}") from error

    # 统一进行配置校验
    _validate_config(config)

    return config
