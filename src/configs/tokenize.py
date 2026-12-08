from pydantic_settings import SettingsConfigDict
from src.configs.base import BaseYAMLSettings


class TokenizeConfig(BaseYAMLSettings):
    model_config = SettingsConfigDict(
        yaml_file_encoding="utf-8",
        extra="forbid"
    )
    seed: int
    val_ratio: float
    
    input_dir: str
    train_output_dir: str
    val_output_dir: str
    
    shard_size: str
    
    tokenizer: str
