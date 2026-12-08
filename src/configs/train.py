from pydantic_settings import SettingsConfigDict
from src.configs.base import BaseYAMLSettings


class TrainConfig(BaseYAMLSettings):
    model_config = SettingsConfigDict(
        yaml_file_encoding="utf-8",
        extra="forbid"
    )
    seed: int
    
    batch_size: int
    
    lr: float
    min_lr_rate: float
    
    device: str = "cpu"
    compile: bool = False
    
    val_every: int = 1000
    save_every: int = 10000
    
    logs_dir: str = "./logs"
    train_data_dir: str
    val_data_dir: str
    checkpoints_dir: str = "./checkpoints"
    
    tokenizer: str | None = None
