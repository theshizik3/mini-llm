from pydantic_settings import SettingsConfigDict
from src.configs.base import BaseYAMLSettings


class TrainConfig(BaseYAMLSettings):
    model_config = SettingsConfigDict(
        yaml_file_encoding="utf-8",
        extra="ignore"
    )
    batch_size: int
    val_batches: int
    
    lr: float
    min_lr_rate: float
    
    warmup_steps: int
    sched_steps: int
    
    device: str = "cpu"
    compile: bool = False
    
    val_every: int = 1000
    save_every: int = 10000
    
    logs_dir: str = "./logs"
    dataset_dir: str
    checkpoints_dir: str = "./checkpoints"
    
    init_ckpt: str = ""
    
    eot_id: int | None = None
    pad_id: int | None = None
