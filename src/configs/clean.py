from pydantic_settings import SettingsConfigDict
from src.configs.base import BaseYAMLSettings


class CleanConfig(BaseYAMLSettings):
    model_config = SettingsConfigDict(
        yaml_file_encoding="utf-8",
        extra="ignore"
    )
    input_dir: str
    output_dir: str
    
    temp_dir_size: str = "20GB"
    memory_limit: str = "8GB"
    
    min_chars: int | None = None
    max_chars: int | None = None
    min_words: int | None = None
    min_entropy: float | None = None
    max_repetition_ratio: float | None = None
    max_symbol_ratio: float | None = None
