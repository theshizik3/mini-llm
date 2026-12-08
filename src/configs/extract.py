from src.configs.extract_ds import ExtractDSConfig
from src.configs.base import BaseYAMLSettings

from pydantic_settings import SettingsConfigDict
from typing import List


class ExtractConfig(BaseYAMLSettings):
    model_config = SettingsConfigDict(
        yaml_file_encoding="utf-8",
        extra="ignore"
    )
    temp_dir_size: str = "20GB"
    memory_limit: str = "8GB"
    input_dir: str
    output_dir: str
    datasets: List[ExtractDSConfig]
