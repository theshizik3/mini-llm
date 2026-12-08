import duckdb
import pyarrow as pa

from pathlib import Path
from luminamoon.data import QualityFilter


def make_text_ok_fn(
        min_chars, max_chars, min_words, min_entropy, 
        max_repetition_ratio, max_symbol_ratio
    ):
    filter = QualityFilter(
        min_chars=min_chars,
        max_chars=max_chars,
        min_words=min_words,
        min_entropy=min_entropy,
        max_repetition_ratio=max_repetition_ratio,
        max_symbol_ratio=max_symbol_ratio,
    )
    def text_ok(texts):
        return pa.array([filter.is_high_quality(s) for s in texts.to_pylist()], type=pa.bool_())
    return text_ok

def run_clean(cfg):
    con = duckdb.connect(
        config={
            "temp_directory": "/tmp/duckdb_tmp",
            "max_temp_directory_size": cfg.temp_dir_size,
            "memory_limit": cfg.memory_limit,
            "preserve_insertion_order": False
        }
    )
    
    text_ok = make_text_ok_fn(
        min_chars=cfg.min_chars,
        max_chars=cfg.max_chars,
        min_words=cfg.min_words,
        min_entropy=cfg.min_entropy,
        max_repetition_ratio=cfg.max_repetition_ratio,
        max_symbol_ratio=cfg.max_symbol_ratio
    )
    
    con.create_function(
        "text_ok",
        text_ok,
        parameters=[str],
        return_type=bool,
        type="arrow"
    )
    
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    
    with open("src/sql/clean_datasets.sql", 'r') as f:
        q = f.read()
    
    rel = con.sql(q, params=[str(Path(cfg.input_dir) / "**/*.parquet")])
    rel.write_parquet(
        file_name=cfg.output_dir,
        per_thread_output=True,
        filename_pattern="train_{i}"
    )
