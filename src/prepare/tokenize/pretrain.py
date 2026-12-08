from transformers import AutoTokenizer
from pathlib import Path
from humanfriendly import parse_size

import webdataset as wds
import numpy as np
import duckdb
import json
import random


def run_tokenize_pretrain(cfg):
    train_output_path = Path(cfg.train_output_dir)
    val_output_path = Path(cfg.val_output_dir)
    
    train_output_path.mkdir(parents=True, exist_ok=True)
    val_output_path.mkdir(parents=True, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id
    
    rel = duckdb.sql("SELECT text, src FROM read_parquet(?)", params=[cfg.input_dir+"/**/*.parquet"])
    rng = random.Random(cfg.seed)
    
    train_stats = {"tokens": 0, "samples": 0}
    val_stats = {"tokens": 0, "samples": 0}
    
    with (
        wds.ShardWriter(str(train_output_path / "train_%d.tar"), maxsize=parse_size(cfg.shard_size, binary=True)) as train_sink,
        wds.ShardWriter(str(val_output_path / "val_%d.tar"), maxsize=parse_size(cfg.shard_size, binary=True)) as val_sink,
    ):
        for batch in rel.fetch_record_batch(50_000):
            texts = batch.column("text").to_pylist()
            srcs = batch.column("src").to_pylist()

            encs = tokenizer(
                texts,
                add_special_tokens=False,
                return_attention_mask=False,
            )["input_ids"]

            for ids, src in zip(encs, srcs):
                ids = [bos] + ids + [eos]
                
                arr = np.asarray(ids, dtype=np.int32)
                if rng.random() < cfg.val_ratio:
                    val_sink.write({
                        "__key__": f"sample_{val_stats["samples"]:09d}",
                        "ids.npy": arr,
                        "src.txt": src,
                    })
                    val_stats["samples"] += 1
                    val_stats["tokens"] += len(arr)
                else:
                    train_sink.write({
                        "__key__": f"sample_{train_stats["samples"]:09d}",
                        "ids.npy": arr,
                        "src.txt": src,
                    })
                    train_stats["samples"] += 1
                    train_stats["tokens"] += len(arr)
                
    with (
        open(train_output_path / "stats.json", 'w') as f1,
        open(val_output_path / "stats.json", 'w') as f2,
    ):
        json.dump(train_stats, f1)
        json.dump(val_stats, f2)
