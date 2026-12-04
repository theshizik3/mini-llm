from datasets import Dataset, Features, Sequence, Value
from transformers import AutoTokenizer

import duckdb


FEATURES = Features({
    "input_ids":      Sequence(Value("int32")),
    "assistant_mask": Sequence(Value("bool")),
    "source": Value("string"),
})

def iter_samples(input_dir, tokenizer):
    rel = duckdb.sql("SELECT text, src FROM read_parquet(?)", params=[input_dir+"/**/*.parquet"])
    
    for batch in rel.fetch_record_batch(10_000):
        for conv, src in zip(batch.column("text").to_pylist(), batch.column("src").to_pylist()):
            messages = [{"role": m["role"], "content": m["content"]} for m in conv]
            enc = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                add_generation_prompt=False,
            )
            yield {
                "input_ids": enc["input_ids"],
                "assistant_mask": enc["assistant_masks"],
                "source": src
            }

def run_tokenize_sft(cfg):    
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)    
    ds = Dataset.from_generator(
        generator=iter_samples, 
        features=FEATURES, 
        gen_kwargs={
            "input_dir": cfg.input_dir, 
            "tokenizer": tokenizer
        }
    )
    ds.save_to_disk(cfg.output_dir, max_shard_size=cfg.shard_size)
