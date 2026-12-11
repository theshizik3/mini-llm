from src.configs import ModelConfig
from src.model import LLM
from src.train.common import load_ckpt


def load_model(ckpt_path, device):
    model_cfg = ModelConfig()

    model = LLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.hidden_layer,
        intermediate_size=model_cfg.intermediate_size,
        seq_len=model_cfg.context,
        n_heads=model_cfg.heads,
        n_kv_heads=model_cfg.kv_heads,
        n_layers=model_cfg.layers,
        rope_base=model_cfg.rope_base
    )
    model.to(device)

    load_ckpt(ckpt_path, device, model)
    model.eval()

    return model, model_cfg
