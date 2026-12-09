from tokenizers.trainers import BpeTrainer
from src.tokenizer.tokens import SPECIAL_TOKENS


def build_trainer(vocab_size):
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    return trainer
