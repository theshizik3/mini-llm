import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.inference import run_generate_pretrain, run_generate_sft

import argparse


def add_common_args(parser):
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")

def main():
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(dest="command", required=True)

    pretrain_parser = subparsers.add_parser("pretrain")
    add_common_args(pretrain_parser)

    sft_parser = subparsers.add_parser("sft")
    add_common_args(sft_parser)
    sft_parser.add_argument("--system", default="")

    args = parser.parse_args()

    match args.command:
        case "pretrain":
            run_generate_pretrain(
                args.ckpt,
                args.tokenizer,
                args.prompt,
                args.device,
                args.max_tokens,
                args.temp,
                args.penalty
            )
        case "sft":
            run_generate_sft(
                args.ckpt,
                args.tokenizer,
                args.prompt,
                args.system,
                args.device,
                args.max_tokens,
                args.temp,
                args.penalty
            )

if __name__ == "__main__":
    main()
