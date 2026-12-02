import argparse
import json
import os
from typing import get_args

import torch

from ddpm.paths import Paths, add_root_argument
from ddpm.text import SamplerName, create_sampler
from ddpm.text.config import (
    MDLMObjectiveConfig,
    TextConfig,
    load_text_config,
)
from ddpm.text.data import Vocab, decode, download_tiny_shakespeare, encode_file, split, val_chunks
from ddpm.text.eval import load_model

# name -> (span start, span end, whether everything after the span is hidden too)
CASES = {
    "middle_both": (120, 136, False),
    "middle_left": (120, 136, True),
    "end": (240, 256, True),
}
WINDOW = (100, 156)  # the examples' context around the middle span


def window(row: torch.Tensor, voc: Vocab, a: int, b: int) -> str:
    """(L,) long -> WINDOW decoded, the span [a, b) in brackets, newlines as a pilcrow."""
    lo, hi = WINDOW
    text = f"{decode(row[lo:a], voc)}[{decode(row[a:b], voc)}]{decode(row[b:hi], voc)}"
    return text.replace("\n", "¶")


def infill(
    config: TextConfig,
    paths: Paths,
    checkpoint: str,
    seed: int,
    sampler_name: SamplerName,
    num_chunks: int,
    num_examples: int,
) -> None:
    """Fills a 16-character span of num_chunks val chunks, with the text after it visible or
    hidden, one character per step -> character accuracy on the span per case, and the gain from
    the visible suffix, paired over chunks."""
    in_path = download_tiny_shakespeare(paths.text_data_dir)
    voc = Vocab()
    voc.build(in_path)

    assert voc.size() == 65, f"expected Tiny Shakespeare's 65 characters, got {voc.size()}"

    encoded = encode_file(in_path, voc, config.device)
    _, encoded_val = split(encoded, config.data.train_frac)
    chunks = val_chunks(encoded_val, config.data.seq_len)
    assert num_chunks <= chunks.shape[0], f"{chunks.shape[0]} val chunks, {num_chunks} asked"
    idx = torch.randperm(chunks.shape[0], generator=torch.Generator().manual_seed(seed))
    chunks = chunks[idx[:num_chunks].to(chunks.device)]

    model, step = load_model(config, paths, checkpoint, voc.size())
    model.eval()

    generator = torch.Generator(device=config.device).manual_seed(seed)
    sampler = create_sampler(sampler_name)
    accs: dict[str, torch.Tensor] = {}
    outs: dict[str, torch.Tensor] = {}
    cases: dict[str, object] = {}
    for name, (a, b, hide_right) in CASES.items():
        z = chunks.clone()
        z[:, a : (config.data.seq_len if hide_right else b)] = voc.mask_id
        M = int((z[0] == voc.mask_id).sum())
        with torch.no_grad():
            # num_steps = M: the confidence samplers reveal one character per step, none in parallel
            outs[name] = sampler.sample(model, z, M, voc.mask_id, generator)
        accs[name] = (outs[name][:, a:b] == chunks[:, a:b]).float().mean(dim=1)  # (num_chunks,)
        cases[name] = {
            "span": [a, b],
            "num_steps": M,
            "accuracy": {
                "mean": accs[name].mean().item(),
                "stderr": accs[name].std().item() / num_chunks**0.5,
            },
        }

    # paired: both cases fill the same chunks
    gain = accs["middle_both"] - accs["middle_left"]
    a, b, _ = CASES["middle_both"]
    examples = [
        {
            "truth": window(chunks[i], voc, a, b),
            "both": window(outs["middle_both"][i], voc, a, b),
            "left": window(outs["middle_left"][i], voc, a, b),
        }
        for i in range(num_examples)
    ]
    results = {
        "run_name": config.run_name,
        "checkpoint": checkpoint,
        "step": step,
        "sampler": sampler_name,
        "seed": seed,
        "num_chunks": num_chunks,
        "cases": cases,
        "suffix_gain": {"mean": gain.mean().item(), "stderr": gain.std().item() / num_chunks**0.5},
        "examples": examples,
    }

    os.makedirs(os.path.dirname(paths.eval_results_path), exist_ok=True)
    with open(paths.eval_results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    for name in CASES:
        acc = accs[name]
        print(f"{name:12s} {acc.mean().item():.3f} ± {acc.std().item() / num_chunks**0.5:.3f}")
    print(f"suffix gain  {gain.mean().item():.3f} ± {gain.std().item() / num_chunks**0.5:.3f}")
    for ex in examples:
        print(f"\ntruth: {ex['truth']}\nboth : {ex['both']}\nleft : {ex['left']}")
    print(f"\nwrote {paths.eval_results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    add_root_argument(parser)
    parser.add_argument("--checkpoint", default="best", help="best (the lowest val loss) or a step")
    parser.add_argument(
        "--run-name", type=str, default=None, help="checkpoint dir to load (default: config's)"
    )
    parser.add_argument(
        "--sampler",
        choices=get_args(SamplerName),
        default="confidence_greedy",
        help="the sampler that fills the span; greedy by default, which is deterministic",
    )
    parser.add_argument("--seed", type=int, default=0, help="chooses the chunks")
    parser.add_argument("--num-chunks", type=int, default=200)
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument(
        "--tag",
        default="infill",
        help="results-file suffix; another one is required with --run-name, --checkpoint or "
        "--sampler",
    )

    return parser


def config_from_argv(
    argv: list[str] | None = None,
) -> tuple[TextConfig, Paths, argparse.Namespace]:
    parser = build_parser()
    args = parser.parse_args(argv)
    overridden = (
        args.run_name is not None
        or args.checkpoint != "best"
        or args.sampler != "confidence_greedy"
    )
    if overridden and args.tag == "infill":
        parser.error(
            "--tag other than infill is required alongside --run-name, --checkpoint or "
            "--sampler, so results don't overwrite the base run's infill file"
        )
    config = load_text_config(args.config)
    if args.run_name is not None:
        config.run_name = args.run_name
    if not isinstance(config.objective, MDLMObjectiveConfig):
        parser.error("infill fills MDLM runs only; the AR baseline has no sampler")
    paths = Paths.from_config(args.root, args.config, config.run_name, tag=args.tag)
    return config, paths, args


if __name__ == "__main__":
    config, paths, args = config_from_argv()
    infill(
        config,
        paths,
        args.checkpoint,
        args.seed,
        args.sampler,
        args.num_chunks,
        args.num_examples,
    )
