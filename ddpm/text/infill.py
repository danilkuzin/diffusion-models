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
from ddpm.text.data import BPEVocab, Vocab, load_data, val_chunks
from ddpm.text.eval import load_model
from ddpm.text.model import TextDiT
from ddpm.text.sample import AncestralSampler, ConfidenceSampler

# name -> (span start, span end, whether everything after the span is hidden too)
CASES = {
    "middle_both": (120, 136, False),
    "middle_left": (120, 136, True),
    "end": (240, 256, True),
}
WINDOW = (100, 156)  # the examples' context around the middle span


def window(row: torch.Tensor, voc: Vocab | BPEVocab, a: int, b: int) -> str:
    """(L,) long -> WINDOW decoded, the span [a, b) in brackets, newlines as a pilcrow."""
    lo, hi = WINDOW
    text = f"{voc.decode(row[lo:a])}[{voc.decode(row[a:b])}]{voc.decode(row[b:hi])}"
    return text.replace("\n", "¶")


def pick_chunks(
    encoded: torch.Tensor, seq_len: int, num_chunks: int, generator: torch.Generator
) -> torch.Tensor:
    """num_chunks of the val chunks of encoded (n,), by a random permutation from generator
    -> (num_chunks, seq_len) long."""
    chunks = val_chunks(encoded, seq_len)
    assert num_chunks <= chunks.shape[0], f"{chunks.shape[0]} val chunks, {num_chunks} asked"
    idx = torch.randperm(chunks.shape[0], generator=generator)

    return chunks[idx[:num_chunks].to(chunks.device)]


def fill(
    sampler: AncestralSampler | ConfidenceSampler,
    model: TextDiT,
    chunks: torch.Tensor,
    a: int,
    b: int,
    end: int,
    mask_id: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Masks [a, end) of chunks (n, L) and fills it, one step per mask -> (the filled chunks
    (n, L) long, the token accuracy on [a, b) per chunk (n,), the number of steps)."""
    z = chunks.clone()
    z[:, a:end] = mask_id
    M = int((z[0] == mask_id).sum())
    with torch.no_grad():
        # num_steps = M: the confidence samplers reveal one token per step, none in parallel
        sample = sampler.sample(model, z, M, mask_id, generator)
    acc = (sample[:, a:b] == chunks[:, a:b]).float().mean(dim=1)  # (num_chunks,)

    return sample, acc, M


def eval_cases(
    chunks: torch.Tensor,
    mask_id: int,
    sampler: AncestralSampler | ConfidenceSampler,
    model: TextDiT,
    generator: torch.Generator,
    num_chunks: int,
    seq_len: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, object]]:
    """Every case in CASES, in order, on the same chunks -> per case name (the accuracies (n,),
    the filled chunks (n, L), the case's JSON entry)."""
    accs: dict[str, torch.Tensor] = {}
    outs: dict[str, torch.Tensor] = {}
    cases: dict[str, object] = {}
    for name, (a, b, hide_right) in CASES.items():
        sample, acc, M = fill(
            sampler, model, chunks, a, b, (seq_len if hide_right else b), mask_id, generator
        )
        outs[name] = sample
        accs[name] = acc
        cases[name] = {
            "span": [a, b],
            "num_steps": M,
            "accuracy": {
                "mean": accs[name].mean().item(),
                "stderr": accs[name].std().item() / num_chunks**0.5,
            },
        }

    return accs, outs, cases


def infill(
    config: TextConfig,
    paths: Paths,
    checkpoint: str,
    seed: int,
    sampler_name: SamplerName,
    num_chunks: int,
    num_examples: int,
) -> None:
    """Fills a 16-token span of num_chunks val chunks, with the text after it visible or
    hidden, one token per step -> token accuracy on the span per case, and the gain from
    the visible suffix, paired over chunks."""

    voc, _, encoded_val = load_data(config, paths)

    chunks = pick_chunks(
        encoded_val, config.data.seq_len, num_chunks, generator=torch.Generator().manual_seed(seed)
    )

    model, step = load_model(config, paths, checkpoint, voc.size())
    model.eval()

    generator = torch.Generator(device=config.device).manual_seed(seed)
    sampler = create_sampler(sampler_name)

    accs, outs, cases = eval_cases(
        chunks, voc.mask_id, sampler, model, generator, num_chunks, config.data.seq_len
    )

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
