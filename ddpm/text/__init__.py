from typing import Literal, assert_never

from ddpm.text.sample import AncestralSampler, ConfidenceSampler

SamplerName = Literal["ancestral", "confidence", "confidence_greedy"]


def create_sampler(
    name: SamplerName, block_length: int | None = None
) -> AncestralSampler | ConfidenceSampler:
    """The sampler named by generate's --sampler."""
    match name:
        case "ancestral":
            if block_length is not None:
                raise ValueError("block length not used in ancestral sampler")
            return AncestralSampler()
        case "confidence_greedy":
            return ConfidenceSampler(greedy=True, block_length=block_length)
        case "confidence":
            return ConfidenceSampler(greedy=False, block_length=block_length)
        case _:
            assert_never(name)
