import torch
import torch.nn.functional as F

from ddpm.text.model import TextDiT


class AncestralSampler:
    def reverse(
        self,
        z: torch.Tensor,
        logits: torch.Tensor,
        t: float,
        s: float,
        mask_id: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """One reverse step t -> s < t (Sahoo et al. 2024, §3.2.2): masked positions unmask with
        probability (t - s)/t to a draw from the model; unmasked ones carry over.
        z: (B, L) long, logits: (B, L, V) -> (B, L) long."""
        B, L = z.shape
        # float64: rounding in a float32 softmax lowers the samples' entropy
        probs = F.softmax(logits.to(torch.float64), dim=-1)
        V = probs.shape[-1]
        candidates = torch.multinomial(probs.reshape((B * L, V)), 1, generator=generator).reshape(
            (B, L)
        )
        unmask = torch.rand((B, L), generator=generator, device=z.device) < (t - s) / t
        z = torch.where(unmask & (z == mask_id), candidates, z)
        return z

    def sample(
        self,
        model: TextDiT,
        z: torch.Tensor,
        num_steps: int,
        mask_id: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Ancestral sampling from z (B, L) long, mask_id at the free positions, on the uniform grid
        from t0 = M/L, the masked fraction, down to 0: num_steps model calls -> (B, L) long.
        Unmasked positions are kept. The coin (t - s)/t depends only on s/t, so t0 changes the
        time the model sees, not the reveals."""
        B, L = z.shape
        t0 = (z == mask_id).float().mean(dim=1)
        timestamps = [i / num_steps for i in range(num_steps, -1, -1)]
        for t, s in zip(timestamps[:-1], timestamps[1:], strict=True):
            logits = model(z, t0 * t)
            z = self.reverse(z, logits, t, s, mask_id, generator)
        # the last step has s = 0, so its coin is 1 and no mask survives
        assert torch.all(z < mask_id)

        return z


class ConfidenceSampler:
    """Low-confidence remasking (Nie et al. 2025, §2.4; Chang et al. 2022): each step commits the
    most confident masked positions. The order depends on the model's output, so this is not a
    sample from p_theta. greedy: the argmax as candidate, else a draw. block_length: blocks
    filled left to right, the ones to the right of the current block still masked (Nie et al.
    2025, §2.4, semi-autoregressive remasking); None for one block, the whole sequence."""

    def __init__(self, greedy: bool = False, block_length: int | None = None) -> None:
        self.greedy = greedy
        self.block_length = block_length

    def reverse(
        self,
        z: torch.Tensor,
        logits: torch.Tensor,
        k_i: int,
        mask_id: int,
        generator: torch.Generator,
        end: int,
    ) -> torch.Tensor:
        """One step: a candidate per position, its probability as the confidence, and each row's
        k_i most confident masked positions before end revealed; the rest carry over.
        z: (B, L) long, logits: (B, L, V) -> (B, L) long."""
        B, L = z.shape
        probs = F.softmax(logits.to(torch.float64), dim=-1)
        V = probs.shape[-1]
        if self.greedy:
            candidates = torch.argmax(probs, dim=-1)  # (B, L)
        else:
            candidates = torch.multinomial(
                probs.reshape((B * L, V)), 1, generator=generator
            ).reshape((B, L))
        confidence = probs.gather(-1, candidates[..., None]).squeeze(-1)
        confidence.masked_fill_(z != mask_id, -torch.inf)
        confidence[:, end:] = -torch.inf  # right of the current block: masked until its turn
        # a stable sort, so ties go to the lowest index
        order = torch.argsort(confidence, dim=-1, descending=True, stable=True)
        idx = order.narrow(-1, 0, k_i)
        z = torch.scatter(z, 1, idx, candidates.gather(1, idx))
        return z

    def sample(
        self,
        model: TextDiT,
        z: torch.Tensor,
        num_steps: int,
        mask_id: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """From z (B, L) long, the masks in the same positions in every row -> (B, L) long, in
        T = num_steps model calls, split evenly over the blocks that hold masks. Step i of a
        block with M_b masks commits k_i = round(i M_b / T_b) - round((i - 1) M_b / T_b) of them,
        T_b = T / number of blocks. The grid runs from t0 = M/L to 0 over all blocks; t0 = 1
        without a prompt."""
        B, L = z.shape
        t0 = (z == mask_id).float().mean(dim=1)
        M_t = z == mask_id
        assert torch.all(M_t == M_t[0]), "every row needs its masks in the same positions"
        timestamps = [i / num_steps for i in range(num_steps, -1, -1)]
        if self.block_length is None:
            BLK = L
        else:
            BLK = self.block_length

        num_blocks = len([a for a in range(0, L, BLK) if M_t[0, a : a + BLK].any()])
        assert num_steps % num_blocks == 0, f"{num_steps} steps over {num_blocks} blocks"
        T_b = num_steps // num_blocks
        # model calls so far, over all blocks: t0 * timestamps[n] is the mask fraction only when
        # every masked block holds the same number of masks (e.g. no prompt)
        n = 0
        for a in range(0, L, BLK):
            if not M_t[0, a : a + BLK].any():
                continue
            M_b = int(M_t[0, a : a + BLK].sum())
            for i in range(1, T_b + 1):
                k_i = round(i * M_b / T_b) - round((i - 1) * M_b / T_b)
                logits = model(z, t0 * timestamps[n])
                z = self.reverse(z, logits, k_i, mask_id, generator, end=a + BLK)
                n += 1

        assert torch.all(z < mask_id)

        return z
