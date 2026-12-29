"""Generate deterministic token batches with a separate CPU random stream for each rank."""
import torch


class SyntheticBatches:
    def __init__(self, vocab_size: int, micro_batch: int, seq_len: int, seed: int, rank: int, device):
        self.vocab_size = vocab_size
        self.micro_batch = micro_batch
        self.seq_len = seq_len
        self.device = device
        self.gen = torch.Generator(device="cpu").manual_seed(seed * 1000 + rank)

    def next(self):
        ids = torch.randint(
            low=0, high=self.vocab_size,
            size=(self.micro_batch, self.seq_len),
            generator=self.gen, dtype=torch.long,
        ).to(self.device, non_blocking=True)
        return {"input_ids": ids, "labels": ids.clone()}
