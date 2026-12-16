import hashlib
import os
import urllib.request
from collections import Counter
from typing import assert_never

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from ddpm.paths import Paths
from ddpm.text.config import TextConfig


class Vocab:
    def __init__(self) -> None:
        self.voc: dict[str, int] = {}
        self.inv_voc: dict[int, str] = {}
        self.masked = "_"

    def build(self, in_path: str, from_string: bool = False) -> None:
        """Ids in descending frequency, ties in first-seen order, so rebuilding from the same text
        gives the same ids (checkpoints don't store the vocabulary); mask_id = V."""
        c = Counter[str]()
        if from_string:
            c.update(in_path)
        else:
            with open(in_path, encoding="utf-8") as in_file:
                while chunk := in_file.read(4096):
                    c.update(chunk)
        self.voc = {k[0]: c_i for c_i, k in enumerate(c.most_common())}

        self.mask_id = len(self.voc)

        self.inv_voc = {v: k for k, v in self.voc.items()}

    def stoi(self, s: str) -> int:
        return self.voc[s]

    def itos(self, i: int) -> str:
        return self.inv_voc[i]

    def encode(self, in_str: str, device: str) -> torch.Tensor:
        unknown = sorted(set(in_str) - set(self.voc))
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {unknown}")
        out = []
        for c in in_str:
            out.append(self.stoi(c))
        out_t = torch.tensor(out, dtype=torch.long, device=device)

        return out_t

    def decode(self, t: torch.Tensor) -> str:
        """(L,) long -> str, mask_id drawn as `masked`; any other unknown id raises."""
        out = ""

        for c in t.tolist():
            if c in self.inv_voc:
                out += self.itos(c)
            elif c == self.mask_id:
                out += self.masked
            else:
                raise Exception(f"token id {c} is neither a character nor mask_id {self.mask_id}")

        return out

    def size(self) -> int:
        return len(self.voc)


def md5_hash_file(file_path: str) -> str:
    md5 = hashlib.md5()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5.update(chunk)

    return md5.hexdigest()


class BPEVocab:
    """Byte-level BPE, V = 4096 with <|endoftext|> as id 0; mask_id = V. The tokenizer JSON
    is part of the model: checkpoints don't store it."""

    def __init__(self) -> None:
        self.masked = "_"
        self.tokenizer = Tokenizer(models.BPE())
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()

    def load(self, path: str) -> None:
        self.tokenizer = Tokenizer.from_file(path)
        self.mask_id = self.size()

    def save(self, path: str) -> None:
        self.tokenizer.save(path)

    def train(self, in_paths: list[str]) -> None:
        trainer = trainers.BpeTrainer(
            vocab_size=4096,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        self.tokenizer.train(in_paths, trainer)
        self.mask_id = self.size()

    def encode(self, in_str: str, device: str) -> torch.Tensor:
        return torch.tensor(self.tokenizer.encode(in_str).ids, dtype=torch.long, device=device)

    def decode(self, t: torch.Tensor) -> str:
        """(L,) long -> str, mask_id drawn as `masked`; the runs between masks are decoded
        separately, since the tokenizer drops unknown ids."""
        cur = []
        res = ""
        for c in t.tolist():
            if not 0 <= c <= self.mask_id:
                raise Exception(
                    f"token id {c} is not in the vocabulary and not mask_id {self.mask_id}"
                )
            if c != self.mask_id:
                cur.append(c)
            else:
                if cur:
                    res += self.tokenizer.decode(cur, skip_special_tokens=False)
                    cur = []
                res += self.masked
        if cur:
            res += self.tokenizer.decode(cur, skip_special_tokens=False)
        return res

    def size(self) -> int:
        return self.tokenizer.get_vocab_size()


def download_dataset(
    splits: list[str], md5_hashes: list[str], out_paths: list[str], data_paths: list[str]
) -> None:
    """Downloads each data_path to out_path unless the file is already there with the right
    MD5; raises if a download fails the check."""
    for split, md5_hash, out_path, data_path in zip(
        splits, md5_hashes, out_paths, data_paths, strict=True
    ):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if os.path.isfile(out_path):
            if md5_hash_file(out_path) == md5_hash:
                print("already downloaded ", out_path)
                continue
            else:
                print("file corrupted ", out_path)

        print("downloading", split)
        urllib.request.urlretrieve(data_path, out_path)
        if md5_hash_file(out_path) != md5_hash:
            raise Exception("Failed download")
        print("downloaded, written to ", out_path)


def download_tiny_shakespeare(root: str) -> tuple[list[str], list[str]]:
    """Tiny Shakespeare under root, downloaded if missing or corrupt -> (["full"], [its path])."""
    splits = ["full"]
    md5_hashes = ["6fb458f1232090904fb40fe944165e91"]
    out_paths = [os.path.join(root, "tiny_shakespeare.txt")]
    data_paths = [
        "https://raw.githubusercontent.com/karpathy/char-rnn/refs/heads/master/data/tinyshakespeare/input.txt"
    ]

    download_dataset(splits, md5_hashes, out_paths, data_paths)

    return splits, out_paths


def download_tiny_stories(root: str) -> tuple[list[str], list[str]]:
    """TinyStories V2 (GPT-4 only) train and valid files under root, downloaded if missing or
    corrupt -> (splits, paths)."""
    md5_hashes = ["f14749c06624ab6311c8e50ca80f4043", "8caebaf671ccbaaafe769409ef7f63c7"]
    splits = ["train", "valid"]
    out_paths = [os.path.join(root, f"TinyStoriesV2-GPT4-{split}.txt") for split in splits]
    data_paths = [
        f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{split}.txt"
        for split in splits
    ]

    download_dataset(splits, md5_hashes, out_paths, data_paths)

    return splits, out_paths


def encode_file(in_path: str, vocab: Vocab, device: str) -> torch.Tensor:
    out: list[torch.Tensor] = []
    with open(in_path, encoding="utf-8") as in_file:
        while chunk := in_file.read(4096):
            out.append(vocab.encode(chunk, device))
    out_t = torch.cat(out, dim=0)
    return out_t


def sample_batch(
    encoded: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator
) -> torch.Tensor:
    """(batch_size, seq_len) contiguous crops at uniformly random starts."""
    text_len = encoded.shape[0]
    starts = torch.randint(0, text_len - seq_len + 1, (1, batch_size), generator=generator)
    offsets = torch.arange(seq_len, device=encoded.device)
    inds = starts.T.to(encoded.device) + offsets
    return encoded[inds]


def split(encoded: torch.Tensor, train_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    split_idx = int(encoded.shape[0] * train_ratio)
    encoded_train = encoded[:split_idx]
    encoded_val = encoded[split_idx:]

    return encoded_train, encoded_val


def val_chunks(encoded: torch.Tensor, seq_len: int) -> torch.Tensor:
    """(n, seq_len) back-to-back chunks; a tail shorter than seq_len is dropped."""
    n = encoded.shape[0] // seq_len
    return encoded[: n * seq_len].view(n, seq_len)


def encode_stories(path: str, voc: BPEVocab, device: str) -> torch.Tensor:
    """Each story, up to and including its <|endoftext|>, encoded on its own -> (n,) int16
    ids; text after the last <|endoftext|> is dropped."""
    with open(path, encoding="utf-8") as f:
        txt = f.read()
        eot_positions = []
        start = 0
        while (i := txt.find("<|endoftext|>", start)) != -1:
            eot_positions.append(i)
            start = i + 1
    prev_p = 0
    end_len = len("<|endoftext|>")
    ids = []
    for p in eot_positions:
        ids.append(voc.encode(txt[prev_p : p + end_len], device=device).to(torch.int16))
        prev_p = p + end_len
    return torch.cat(ids)


def load_data(
    config: TextConfig, paths: Paths
) -> tuple[Vocab | BPEVocab, torch.Tensor, torch.Tensor]:
    """Tiny Shakespeare or TinyStories -> (the vocabulary, the train ids, the val ids), the ids
    (n,) long on config.device. Shakespeare is split at config.data.train_frac; TinyStories
    uses its own valid file, cut to num_val_chunks * seq_len ids. The BPE and the ids are
    cached in text_data_dir."""
    voc: Vocab | BPEVocab
    if config.data.type == "shakespeare":
        _, in_paths = download_tiny_shakespeare(paths.text_data_dir)
        assert len(in_paths) == 1
        in_path = in_paths[0]
        voc = Vocab()
        voc.build(in_path)
        assert voc.size() == 65, f"expected Tiny Shakespeare's 65 characters, got {voc.size()}"
        encoded = encode_file(in_path, voc, config.device)
        encoded_train, encoded_valid = split(encoded, config.data.train_frac)
    elif config.data.type == "tiny_stories":
        splits, in_paths = download_tiny_stories(paths.text_data_dir)
        files = dict(zip(splits, in_paths, strict=True))
        voc = BPEVocab()
        bpe_path = paths.text_data_dir + "/tinystories_v2_bpe4096.json"
        encoded_train_path = paths.text_data_dir + "/tiny_encoded_train.pt"
        encoded_val_path = paths.text_data_dir + "/tiny_encoded_valid.pt"

        if os.path.isfile(bpe_path):
            voc.load(bpe_path)
        else:
            if os.path.isfile(encoded_train_path) or os.path.isfile(encoded_val_path):
                raise Exception(
                    "existing encoded files will be incorrect after retraining tokenizer"
                )
            voc.train([files["train"]])
            voc.save(bpe_path)

        if os.path.isfile(encoded_train_path):
            encoded_train = torch.load(encoded_train_path, weights_only=True)
        else:
            encoded_train = encode_stories(files["train"], voc, "cpu")
            torch.save(encoded_train, encoded_train_path)
        encoded_train = encoded_train.long().to(config.device)

        if os.path.isfile(encoded_val_path):
            encoded_valid = torch.load(encoded_val_path, weights_only=True)
        else:
            encoded_valid = encode_stories(files["valid"], voc, "cpu")
            torch.save(encoded_valid, encoded_val_path)
        encoded_valid = encoded_valid.long().to(config.device)
        encoded_valid = encoded_valid[: config.data.num_val_chunks * config.data.seq_len]

    else:
        assert_never(config.data.type)

    return voc, encoded_train, encoded_valid
