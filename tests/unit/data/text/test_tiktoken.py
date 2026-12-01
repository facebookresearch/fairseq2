# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest
import torch
from tiktoken import Encoding

from fairseq2.data.tokenizers import VocabularyInfo
from fairseq2.data.tokenizers.tiktoken import TiktokenModel
from fairseq2.models.llama.tokenizer import LLaMATiktokenTokenizer


@pytest.fixture
def tokenizer() -> LLaMATiktokenTokenizer:
    ranks = {bytes([i]): i for i in range(256)}
    special_tokens = {"<|begin_of_text|>": 256, "<|end_of_text|>": 257}
    encoding = Encoding(
        name="byte-test",
        pat_str=".+",
        mergeable_ranks=ranks,
        special_tokens=special_tokens,
    )
    vocab_info = VocabularyInfo(
        258, unk_idx=None, bos_idx=256, eos_idx=257, pad_idx=None
    )

    return LLaMATiktokenTokenizer(
        TiktokenModel(encoding, 256, vocab_info), "<|end_of_text|>"
    )


def test_decode_token_bytes_preserves_utf8_fragments(
    tokenizer: LLaMATiktokenTokenizer,
) -> None:
    indices = tokenizer.create_encoder()("A猫")
    fragments = [b"A", b"\xe7", b"\x8c", b"\xab"]

    assert tokenizer.create_decoder().decode_token_bytes(indices) == [
        b"<|begin_of_text|>",
        *fragments,
        b"<|end_of_text|>",
    ]

    decoder = tokenizer.create_decoder(skip_special_tokens=True)

    assert decoder.decode_token_bytes(indices) == fragments
    assert b"".join(fragments).decode("utf-8") == decoder(indices) == "A猫"


def test_decode_token_bytes_accepts_empty_input(
    tokenizer: LLaMATiktokenTokenizer,
) -> None:
    assert (
        tokenizer.create_decoder().decode_token_bytes(torch.empty(0, dtype=torch.int64))
        == []
    )


def test_decode_token_bytes_rejects_batched_input(
    tokenizer: LLaMATiktokenTokenizer,
) -> None:
    with pytest.raises(ValueError, match="must be one dimensional"):
        tokenizer.create_decoder().decode_token_bytes(torch.tensor([[65]]))
