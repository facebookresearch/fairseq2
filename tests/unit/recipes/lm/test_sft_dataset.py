# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from typing_extensions import override

from fairseq2.data.tokenizers import TokenDecoder, TokenEncoder, Tokenizer
from fairseq2.data.tokenizers.hg import (
    HuggingFaceTokenDecoder,
    HuggingFaceTokenEncoder,
    HuggingFaceTokenModel,
    load_hg_token_model,
)
from fairseq2.data.tokenizers.vocab_info import VocabularyInfo
from fairseq2.device import CPU, Device
from fairseq2.gang import create_fake_gangs
from recipes.lm.sft.dataset import (
    DataReadOptions,
    LMSFTDataset,
    LMSFTDataSource,
    StaticBatching,
)

_TEMPLATE_WITH_MARKERS = (
    "{% for m in messages %}"
    "{% if m.role == 'assistant' %}"
    "{% generation %}{{ m.content }} <eos>{% endgeneration %}"
    "{% else %}{{ m.content }} {% endif %}"
    "{% endfor %}"
)

_TEMPLATE_WITHOUT_MARKERS = (
    "{% for m in messages %}{{ m.content }} "
    "{% if m.role == 'assistant' %}<eos>{% endif %}{% endfor %}"
)


class _TestTokenizer(Tokenizer):
    def __init__(self, model: HuggingFaceTokenModel) -> None:
        self._model = model

    @override
    def create_encoder(
        self,
        *,
        task: str | None = None,
        lang: str | None = None,
        mode: str | None = None,
        device: Device | None = None,
        pin_memory: bool = False,
    ) -> TokenEncoder:
        return HuggingFaceTokenEncoder(self._model, device=device)

    @override
    def create_raw_encoder(
        self, *, device: Device | None = None, pin_memory: bool = False
    ) -> TokenEncoder:
        return HuggingFaceTokenEncoder(self._model, device=device)

    @override
    def create_decoder(self, *, skip_special_tokens: bool = False) -> TokenDecoder:
        return HuggingFaceTokenDecoder(self._model)

    @property
    @override
    def vocab_info(self) -> VocabularyInfo:
        return self._model.vocab_info


def _make_tokenizer(path: Path, chat_template: str) -> Tokenizer:
    words = ["<unk>", "<pad>", "<eos>", "what", "is", "1", "2", "+", "?"]

    raw = RawTokenizer(
        WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
    )

    raw.pre_tokenizer = Whitespace()  # type: ignore[assignment]

    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template=chat_template,
    )

    tok.save_pretrained(path)

    return _TestTokenizer(load_hg_token_model(path))


def _make_dataset(path: Path) -> LMSFTDataset:
    data_file = path.joinpath("train.jsonl")

    with data_file.open("w") as fp:
        for i in range(4):
            fp.write(json.dumps({"id": i, "src": "what is 1 + 1 ?", "tgt": "2"}))
            fp.write("\n")

    return LMSFTDataset({"train": [LMSFTDataSource(path=str(data_file))]})


def _create_reader(path: Path, chat_template: str) -> object:
    tokenizer = _make_tokenizer(path.joinpath("tokenizer"), chat_template)

    dataset = _make_dataset(path)

    options = DataReadOptions(
        batching=StaticBatching(2),
        example_shuffle_window=1,
        batch_shuffle_window=1,
        chat_mode=True,
    )

    return dataset.create_reader(
        "train",
        tokenizer,
        create_fake_gangs(CPU),
        min_seq_len=1,
        max_seq_len=64,
        options=options,
    )


def test_chat_mode_marks_assistant_tokens_as_targets(tmp_path: Path) -> None:
    reader = _create_reader(tmp_path, _TEMPLATE_WITH_MARKERS)

    for batches in reader:  # type: ignore[attr-defined]
        _, target_batch = batches[0].as_auto_regressive()

        # "2 <eos>" in each of the two examples.
        assert target_batch.num_target_elements == 4

        break


def test_chat_mode_rejects_template_without_generation_markers(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="generation"):
        _create_reader(tmp_path, _TEMPLATE_WITHOUT_MARKERS)
