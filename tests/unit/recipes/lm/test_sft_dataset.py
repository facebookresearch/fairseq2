# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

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
from fairseq2.datasets import SequenceBatch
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

# Rejects a conversation that does not start with a system message, like the
# templates of some models.
_TEMPLATE_REQUIRING_SYSTEM = (
    "{% if messages[0].role != 'system' %}"
    "{{ raise_exception('The first message must be a system message.') }}"
    "{% endif %}"
    "{% for m in messages %}"
    "{% if m.role == 'assistant' %}"
    "{% generation %}{{ m.content }} <eos>{% endgeneration %}"
    "{% else %}{{ m.content }} {% endif %}"
    "{% endfor %}"
)

# Marks only nonempty assistant text.
_TEMPLATE_MARKING_NONEMPTY_TEXT = (
    "{% for m in messages %}"
    "{% if m.role == 'assistant' %}"
    "{% if m.content %}{% generation %}{{ m.content }}{% endgeneration %}{% endif %}"
    " <eos>"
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


_DEFAULT_EXAMPLES = [{"id": i, "src": "what is 1 + 1 ?", "tgt": "2"} for i in range(4)]


def _make_dataset(path: Path, examples: list[dict[str, object]]) -> LMSFTDataset:
    data_file = path.joinpath("train.jsonl")

    with data_file.open("w") as fp:
        for example in examples:
            fp.write(json.dumps(example))
            fp.write("\n")

    return LMSFTDataset({"train": [LMSFTDataSource(path=str(data_file))]})


def _create_reader(
    path: Path,
    chat_template: str,
    examples: list[dict[str, object]] = _DEFAULT_EXAMPLES,
    batch_size: int = 2,
) -> object:
    tokenizer = _make_tokenizer(path.joinpath("tokenizer"), chat_template)

    dataset = _make_dataset(path, examples)

    options = DataReadOptions(
        batching=StaticBatching(batch_size),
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


def _read_all(reader: object) -> list[SequenceBatch]:
    batches = []

    for bs in reader:  # type: ignore[attr-defined]
        batches.extend(bs)

    return batches


def test_chat_mode_marks_assistant_tokens_as_targets(tmp_path: Path) -> None:
    reader = _create_reader(tmp_path, _TEMPLATE_WITH_MARKERS)

    for batches in reader:  # type: ignore[attr-defined]
        _, target_batch = batches[0].as_auto_regressive()

        # "2 <eos>" in each of the two examples.
        assert target_batch.num_target_elements == 4

        break


def test_chat_mode_accepts_template_requiring_system_message(
    tmp_path: Path,
) -> None:
    examples = [
        {
            "id": i,
            "chat": [
                {"role": "system", "content": "what"},
                {"role": "user", "content": "what is 1 + 1 ?"},
                {"role": "assistant", "content": "2"},
            ],
        }
        for i in range(4)
    ]

    reader = _create_reader(tmp_path, _TEMPLATE_REQUIRING_SYSTEM, examples)

    batches = _read_all(reader)

    assert len(batches) == 2

    for batch in batches:
        _, target_batch = batch.as_auto_regressive()

        # "2 <eos>" in each of the two examples.
        assert target_batch.num_target_elements == 4


def test_chat_mode_drops_examples_without_targets(tmp_path: Path) -> None:
    examples: list[dict[str, object]] = [
        {"id": 0, "src": "what is 1 + 1 ?", "tgt": "2"},
        {"id": 1, "src": "what is 1 + 1 ?", "tgt": ""},
        {"id": 2, "src": "what is 1 + 1 ?", "tgt": "2"},
    ]

    reader = _create_reader(
        tmp_path, _TEMPLATE_MARKING_NONEMPTY_TEXT, examples, batch_size=1
    )

    batches = _read_all(reader)

    assert [cast(dict[str, object], b.example)["id"] for b in batches] == [[0], [2]]

    for batch in batches:
        _, target_batch = batch.as_auto_regressive()

        # "2" only; the template does not mark "<eos>".
        assert target_batch.num_target_elements == 1


def test_chat_mode_rejects_template_without_generation_markers(
    tmp_path: Path,
) -> None:
    examples = [{"id": i, "src": "what is 1 + 1 ?", "tgt": "2"} for i in range(32)]

    reader = _create_reader(tmp_path, _TEMPLATE_WITHOUT_MARKERS, examples)

    with pytest.raises(Exception, match="generation") as exc_info:
        _read_all(reader)

    cause: BaseException | None = exc_info.value

    while cause is not None and not isinstance(cause, RuntimeError):
        cause = cause.__cause__

    assert cause is not None
