# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Checks that the chat templates fairseq2 installs on its tokenizers render the
same text as the official templates of the corresponding checkpoints, and that
their ``{% generation %}`` markers cover exactly the assistant turns.

The expected strings are what the official templates (``Qwen/Qwen3-0.6B``,
``google/gemma-3n-E2B-it`` and ``allenai/OLMo-2-1124-7B-Instruct``) render for
the same conversations.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from fairseq2.models.gemma3n.tokenizer import GEMMA3N_CHAT_TEMPLATE
from fairseq2.models.olmo.tokenizer import OLMO_HG_CHAT_TEMPLATE
from fairseq2.models.qwen.tokenizer import QWEN_HG_CHAT_TEMPLATE

CHAT: list[dict[str, Any]] = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "6"},
]


def _render(
    template: str,
    chat: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    **kwargs: Any,
) -> tuple[str, list[str]]:
    output = render_jinja_template(
        [chat],
        chat_template=template,
        return_assistant_tokens_mask=True,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )

    rendered, spans = cast(tuple[list[str], list[list[tuple[int, int]]]], output)

    text = rendered[0]

    return text, [text[begin:end] for begin, end in spans[0]]


@pytest.mark.parametrize(
    "template,special_tokens,expected,expected_prompt,expected_spans",
    [
        (
            QWEN_HG_CHAT_TEMPLATE,
            {},
            "<|im_start|>system\nBe brief.<|im_end|>\n"
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
            "<|im_start|>assistant\n4<|im_end|>\n"
            "<|im_start|>user\nAnd 3+3?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n6<|im_end|>\n",
            "<|im_start|>system\nBe brief.<|im_end|>\n"
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
            "<|im_start|>assistant\n",
            ["4<|im_end|>", "<think>\n\n</think>\n\n6<|im_end|>"],
        ),
        (
            GEMMA3N_CHAT_TEMPLATE,
            {"bos_token": "<bos>"},
            "<bos><start_of_turn>user\nBe brief.\n\nWhat is 2+2?<end_of_turn>\n"
            "<start_of_turn>model\n4<end_of_turn>\n"
            "<start_of_turn>user\nAnd 3+3?<end_of_turn>\n"
            "<start_of_turn>model\n6<end_of_turn>\n",
            "<bos><start_of_turn>user\nBe brief.\n\nWhat is 2+2?<end_of_turn>\n"
            "<start_of_turn>model\n",
            [
                "<start_of_turn>model\n4<end_of_turn>",
                "<start_of_turn>model\n6<end_of_turn>",
            ],
        ),
        (
            OLMO_HG_CHAT_TEMPLATE,
            {"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"},
            "<|endoftext|><|system|>\nBe brief.\n"
            "<|user|>\nWhat is 2+2?\n"
            "<|assistant|>\n4<|endoftext|>\n"
            "<|user|>\nAnd 3+3?\n"
            "<|assistant|>\n6<|endoftext|>",
            "<|endoftext|><|system|>\nBe brief.\n"
            "<|user|>\nWhat is 2+2?\n"
            "<|assistant|>\n",
            ["4<|endoftext|>", "6<|endoftext|>"],
        ),
    ],
    ids=["qwen", "gemma3n", "olmo"],
)
def test_chat_template_matches_official_template(
    template: str,
    special_tokens: dict[str, Any],
    expected: str,
    expected_prompt: str,
    expected_spans: list[str],
) -> None:
    text, spans = _render(template, CHAT, **special_tokens)

    assert text == expected

    assert spans == expected_spans

    # The generation prompt used at inference time must be a prefix of the
    # text the model is trained on.
    prompt, _ = _render(
        template, CHAT[:2], add_generation_prompt=True, **special_tokens
    )

    assert prompt == expected_prompt

    assert expected.startswith(prompt)


def test_qwen_chat_template_renders_tool_calls_and_responses() -> None:
    chat: list[dict[str, Any]] = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    },
                }
            ],
        },
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]

    text, spans = _render(QWEN_HG_CHAT_TEMPLATE, chat)

    assert text == (
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n"
        "<|im_start|>assistant\n"
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
        "<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nIt is sunny.<|im_end|>\n"
    )

    assert spans == [
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
        "<|im_end|>",
        "<think>\n\n</think>\n\nIt is sunny.<|im_end|>",
    ]
