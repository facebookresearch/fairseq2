# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from pathlib import Path
from typing import Any, Final, final

from typing_extensions import override

from fairseq2.data.tokenizers import (
    TokenDecoder,
    TokenEncoder,
    Tokenizer,
    VocabularyInfo,
)
from fairseq2.data.tokenizers.hg import (
    HuggingFaceTokenDecoder,
    HuggingFaceTokenEncoder,
    HuggingFaceTokenModel,
    load_hg_token_model,
)
from fairseq2.device import Device

# The official Gemma 3n chat template with `{% generation %}` markers around the
# model turns, used to build the assistant mask in SFT chat mode. Apart from the
# markers it must render the exact same text as the official template, which
# folds a leading system message into the first user turn. Both 'assistant'
# (OpenAI convention) and 'model' (Gemma convention) role names are accepted.
GEMMA3N_CHAT_TEMPLATE: Final = """\
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{ content | trim }}
    {%- elif content is iterable -%}
        {%- for item in content -%}
            {%- if item['type'] == 'audio' -%}
                {{ '<audio_soft_token>' }}
            {%- elif item['type'] == 'image' -%}
                {{ '<image_soft_token>' }}
            {%- elif item['type'] == 'text' -%}
                {{ item['text'] | trim }}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {{ raise_exception("Invalid content type") }}
    {%- endif -%}
{%- endmacro -%}
{{ bos_token }}
{%- if messages[0]['role'] == 'system' -%}
    {%- if messages[0]['content'] is string -%}
        {%- set first_user_prefix = messages[0]['content'] + '\\n\\n' -%}
    {%- else -%}
        {%- set first_user_prefix = messages[0]['content'][0]['text'] + '\\n\\n' -%}
    {%- endif -%}
    {%- set loop_messages = messages[1:] -%}
{%- else -%}
    {%- set first_user_prefix = "" -%}
    {%- set loop_messages = messages -%}
{%- endif -%}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}
        {{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/...") }}
    {%- endif -%}
    {%- if message['role'] == 'assistant' or message['role'] == 'model' -%}
        {%- generation -%}
        {{ '<start_of_turn>model\\n' + (first_user_prefix if loop.first else "") }}
        {{- render_content(message['content']) -}}
        {{ '<end_of_turn>' }}
        {%- endgeneration -%}
    {%- else -%}
        {{ '<start_of_turn>' + message['role'] + '\\n' + (first_user_prefix if loop.first else "") }}
        {{- render_content(message['content']) -}}
        {{ '<end_of_turn>' }}
    {%- endif -%}
    {{ '\\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{ '<start_of_turn>model\\n' }}
{%- endif -%}"""


@final
class Gemma3nTokenizer(Tokenizer):
    """Gemma3n tokenizer wrapping HuggingFace tokenizer.json."""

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
        if task is not None:
            raise ValueError(f"`task` must be `None`, but is '{task}' instead.")

        if lang is not None:
            raise ValueError(f"`lang` must be `None`, but is '{lang}' instead.")

        if mode is not None and mode not in ("default", "prompt", "as_is"):
            raise ValueError(
                f"`mode` must be 'default', 'prompt', or 'as_is', but is '{mode}' instead."
            )

        # Gemma3n uses BOS token (ID 2) as prefix, no EOS suffix
        # This matches HuggingFace's add_special_tokens=True behavior
        if mode == "as_is":
            prefix_tokens: list[str] = []
            suffix_tokens: list[str] = []
        else:
            # default and prompt modes add BOS
            prefix_tokens = ["<bos>"]
            suffix_tokens = []

        return HuggingFaceTokenEncoder(
            self._model,
            prefix_tokens=prefix_tokens,
            suffix_tokens=suffix_tokens,
            device=device,
            pin_memory=pin_memory,
        )

    @override
    def create_raw_encoder(
        self, *, device: Device | None = None, pin_memory: bool = False
    ) -> TokenEncoder:
        return HuggingFaceTokenEncoder(
            self._model, device=device, pin_memory=pin_memory
        )

    @override
    def create_decoder(self, *, skip_special_tokens: bool = False) -> TokenDecoder:
        return HuggingFaceTokenDecoder(
            self._model, skip_special_tokens=skip_special_tokens
        )

    @property
    @override
    def vocab_info(self) -> VocabularyInfo:
        return self._model.vocab_info

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Apply Gemma3n chat template to format conversation.

        :param conversation: List of messages with 'role' and 'content' keys.
            Roles can be 'user', 'assistant', or 'system'.
        :param tokenize: If True, return token IDs. If False, return formatted string.
        :param add_generation_prompt: If True, add prompt for model to continue.
        :param kwargs: Additional arguments passed to HuggingFace apply_chat_template.
        :returns: Token IDs (list[int]) if tokenize=True, formatted string otherwise.
        """
        return self._model._tok.apply_chat_template(
            conversation,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    @property
    def chat_template(self) -> str | None:
        """The current chat template (Jinja2 format), or None."""
        return getattr(self._model._tok, "chat_template", None)


def load_gemma3n_tokenizer(path: Path, config: None) -> Tokenizer:
    """Load Gemma3n tokenizer from HuggingFace tokenizer.json.

    :param path: Path to the tokenizer directory containing tokenizer.json.
    :param config: Config (unused, always None for Gemma3n).
    :returns: Gemma3n tokenizer instance.
    """
    model = load_hg_token_model(
        path,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        boh_token=None,
        eoh_token=None,
    )

    model.overwrite_chat_template(GEMMA3N_CHAT_TEMPLATE)

    return Gemma3nTokenizer(model)
