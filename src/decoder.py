"""Generate one schema-constrained call with the default Qwen model."""

import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.grammar import Grammar
from src.models import FunctionCall, FunctionDefinition, validate_call

MAX_NEW_TOKENS = 512
CALL_PREFIX = b'{"name":"'


def chat_prompt(prompt: str, definitions: list[FunctionDefinition]) -> str:
    """Format the current catalog and request using Qwen3's chat template."""
    signatures = []
    for definition in definitions:
        arguments = ", ".join(
            f"{key}: {schema.type}"
            + (f" ({schema.description})" if schema.description else "")
            for key, schema in definition.parameters.items()
        )
        signatures.append(
            f"{definition.name}({arguments}): {definition.description}"
        )
    catalog = "\n".join(signatures)
    system = (
        'Select a function and extract its arguments. Do not calculate. '
        'Return {"name":"function_name","parameters":{...}}. '
        'For regex replacement, extract the source, pattern, and replacement.'
        '\nFunctions:\n' + catalog
    )
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            + "<|im_start|>user\n" + prompt + "<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n")


class ConstrainedDecoder(BaseModel):
    """Use SDK tokenization and logits with a schema-derived JSON grammar."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    sdk: Any
    pieces: dict[int, bytes]
    grammar: Grammar
    definitions: list[FunctionDefinition]

    def next_token(self, prefix: bytes, ids: list[int]) -> int:
        """Mask invalid choices and return the highest-scoring legal token."""
        logits = np.asarray(self.sdk.get_logits_from_input_ids(ids),
                            dtype=np.float64)
        if logits.ndim != 1 or not logits.size:
            raise ValueError("SDK returned empty or non-vector logits")
        if np.isnan(logits).any() or np.isposinf(logits).any():
            raise ValueError("SDK returned invalid logits")
        for raw_id in np.argsort(-logits, kind="stable"):
            token_id = int(raw_id)
            if not math.isfinite(float(logits[token_id])):
                break
            piece = self.pieces.get(token_id)
            if piece and self.grammar.state(prefix + piece)[0]:
                return token_id
            logits[token_id] = -np.inf
        raise ValueError("no finite legal next-token score")

    def generate(self, prompt: str) -> FunctionCall:
        """Generate, validate, and return a call for the original request."""
        prefix = CALL_PREFIX
        context = chat_prompt(prompt, self.definitions)
        ids: list[int] = self.sdk.encode(context + prefix.decode()).tolist()[0]
        for _ in range(MAX_NEW_TOKENS):
            token_id = self.next_token(prefix, ids)
            ids.append(token_id)
            prefix += self.pieces[token_id]
            if self.grammar.state(prefix)[1]:
                call = FunctionCall(prompt=prompt, **json.loads(prefix))
                validate_call(call, self.definitions)
                return call
        raise ValueError(f"token budget {MAX_NEW_TOKENS} exceeded")
