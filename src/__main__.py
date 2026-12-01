"""Lexicall converts natural language into typed function calls."""

import argparse
import os
import sys
import time
from pathlib import Path

from src.decoder import ConstrainedDecoder
from src.files import load_inputs, write_results
from src.grammar import Grammar
from src.models import FunctionCall
from src.vocabulary import load_vocab


def parser() -> argparse.ArgumentParser:
    """Build the command line for the input and output paths."""
    cli = argparse.ArgumentParser(prog="Lexicall", description=__doc__)
    cli.add_argument("--functions_definition", type=Path,
                     default=Path(
                         "data/input/functions_definition.json"))
    cli.add_argument("--input", type=Path,
                     default=Path(
                         "data/input/function_calling_tests.json"))
    cli.add_argument("--output", type=Path,
                     default=Path(
                         "data/output/function_calling_results.json"))
    return cli


def main(argv: list[str] | None = None) -> int:
    """Run a complete batch and return a conventional process exit code."""
    options = parser().parse_args(argv)
    started = time.perf_counter()
    try:
        definitions, prompts = load_inputs(options.functions_definition,
                                           options.input)
        if options.output.resolve() in {
            options.input.resolve(), options.functions_definition.resolve()
        }:
            raise ValueError("output must not overwrite either input file")
        grammar = Grammar.compile(definitions)
        calls: list[FunctionCall] = []
        if prompts:
            # CPU oversubscription is especially costly for small models.
            os.environ.setdefault("OMP_NUM_THREADS", "4")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from llm_sdk import Small_LLM_Model

            print("Loading Qwen/Qwen3-0.6B...", file=sys.stderr)
            sdk = Small_LLM_Model(trust_remote_code=False)
            decoder = ConstrainedDecoder(
                sdk=sdk, pieces=load_vocab(sdk.get_path_to_vocab_file()),
                grammar=grammar, definitions=definitions,
            )
            for index, request in enumerate(prompts, start=1):
                try:
                    calls.append(decoder.generate(request.prompt))
                except Exception as error:
                    raise ValueError(f"prompt {index}: {error}") from error
                print(f"Processed {index}/{len(prompts)}", file=sys.stderr)
        write_results(options.output, calls)
        elapsed = time.perf_counter() - started
        print(f"Wrote {len(calls)} calls to {options.output} "
              f"in {elapsed:.2f}s", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print("error: interrupted; output was not published", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
