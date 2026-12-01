*This project has been created as part of the 42 curriculum by mtellami.*

# Lexicall

## Video walkthrough

<video controls preload="metadata" width="100%" src="docs/lexicall-explainer.mp4"></video>

## Description

Lexicall uses Qwen3-0.6B to convert natural-language requests into structured
function calls. It reads a catalog of function definitions and a list of
prompts, then returns the original prompt, the selected function name, and
its typed arguments. For example, “What is the sum of 2 and 3?” produces
`{"prompt":"What is the sum of 2 and 3?","name":"fn_add_numbers","parameters":{"a":2,"b":3}}`.
Lexicall produces the call description without executing it.

## Instructions

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
these commands from the repository root. Use Python 3.10 or later. The
repository pins Python 3.12 for development.

```sh
uv sync
uv run python -m src
```

The first run downloads the model. By default the app reads
`data/input/functions_definition.json` and
`data/input/function_calling_tests.json`, and writes
`data/output/function_calling_results.json`.

### Example usage

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json

make install
make run
make debug
make lint
make clean
```

Use `make run ARGS="--output path/to/results.json"` to pass arguments through
the Makefile. The app prints progress and errors to stderr.

## Algorithm explanation

1. Read both input files and validate them with Pydantic. Compile one
   grammar branch for each function. Each branch pairs a function name with
   the exact keys and types of its arguments.
2. Give the model the catalog as compact function signatures and include the
   request using Qwen3's chat template. Encode the prompt and opening JSON
   syntax with the SDK.
3. Ask the SDK for next-token logits. Examine candidates in descending score
   order. Map each candidate ID to vocabulary bytes and check whether adding
   those bytes can still yield a complete call in the grammar. Mask rejected
   scores with negative infinity and append the first legal token.
4. Stop on a complete grammar match. Parse it as JSON and validate the
   function name, argument keys, and types against the catalog. Attach the
   original request and publish all results as a single JSON array.

## Design decisions

The LLM selects the function using the supplied catalog. The grammar uses a
fixed key order and compact JSON to keep syntax deterministic. Every declared
argument is required. Supported argument and return types are `string`,
`number`, `integer`, `boolean`, and `null`.

Strict validation rejects numeric strings for number fields, booleans for
integer fields, and non-finite numbers. The CLI reports malformed inputs,
missing files, and generation failures with a nonzero exit status. A
generation token limit bounds incomplete calls. The output is replaced
atomically after the full batch succeeds.

## Performance analysis

On an Intel Core i7-8665U with four inference threads and cached model files,
the CLI produced 11 correct, schema-valid calls from the 11 supplied prompts
in 252.47 seconds, including model initialization. The model runs once per
generated token and processes requests sequentially. The grammar constrains
structural validity. Function selection and argument extraction accuracy
depend on the model and prompt. Hardware and first-time downloads affect
elapsed time.

## Challenges faced

A vocabulary token may span several JSON characters or contain only part of
a UTF-8 character. The grammar checks the entire token byte sequence and
allows incomplete UTF-8 only where it can become part of a valid string. It
also enforces JSON escape rules and checks for valid surrogate pairs.
Function names and parameter keys come from the input files, so the grammar
works with other catalogs of scalar signatures.

## Testing strategy

Use `make lint` for style and type checks. Run the CLI on the supplied prompts,
then compare the output prompts, function names, argument values, and types
with the inputs and expected calls. Exercise malformed and missing files and
confirm they produce clear errors without replacing existing output.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [JSON specification, RFC 8259](https://www.rfc-editor.org/rfc/rfc8259)
- [Pydantic documentation](https://docs.pydantic.dev/)

AI assistance was used to review the assignment, adapt the CLI, grammar,
decoder, and validation code for the mandatory branch, draft this README,
and run verification checks.
