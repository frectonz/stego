# stego

Hide a secret message inside an ordinary-looking cover text of the **same token
length**, and recover it exactly with the right key. Rust implementation of
[*LLMs can hide text in other text of the same length*](https://arxiv.org/abs/2510.20075)
(Norelli & Bronstein, 2025).

## Quickstart

```
cargo build --release

KEY="I woke up early today and finally had time to write about how my week went."
echo -n "The vault opens at dawn; bring the second key." > secret.txt

stego encode --key "$KEY" --input secret.txt --output cover.txt
stego decode --key "$KEY" --input cover.txt  --output revealed.txt
```

`cover.txt` is a plausible, unrelated text; `revealed.txt` matches `secret.txt`
exactly. The model downloads from Hugging Face on first run and is cached under
`~/.cache/huggingface`. `--key`, `--model`, and `--kprime` must match on both sides.

stego runs on the Apple GPU (Metal) on macOS and on the CPU elsewhere. Those compute
slightly different numbers, so a cover must be decoded on the **same kind of hardware**
it was encoded on.

## Models

Pick with `--model` (default `smollm2-1.7b`); bigger models write more natural covers:

| preset | size |
|---|---|
| `smollm2-135m` | ~105 MB |
| `gemma3-1b` | ~0.8 GB |
| `smollm2-1.7b` | ~1 GB |
| `phi2` | ~1.6 GB |
| `qwen3-4b` | ~2.5 GB |
| `qwen2.5-7b` | ~4.7 GB |
| `llama3.1-8b` | ~4.9 GB |

## Writing the key

The key is a continuation seed, not an instruction — these are base models. Write it
as the *opening* of the cover and the model continues it. To get a cover that reads as
a standalone message rather than a mid-sentence fragment:

- **End the key at a sentence boundary**, so the cover begins a fresh sentence.
- **Frame a concrete, self-contained topic** (a journal entry, a review), so the
  continuation reads as a complete passage on its own.

The key is secret and never transmitted; the wrong key decodes to gibberish, not the
secret. Share the cover file exactly as written — even leading whitespace is part of it.
