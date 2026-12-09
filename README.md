# Mini GPT from scratch (PyTorch)

A small GPT-2-style decoder-only transformer, written from scratch in PyTorch and trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) with the GPT-2 BPE tokenizer.
Everything (data loading, tokenization, model, training loop, sampling) lives in one notebook: [`gpt.ipynb`](gpt.ipynb).

## What's inside

- **Tokenizer:** GPT-2 BPE via `tiktoken` (50,257 tokens); stories are separated by `<|endoftext|>`
- **Model:** pre-norm transformer with causal self-attention (fused `scaled_dot_product_attention`), GELU MLP,
  learned positional embeddings, tied input/output embeddings, scaled residual init
- **Training:** AdamW (no weight decay on biases/norms), linear warmup + cosine LR decay, gradient clipping,
  fp16 mixed precision, train/val loss and perplexity logged during training
- **Sampling:** temperature + top-k, stops at the end-of-story token

## Default configuration

| Setting | Value |
|---|---|
| Layers / heads / embedding | 8 / 8 / 512 (~51M params) |
| Context length | 256 tokens |
| Data | first 300k TinyStories stories (~60M tokens) |
| Steps | 8000, batch size 32 |
| Peak LR | 5e-4 |

All hyperparameters are in the second code cell of the notebook.

## Run it

**Google Colab (recommended)**
1. Upload `gpt.ipynb` to [Colab](https://colab.research.google.com).
2. Runtime → Change runtime type → **T4 GPU**.
3. Run all cells. The first cell installs `tiktoken` and `datasets`.

Expected: a few minutes to load/tokenize the data, then roughly an hour of training on a free T4
(lower `max_iters` or `batch_size` if you want it shorter or hit out-of-memory errors).

**Locally** (needs a CUDA GPU for reasonable speed)
```bash
pip install -r requirements.txt
jupyter notebook gpt.ipynb
```

## Results

Samples from the default configuration (~51M params, temperature 0.7, top-k 40):

> **Once upon a time**, there was a little boy named Timmy. Timmy loved to play outside in the sun. One day, he found a shiny red jewel on the ground. He picked it up and showed it to his mom.
>
> "Look, mom! I found a jewel!" Timmy said.
>
> "That's amazing, Timmy. Let's keep it safe," his mom said.

> **One day, a little girl named Lily** went to the park with her mom. They saw a big slide and Lily wanted to go first. Her mom said, "Be careful, Lily. The slide is very high."
>
> Lily climbed up the slide and slid down very fast. She felt very happy. [...] "Thank you for playing with me. I had a great day."

The model produces coherent short stories with consistent characters and dialogue. Typical remaining flaws are small
logic slips and occasional repetition, as expected for a ~51M-parameter model.

For comparison, an earlier smaller run (6 layers, 384 dim, ~30M params, 100k stories) reached val loss ≈ 2.06
(perplexity ≈ 7.9) and produced noticeably more repetitive text ("the dog and his dog and the dog").

## Notes

- The notebook saves a checkpoint to `gpt_tinystories.pt` (git-ignored).
- Earlier versions of this project were a character-level model on Tiny Shakespeare; the BPE + TinyStories
  version gives much more coherent text at this model size.
