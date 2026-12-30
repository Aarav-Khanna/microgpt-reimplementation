# microgpt-reimplementation

My reimplementation of Andrej Karpathy's [microgpt](https://karpathy.github.io/2026/02/12/microgpt/), a tiny GPT in pure Python with no ML libraries. It trains on a list of names and learns to generate new ones.

I'm doing this as a learning exercise, to understand how a GPT works by rebuilding it piece by piece. I'm working from Karpathy's post and from the GPT-2 paper and code.

## How the code was written

I wrote the code in `microgpt.py` by hand, with no IDE autocomplete and no pasted AI-generated code.

This README and its charts are AI-generated.

## What it does

The script downloads 32,033 names, trains a small GPT on them one name at a time, then generates 20 new names. Everything is in one file, using only the Python standard library:

- **Tokenizer:** one token per letter, plus `<BOS>` and `<EOS>` to mark the start and end of a name (28 tokens).
- **Autograd engine:** a `Value` class that records every operation and works out the gradients by walking back through them.
- **Model:** a GPT with 1 layer, 4 attention heads and 3,776 parameters.
- **Training:** cross-entropy loss and the Adam optimizer, with a learning rate that falls to zero over the run.
- **Generation:** picks one letter at a time from the model's probabilities until it reaches `<EOS>`.

## Architecture

One call to `gpt()` takes one letter and returns 28 scores (logits), one for each possible next token. `x` is a list of 16 numbers all the way through.

```mermaid
flowchart TD
    T["Token embedding<br/>28 x 16"] --> A(("+"))
    P["Position embedding<br/>16 x 16"] --> A
    A --> N0["RMSNorm"]
    N0 --> N1["RMSNorm"]
    subgraph L["Transformer layer (x1)"]
        N1 --> ATT["Attention, 4 heads<br/>Q, K, V, O: 16 x 16 each"]
        KV[("KV cache<br/>earlier letters")] <--> ATT
        ATT --> R1(("+"))
        R1 --> N2["RMSNorm"]
        N2 --> MLP["MLP<br/>16 to 64, ReLU, 64 to 16"]
        MLP --> R2(("+"))
        R1 -. residual .-> R2
    end
    N0 -. residual .-> R1
    R2 --> H["Output head<br/>reuses the token embedding"]
    H --> O["28 logits"]
```

| Part | Shape | Parameters |
|---|---|---|
| Token embedding (also the output head) | 28 x 16 | 448 |
| Position embedding | 16 x 16 | 256 |
| Attention: Q, K, V, O | 4 matrices of 16 x 16 | 1,024 |
| MLP | 64 x 16 and 16 x 64 | 2,048 |
| **Total** | | **3,776** |

### One training step

```mermaid
flowchart LR
    A["Pick a name<br/>emma"] --> B["Tokens<br/>BOS e m m a EOS"]
    B --> C["gpt() on<br/>each letter"]
    C --> D["Average loss<br/>-log P(next letter)"]
    D --> E["backward()<br/>fills in gradients"]
    E --> F["Adam updates<br/>all parameters"]
    F --> G["Reset<br/>gradients"]
    G -- next name --> A
```

### Differences from microgpt

| | microgpt | This version |
|---|---|---|
| Output head | its own matrix | shares the token embedding, as in GPT-2 |
| End of a name | `BOS` again | a separate `<EOS>` token |
| Training steps | 1,000 | 32,033 (every name once) |
| Initial weights | std 0.08 | std 0.05 |

## Results

A full run goes through all 32,033 names once. It took about 26 minutes on my Mac.

![Line chart of training loss falling from about 2.7 to about 2.2 over 32,033 steps, going below the letter-pair baseline of 2.45](assets/loss.png)

| | Loss per letter |
|---|---|
| Random guessing over 28 tokens | 3.33 |
| Predicting from only the previous letter (counted over the whole dataset) | 2.45 |
| **This model, last 1,000 training names** | **2.23** |

Beating the letter-pair count shows that the model uses more than just the previous letter. This is training loss: there is no separate test set yet.

### Generated names

The 20 names from a full run, at temperature 0.5:

```
shalon    selyn     alion     bishe     estan
kamirah   garica    barian    lanam     sara
kavia     kylan     amiel     cavon     zayles
zaya      coliel    rani      brian     tamiella
```

12 of these 20 are not in the dataset. The other 8, such as `sara` and `brian`, are.

Temperature controls how adventurous the picks are. These come from 1,000 names generated at each setting:

| Temperature | Already in the dataset | Examples |
|---|---|---|
| 0.5 | 44% | `kaia` `seri` `matare` `jamalli` `dyshar` `arice` |
| 1.0 | 11% | `sexton` `ila` `cenien` `hadten` `jaimiron` `clysania` |
| 1.5 | 5% | `rekoteon` `nalya` `tohtiyah` `wik` `talaaa` `meklyd` |

### What attention learned

Each row is the letter being read, and each column is a letter it can look back at. Darker means more attention.

![Heatmaps of attention weights for the four heads while reading the name charlotte](assets/attention.png)

On this name, head 2 looks almost only at `<BOS>`, while the others spread their attention over the letters in different ways.

The charts and the temperature table come from a second full run, using a copy of the script with a fixed random seed that also saved the losses and weights. The script itself sets no seed, so each run gives different names.

## Running it

It needs only Python 3 and an internet connection to download the dataset:

```bash
python3 microgpt.py
```

For a quick try, set `training_steps = 1000`, which takes about a minute.

## Ideas for improvements

**Measure it better**
- Hold out some names as a test set, to see how much is learning and how much is memorizing.
- Remove duplicates: only 29,494 of the 32,033 names are unique.

**Make it faster**
- Port it to PyTorch with batches and masked attention, checking the logits against this version.
- Skip building the autograd graph while generating.

**Improve the architecture**
- Add a final RMSNorm before the output head, as Llama does.
- Replace the position embedding with RoPE.
- Try SwiGLU instead of ReLU in the MLP.
- Try more layers, more heads and a larger embedding size.

**Improve the training**
- Average the gradients over several names per update.
- Add learning rate warmup and weight decay (AdamW).
- Train for several epochs, reshuffling each time.

**Scale up**
- Train on real text instead of names, with a BPE tokenizer.

## Credits

- [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) by Andrej Karpathy
- The names dataset, from [makemore](https://github.com/karpathy/makemore)
- GPT-2: [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and [code](https://github.com/openai/gpt-2)
