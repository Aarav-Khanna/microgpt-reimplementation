# microgpt-reimplementation

My reimplementation of Andrej Karpathy's [microgpt](https://karpathy.github.io/2026/02/12/microgpt/), a tiny GPT in pure Python with no ML libraries. It trains on a list of names and learns to generate new ones.

I'm doing this as a learning exercise, to understand how a GPT works by rebuilding it piece by piece. I'm working from Karpathy's post and from the GPT-2 paper and code.

## How the code was written

I wrote the code in `microgpt.py` by hand, with no IDE autocomplete and no pasted AI-generated code.

This README is AI-generated.

## Status

Work in progress.

- [x] Load the names dataset and build the character vocabulary
- [x] Autograd engine (`Value`), with a backward pass over the computation graph
- [x] Parameter initialization
- [ ] Forward pass (attention and MLP)
- [ ] Training loop
- [ ] Generating names

One planned difference from microgpt: the token embedding matrix will also be used as the output head, as in GPT-2, to save parameters.

## Running it

It needs only Python 3 and an internet connection to download the dataset:

```bash
python3 microgpt.py
```

For now it prints some information about the dataset and the parameter count.

## Ideas for later

- Improve on the architecture. microgpt makes a lot of simplifications and is inefficient on purpose.
- Scale up the parameters and the data.

## Credits

- [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) by Andrej Karpathy
- The names dataset, from [makemore](https://github.com/karpathy/makemore)
- GPT-2: [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and [code](https://github.com/openai/gpt-2)
