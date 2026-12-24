# Flower Pollination Algorithm for Feature Selection

A from-scratch implementation of Yang's Flower Pollination Algorithm, applied to
choosing feature subsets on a fake-news dataset. Coursework for Optimisation
Techniques, NSUT.

Nothing here is wrapped around a library implementation. The Levy flight, the
two pollination operators and the switching rule are written from the equations
in the original paper.

## The algorithm

A flower is a candidate solution: a binary vector over the feature set, where a
1 means that feature is selected. Each iteration moves every flower using one of
two operators, chosen by a switch probability `p`:

**Global pollination** (`r < p`) models cross-pollination by insects and birds.
The step size comes from a Levy distribution, so most moves are small but
occasional long jumps reach parts of the space a Gaussian walk would not.

```
x_i^(t+1) = x_i^t + γ · L(λ) · (g_best − x_i^t)
```

**Local pollination** (`r ≥ p`) models self-pollination by wind or gravity. The
flower steps along the difference between two other randomly chosen flowers.

```
x_i^(t+1) = x_i^t + ε · (x_j^t − x_k^t),   ε ∈ [0, 1]
```

Levy step sizes are generated with Mantegna's algorithm. Candidates are
thresholded back to binary after each move.

`docs/theory.md` has the longer write-up: the biological motivation, the four
rules of FPA, and the full derivation of the Levy step.

## Objective functions

Two are implemented, both minimised.

**`domain`** scores a subset from the credibility columns in the dataset. It
rewards subsets that carry mutual information with the label and that lean on
trust and source reputation, penalises clickbait and plagiarism signals, and
charges for subset size.

**`accuracy`** wraps a classifier. It scores a subset by cross-validated
accuracy, the mean absolute pairwise correlation inside the subset
(redundancy), and the fraction of features switched on (sparsity). Logistic
regression or random forest, selectable at the command line.

Weights for both are passed in as dictionaries, so they can be retuned without
touching the search.

## Parameters

| Flag | Meaning | Default |
| --- | --- | --- |
| `--flowers` | population size `n` | 20 |
| `--switch` | switch probability `p`; higher means more global search | 0.8 |
| `--iterations` | generations | 50 |
| `--lam` | Levy exponent `λ`; lower gives longer jumps | 1.5 |
| `--mi-init K` | seed the population with the top `K` features by mutual information instead of starting from noise | off |
| `--seed` | seed for `numpy` and `random` | 42 |

Yang suggests `p = 0.8` and `λ ≈ 1.5` as general defaults; Draa argues for
`p = 0.2` where local refinement matters more. Both are reachable from the
command line.

## Running it

```bash
pip install -r requirements.txt

# credibility-based objective
python src/run.py --objective domain --mi-init 10

# wrapper objective around a random forest, with a convergence plot
python src/run.py --objective accuracy --estimator rf --iterations 50 --plot convergence.png
```

The random-forest wrapper evaluates a 5-fold cross-validation per candidate, so
a full run of 20 flowers × 50 iterations takes a while. Logistic regression is
much faster for experimenting with the parameters.

## Data

`data/fake_news_dataset.csv` — 4,000 articles, 24 columns, labelled Fake or
Real and roughly balanced. Thirteen columns are numeric and form the search
space: sentiment, word and character counts, image and video flags,
readability, shares, comments, a satire flag, trust score, source reputation,
clickbait score and plagiarism score. The `id` column is dropped as an
identifier, and the free-text and categorical columns are left out of this
version.

## Layout

```
src/fpa.py          the algorithm: Levy flight, pollination operators, search loop
src/objectives.py   the two cost functions and the mutual-information helper
src/run.py          CLI: loading, wiring, convergence plot
docs/theory.md      background write-up
data/               the dataset
```

## Reference

Yang, X.-S. (2012). *Flower Pollination Algorithm for Global Optimization.*
Unconventional Computation and Natural Computation, LNCS 7445, 240–249.

## Authors

Ayana Kumar (2023UCA1877) and Kriti Mathur (2023UCA1845).
