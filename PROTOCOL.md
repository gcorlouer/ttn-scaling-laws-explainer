# Experimental protocol: the four-model comparison

**Is a tree tensor network closer to a deep ReLU network than today's tractable models
are, in how fast it learns each level of a hierarchy?**

Written 11 December 2026, before any experiment was run. This is the comparison to run
first: four models, one task, three depths, sized to finish in a few hours on rented
GPUs. It is fixed in code as the stage `core` (`src/ttn_scaling/stages.py`);
`python -m ttn_scaling.sweep list --stage core` prints its 48 jobs.

The broader plan of 10 December (eight models, classification, controls, an anchor on
the published setting; stages `s0` to `s5`) is kept in
[`docs/extended_protocol.md`](docs/extended_protocol.md). It uses the same code and can
be run afterwards. Section 10 lists what the present comparison gives up by being
small.

## 1. Question

Tree tensor networks (TTNs) are multilinear, so their training dynamics are far more
amenable to analysis than those of deep ReLU networks. They are a useful toy model of
deep learning only if they learn the way deep networks do. Two claims are tested:

* **C1, scaling law.** On data with a hierarchical structure, the number of training
  steps a TTN needs to reach each level of the hierarchy follows the law of a deep ReLU
  network of the same connectivity, and it does so more closely than two tractable
  models: a one-hidden-layer ReLU network, and the deep ReLU network itself with its
  features frozen (its linearisation, the "lazy" network).
* **C2, hierarchical feature learning.** The TTN reaches those levels the way the deep
  ReLU network does: by building, from the bottom up, internal representations that no
  longer distinguish synonyms.

"Steps" are online steps: every batch is new, so the number of steps is the number of
samples seen divided by the batch size. All times below are in samples.

The evidence would be about one synthetic data model at depths 3 to 5, one tensor
network and one deep ReLU network.

## 2. Data: the Random Hierarchy Model

The RHM (Cagnetta et al. 2024) is a probabilistic grammar on a fixed binary tree of
depth L. There are v symbols at every level. Each symbol of a level has m production
rules, each rewriting it as a pair of symbols of the level below. The m·v pairs used at
a level are distinct, so a pair of symbols has at most one parent: the m rules of one
symbol are *synonyms*. A sentence is drawn by picking the root symbol uniformly and
applying uniformly chosen rules down to the d = 2^L tokens. A grammar is drawn at random
from a seed.

**Task: next-token prediction.** The model sees the first d − 1 tokens and predicts the
last. The best possible prediction is computable exactly, and so is the best prediction
that only uses the last 2^ℓ − 1 tokens of the context, for each ℓ. This gives L + 1
exact *floors*: E_ℓ is the loss of the best predictor limited to the last 2^ℓ − 1
tokens, measured above the unrestricted optimum (E_0 uses no context, E_L = 0). A
learner that has understood ℓ levels of the tree sits at E_ℓ. The quantity tracked
during training is the *excess loss*: the mean KL divergence from the exact optimal
prediction to the model's prediction, on a fixed test set of 32,768 sentences. It goes
to zero for a perfect model, so the loss floor is removed exactly, with no fitted
constant. One training curve has L milestones, so a law (time against level) can be
read from a single run.

**Grammar: v = 8, m = 4** (half of all symbol pairs are grammatical). Exact floors, mean
over grammar seeds 0, 1, 2 (`python -m ttn_scaling.sweep floors`):

| depth | tokens | E_0 | E_1 | E_2 | E_3 | E_4 |
|---|---|---|---|---|---|---|
| 3 | 8 | 1.371 | 0.771 | 0.306 | 0 | |
| 4 | 16 | 1.560 | 0.922 | 0.430 | 0.145 | 0 |
| 5 | 32 | 1.622 | 0.966 | 0.486 | 0.197 | 0.059 |

The published experiments on next-token prediction mostly use v = 16, m = 4. Their last
floor at depth 5 is 0.016 nats, below the residual optimiser noise seen in the pilot;
with v = 8, m = 4 it is 0.059. A floor differs between grammar seeds by up to 0.16
nats, so every run is scored against the floors of its own grammar.

A grammar has v·m^(d−1) distinct sentences: 1.3·10^5 at depth 3, 8.6·10^9 at depth 4,
3.7·10^19 at depth 5. Online training at depth 3 revisits sentences, so a slow model can
succeed there by memorising; reports flag such times with †. Depth 3 is run because it
is cheap. The claims rest on depths 4 and 5.

## 3. The four models

| model | role | what it is | width | trainable parameters at depth 3 / 4 / 5 |
|---|---|---|---|---|
| **TTN** | the model under test | binary tree tensor network, one core per node, no weight sharing | bond 16 | 17 k / 39 k / 82 k |
| **LCN** | the deep ReLU network | locally connected ReLU network, filter = stride = 2, L layers, no weight sharing | 256 | 413 k / 956 k / 2.04 M |
| **lazy LCN** | rival: the tree and the depth, without feature learning | the LCN linearised around its initial weights | 256 | as the LCN |
| **shallow ReLU** | rival: feature learning, without depth | one hidden layer on the whole input | 8192 | 532 k / 1.06 M / 2.11 M |

### Why these four

* **The LCN is the deep ReLU network with the TTN's connectivity.** In both, a unit of
  level ℓ sees one pair of children of level ℓ − 1, along the grammar's tree, and
  nothing is shared between positions. The two differ in one thing: bilinear cores
  against ReLU layers. A CNN shares its filters, which changes the published law (a
  factor m between levels instead of m²); a fully connected network has no tree. Either
  would change two things at once.
* **The shallow ReLU network** is the standard tractable model of feature learning. It
  has a nonlinearity and learns features, but has no depth.
* **The lazy LCN** is the opposite control. It has the LCN's tree, depth, width and
  initial weights, but its features are frozen, which is the regime in which a deep
  network is tractable (a kernel method). If a model only needed the right tree to
  reproduce the LCN's schedule, the lazy LCN would reproduce it. If the lazy LCN falls
  behind while the TTN keeps up, the TTN's match is not explained by connectivity
  alone.

So each rival removes one ingredient of the deep network, and each is a model for which
theory exists. The TTN is claimed to be closer to the LCN than both.

### Left out, and why

* **A one-hidden-layer LCN** (hidden units that each see one patch). At any width it
  computes a sum of functions of single patches, with no interaction between patches.
  The best predictor of that form was computed directly (a convex fit,
  `pilot/local_ceiling.py`, output in `pilot/local_ceiling.txt`). At depth 4, with
  patches of two tokens, its excess loss stays at 0.66 to 0.73 over the three grammars,
  above the threshold of level 2 (0.60 to 0.66) on each of them: it can pass level 1
  and nothing else, whatever its training dynamics. With patches of four tokens it
  stays at 0.37 to 0.41 and passes levels 1 and 2 only (threshold of level 3: 0.23 to
  0.26). It would stall for lack of expressivity, which says nothing about how it
  learns.
* **A deep linear network**, for the same reason: a softmax of a sum over tokens stays
  at 0.83 to 0.87 at depth 4 (level 1 only). It is a rival in the extended protocol.
* **Shared weights (CNN, TTN with shared cores), models without a built-in tree (MLP,
  copied-input TTN), classification, and all controls.** They are in the extended
  protocol.

### Tree tensor network

* A leaf is the vector [1, one-hot(token)], of dimension v + 1. Component 0 is a
  constant channel.
* A core A combines two child vectors a and b bilinearly: out_k = Σ_pq a_p b_q A_pqk.
  There is no nonlinearity. The top core outputs the logits.
* Bond dimension χ = 2v = 16. The exact solution needs χ = v + 1: cores that hold the
  grammar's rules as 0/1 entries reproduce the optimal predictor. The tests check this
  through the whole evaluation pipeline (excess loss below 10^-5).
* For next-token prediction the tree is contracted towards the predicted token: the
  subtrees to the left of the path from the root to the last token are contracted
  upwards; one further core per level (the *trunk*) combines the message coming down
  the path with the sibling subtree; the last trunk core outputs the v logits. The
  network is multilinear in the d − 1 context leaves.
* Initialisation ("constant channel"). Each core starts as: constant in, constant out
  (A_000 = 1); each child passed through by an orthogonal block scaled by 1/√2; small
  Gaussian noise elsewhere (standard deviation 0.3/√χ). The network starts as a
  constant plus a sum of single-token terms, with a signal that does not vanish with
  depth. In the pilot a plain zero-mean Gaussian initialisation did not leave chance at
  depths 4 and 5. The claim is about TTNs with this initialisation, as claims about
  ReLU networks are about networks with a variance-preserving one.

### LCN and shallow ReLU network

* Input: one-hot tokens made zero-mean and unit-norm, as in the published setup. For
  the LCN a constant dummy token fills the place of the token to predict, so the tree
  of patches is complete.
* LCN: L layers of filter and stride 2 with biases and ReLU, then a linear readout from
  the single top position. Shallow: one hidden ReLU layer on the concatenated tokens,
  then a linear readout.
* Standard parametrisation: weights of variance gain²/fan-in, readout of variance
  1/width, biases at zero.

### Lazy LCN

With w0 the initial weights of the LCN and f its output (the logits), the lazy LCN is

    f_lazy(x; w) = f(x; w0) + ∇_w f(x; w0) · (w − w0)

trained on w with the same loss, optimiser, batch and data as the LCN. It is the
first-order expansion of the network in its weights:

* its features, the gradients of the LCN's outputs at initialisation, never change, so
  it cannot learn representations;
* its logits are linear in w, so training it is a convex problem (a linear model with
  956 k weights at depth 4, under a softmax);
* before the first update it is the LCN: same output, same gradient. For the same
  grammar seed and initialisation seed, a lazy LCN run is the linearisation of the
  paired LCN run around that run's own starting point, on the same data;
* it has as many trainable parameters as the LCN.

It is the kernel model of this LCN at its finite width. The kernel regime of deep
convolutional networks has been analysed in the infinite-width limit (Cagnetta, Favero
and Wyart 2023); what the linearised network of width 256 does on the RHM is measured
here, not assumed.

### Parameter counts

The models are not matched in parameter count: the TTN has about 25 times fewer
parameters than the LCN and the shallow network. Matching would need a TTN far wider
than the task requires or ReLU networks too narrow to train well. The extended protocol
varies the widths (its control e).

## 4. Training

The same for the four models.

* **Online.** A fresh batch of 128 sentences at every step.
* **Optimiser.** Adam (β1 = 0.9, β2 = 0.999, ε = 10^-8), constant learning rate, no
  weight decay, no warm-up.
* **Learning rates.** 10^-4, 3·10^-4, 10^-3, 3·10^-3 for every model, extended where
  the best rate lies at a border (section 5.2).
* **Replicas.** Three grammar seeds × two initialisation seeds per learning rate.
* **Paired data.** The data stream and the initial weights depend on the grammar seed
  and the initialisation seed only. Two models with the same pair of seeds see the same
  sentences in the same order, as do runs that differ in learning rate. Comparisons are
  made within pairs.
* **Sample budget.** The same for every model at a depth: 10^7 samples at depth 3,
  3·10^7 at depth 4, 10^8 at depth 5.
* **Weight averaging.** Besides the current weights the trainer keeps an average in
  which update n has weight proportional to n^9, roughly the mean over the last tenth
  of the run so far. Milestones are read from the averaged weights, which carry less
  optimiser noise. The window is a fixed fraction of the elapsed time, so it delays
  every milestone by the same small factor.
* **Stopping.** A replica is finished when its averaged excess loss has stayed below a
  quarter of the last threshold for three evaluations, or when its loss is no longer
  finite. A job (one model, one depth, one learning rate) ends when its six replicas are
  finished, or at the budget.
* **Evaluation.** 16 evaluations per decade of samples, from 1,024 samples on. Milestone
  times are resolved to about 0.14 in ln(samples), 15%.

## 5. Measurements

### 5.1 Unlock times

Level ℓ is *unlocked* when the excess loss falls below a threshold θ_ℓ between two
floors and stays there for two consecutive evaluations. For ℓ < L the threshold is the
geometric mean √(E_(ℓ−1)·E_ℓ). The last level has no floor below it; its threshold
continues the last ratio, θ_L = E_(L−1)·√(E_(L−1)/E_(L−2)). The crossing is interpolated
between evaluations on logarithmic axes.

| depth | θ_1 | θ_2 | θ_3 | θ_4 | θ_5 |
|---|---|---|---|---|---|
| 3 | 1.03 | 0.49 | 0.19 | | |
| 4 | 1.20 | 0.63 | 0.25 | 0.084 | |
| 5 | 1.25 | 0.68 | 0.31 | 0.108 | 0.033 |

(Mean over grammar seeds.) A run gives the vector (t_1, …, t_L). Level 1 only needs the
statistics of adjacent token pairs, which every model here can learn. It is kept in all
comparisons because it fixes the start of the staircase: a model that passes level 1 on
time and then stalls has a spacing that can be bounded from below (section 5.3).

### 5.2 Choice of the learning rate

A *condition* is a model at a depth. Its learning rate is selected by one rule, the
same for every model:

1. the rate whose replicas get deepest (the highest level unlocked by at least two
   thirds of them);
2. among those, the rate with the smallest median time for that level;
3. if still tied, the smaller rate.

If the selected rate is the smallest or the largest of the grid, the report marks it
"(edge)". The next rate on that side is then run for that condition (recipe in section
7) and the analysis repeated. If the added rate is selected in turn, one more is added;
after two additions on a side the condition is reported with its mark.

Selection and measurement use the same runs, which favours every model equally.

### 5.3 Closeness of two models

For a model M and the LCN on the same grammar seed and initialisation seed, let
d_ℓ = ln(t_ℓ of M / t_ℓ of the LCN) for the levels ℓ = 1..L that the LCN unlocked.

* D_abs = mean of |d_ℓ|: do the two reach each level at the same time?
* D_shape = mean of |d_ℓ − c|, with the constant c that makes it smallest (the median
  of the d_ℓ): is the spacing between levels the same? A common factor on all times,
  such as a different effective learning rate, does not count. D_shape compares the
  scaling laws; e^c is reported as the *time shift*.

Both are in units of ln(samples); 0.69 is a factor of two. They are computed per pair
of seeds and averaged, with a 95% bootstrap interval over the six pairs.

**Levels M did not unlock.** Its time is then only known to exceed the samples it was
given, so d_ℓ is only bounded from below. The scores reported are the smallest values
that any unlock times compatible with the run could give, printed with "≥". They are
true lower bounds, not estimates. A model that unlocked level 1 on time and nothing
else within a budget far beyond the LCN's times gets a large bound on both scores. A
model that unlocked nothing gets no bound on D_shape (it is 0).

The budgets are the same for all four models so that these bounds are stated at the
number of samples the TTN and the LCN were given.

### 5.4 Margin over a rival

Two distances that are each "small" or "large" do not say whether they differ. For each
rival and each pair of seeds:

    margin = D(rival, LCN) − D(TTN, LCN)

computed for D_abs and for D_shape. The report gives the mean margin over the six pairs
with a 95% bootstrap interval, and the number of pairs in which it is positive (the TTN
is the closer one).

* If the rival stalled, its distance is a lower bound and so is the margin ("≥").
* If the TTN missed a level that the LCN reached in a pair, the sign of that pair's
  margin is not determined. The pair is listed as *open* and left out of the mean.

### 5.5 Yardsticks

Reported next to every distance to the LCN:

* the **noise floor**: the same score between the two initialisation seeds of the LCN
  on one grammar. A distance of that size means nothing;
* the **rate step**: the same score between the LCN at its selected learning rate and
  at the neighbouring rate of the grid. The selected rate is only the best of a
  half-decade grid, so two models can differ by about this much for that reason alone.

The report also prints the measured ratios t_(ℓ+1)/t_ℓ beside the published
asymptotic spacing for networks without weight sharing, a factor m² = 16 per level
(Cagnetta and Wyart 2024; Cagnetta et al. 2025). In the pilot at depth 4 the ratios were
between 2.6 and 7 for the TTN and the LCN: these sizes are not in the asymptotic regime.
The comparison between the TTN and the LCN does not depend on it.

### 5.6 Synonym tests

For each height h from 1 to L − 1, take a context and change the subtree under the
second-to-last symbol of height h in two ways: redraw its rule and everything below (a
synonym: the optimal prediction is unchanged), or replace the symbol by another one.
The *sensitivity ratio* is the change caused by the synonym divided by the change
caused by the new symbol: 1 means synonyms are told apart, 0 means they are not.

* **Output test**, all four models. The change is the total-variation distance between
  predictions. A model at the optimum has ratio 0 by construction, so this test repeats
  what the loss says. It is reported as a check.
* **Internal test**, TTN, LCN and shallow network. The change is the squared distance
  between hidden representations, each unit standardised over the probe set, as in
  Cagnetta and Wyart (2024, section 4.3). The representation is the layer that can
  first hold the symbol of height h and nothing below it: the nodes of height h in the
  TTN, the pre-activations of layer h + 1 in the LCN (a pre-activation is linear in the
  layer below, so layer h itself cannot be invariant; their footnote 3). The shallow
  network has one layer, used for every h.
* The lazy LCN has no internal test: its features are fixed by construction.

The *invariance time* of height h is when the ratio falls below 0.5 and stays there.

## 6. What would count as support, and what would not

Stated before the runs. Everything is read at the selected learning rate, at depths 4
and 5; depth 3 is reported beside them.

**H1, reach.** The TTN unlocks every level that the LCN unlocks (at least two thirds of
the replicas). *Against:* the TTN stops at a lower level than the LCN at every learning
rate, after the edge rule has been applied.

**H2, closer than both rivals.** For the shallow network and for the lazy LCN, the
margin in D_shape (section 5.4) is positive. The margin in D_abs is reported beside it
but depends on the choice of rate by several tenths (section 9), so the reading rests on
D_shape. Three outcomes are possible for each rival at each depth:

* *closer*: the interval of the mean margin lies above zero (a lower bound whose
  interval lies above zero counts);
* *not closer*: the rival unlocked every level the LCN did, and the interval includes
  zero or lies below it;
* *undetermined*: the rival stalled and the interval of its lower bound includes zero,
  or pairs are open.

*Against:* "not closer" for either rival at depth 4 or 5.

**H3, how close.** The size of D_shape from the TTN to the LCN, against the yardsticks:

| D_shape, TTN to LCN | reading |
|---|---|
| within twice the noise floor, or within the rate step if that is larger | the same law at this resolution |
| above that | a law of its own, closer to the LCN's than the rivals' if H2 holds |

A small D_shape with a time shift far from 1 means the same law in another unit of time;
that supports C1 and the shift is reported. In the second row the direction of the
deviation is reported (which levels come early or late).

**H4, hierarchical features.** For the TTN and for the LCN, and each height h: the
internal sensitivity ratio falls below 0.5 no later than level h + 1 is unlocked (within
one evaluation step), and the invariance times are ordered by height. *Against:* a TTN
at low excess loss whose internal ratios stay near 1 (it would be predicting well
without synonym-invariant features), or invariance times that are not ordered while the
LCN's are.

How the outcomes combine:

| outcome | conclusion |
|---|---|
| H1, H2 for both rivals, H4; H3 in the first row | C1 and C2 supported on this task: the TTN learns the hierarchy on the LCN's schedule |
| H1, H2 for both rivals, H4; H3 in the second row | the TTN learns every level through hierarchical features, on a schedule closer to the LCN's than either rival's but not the same: a qualitative toy model. The deviation is the result to report |
| H2 holds against the shallow network only | depth matters, but the tree with frozen features does as well as the TTN: the scaling law does not show that the TTN learns like a deep network. C2 then rests on H4 alone |
| H2 holds against the lazy LCN only | the task does not separate a deep from a shallow learner at these sizes |
| H2 "undetermined" for a rival | say so; that rival needs a larger budget |
| H1 fails | the TTN does not reach what the LCN reaches: against C1 |
| H4 fails for the TTN and holds for the LCN | the TTN gets there by other means: against C2 |

## 7. The stage

The stage `core` has 48 jobs: 4 models × 3 depths × 4 learning rates. A job trains the
six replicas of one model at one depth and one learning rate (three grammar seeds × two
initialisation seeds) side by side in one process.

| depth | budget, every model | jobs | replicas |
|---|---|---|---|
| 3 | 10^7 samples | 16 | 96 |
| 4 | 3·10^7 | 16 | 96 |
| 5 | 10^8 | 16 | 96 |

One job per learning rate, because the rates of a model can then run at the same time
on different GPUs, and a rate at which all six replicas have learned everything stops
without waiting for a slower one. The analysis puts the rates of a model back together.

The budgets come from the pilot (section 9). At depth 4 the LCN unlocked its last level
after 0.8·10^6 samples; 3·10^7 is 36 times that. Neither the TTN nor the LCN has been
run at depth 5: with the pilot's factor of about 6 between levels the LCN would need
about 5·10^6 samples, with the published factor 16 about 1.3·10^7; the budget of 10^8 is
20 or 8 times that.

Order:

1. **Machines.** `scripts/setup_vast.sh` on each, then on one of them
   `python -m ttn_scaling.bench --stage core` and
   `python -m ttn_scaling.sweep estimate --stage core --bench bench.json`. If the
   measured total exceeds three times the estimate of section 8, decide before
   launching whether to keep depth 5, and record the decision.
2. **Launch** (README, "Running on rented GPUs").
3. **Completeness.** `python -m ttn_scaling.sweep status --stage core` must report all
   48 jobs done before the tables are read.
4. **Analysis.** `python -m ttn_scaling.analyze --stage core`.
5. **Edge rule.** For a condition marked "(edge)", run the missing rate and analyse
   again. For the lazy LCN at depth 4 with 3·10^-3 selected, for example:

   ```bash
   python -m ttn_scaling.sweep run --stage core --only L4-v8m4-lcn-lazy --lrs 0.01
   ```

   `--lrs` replaces the grid of the stage; `--only` keeps the jobs whose name contains
   the text (`L4-v8m4-lcn-w256` selects the LCN without the lazy LCN). The new job lands
   in the same results folder and the analysis merges it into its condition.

No replica is excluded from any table. Replicas that diverge count as not having
reached their remaining levels. A results folder that holds a run made with other
settings is never reused: the run stops and says so.

### Where each quantity appears

| quantity | where |
|---|---|
| unlock times, ratios, final excess, † and (edge) flags | `report.md`, first table of each depth; `conditions.csv` |
| D_abs, D_shape, intervals, time shift, noise floor, rate step | `report.md`, second table; `closeness.csv` |
| margins of the TTN over each rival | `report.md`, third table; `margins.csv` |
| invariance times against unlock times | `report.md`, "Synonym test" |
| per-replica values | `replicas.csv` |
| curves, unlock times, internal sensitivities, all learning rates | `curves_*`, `unlock_*`, `probe_*`, `lr_*` figures |

## 8. Compute

From `python -m ttn_scaling.sweep estimate --stage core`. Hours of one job (one learning
rate), if it uses its whole budget:

| depth | TTN | LCN | lazy LCN | shallow | the 16 jobs of the depth |
|---|---|---|---|---|---|
| 3 | 0.02 | 0.05 | 0.07 | 0.05 | 0.8 GPU-hours |
| 4 | 0.07 | 0.22 | 0.34 | 0.24 | 3.5 |
| 5 | 0.26 | 1.27 | 2.00 | 1.31 | 19.3 |

**Total: 23.6 GPU-hours, about $9 at $0.40 per GPU-hour.** The jobs are independent, so
the wall-clock time is set by the number of GPUs. The 48 jobs are split into groups of
similar duration, one per GPU:

| GPUs | wall-clock, longest group |
|---|---|
| 1 | 23.6 h |
| 2 | 11.8 h |
| 4 | 5.9 h |
| 8 | 3.0 h |
| 12 or more | 2.0 h |

More than 12 GPUs do not help: the longest single job (one rate of the lazy LCN at
depth 5) takes 2.0 hours. In each group the short jobs run first; with 12 GPUs depths 3
and 4 are complete after about 0.7 hours, and the analysis can be run on them while
depth 5 continues.

These numbers rest on assumptions, none measured on a GPU:

* an effective throughput of 2 TFLOP/s on the arithmetic, which is counted from the
  layer sizes with a backward pass taken as two forward passes: 1.35·10^17
  floating-point operations in all;
* 1 ms of fixed time per training step, which is what bounds the TTN (its arithmetic is
  negligible);
* a lazy LCN step costing 5/3 of an LCN step and its evaluation 3 times as much. On a
  CPU, 30 steps at depth 4 gave 1.5 and 1.2;
* a price of $0.40 per GPU-hour.

The first two could each be wrong by a factor of three in either direction. `bench`
replaces them with measurements in a few minutes, which is why it comes first. The
table charges every job its whole budget. The rivals are expected to use it; the TTN and
the LCN stop early at the rates that work. Memory is not a constraint: the largest
optimiser state is 0.4 GB.

## 9. What is known so far: the pilot

A CPU pilot was run while designing the extended protocol. Scripts and raw logs are in
[`pilot/`](pilot/README.md). It differs from this protocol in ways that matter: earlier
code, one seed, batch 64, smaller ReLU widths (LCN 128, shallow 2048), no weight
averaging, and evaluations too far apart to time level 1. It motivates the design; it
is not a result.

**Depth 4**, one seed. Samples at which levels 2, 3 and 4 were unlocked, with the
definitions of section 5.1:

| model | learning rate | level 2 | level 3 | level 4 | final excess |
|---|---|---|---|---|---|
| TTN | 10^-3 | 16 k | 110 k | 285 k | 0.028 |
| TTN | 3·10^-4 | 41 k | 328 k | 1.05 M | 0.016 |
| LCN | 10^-3 | 21 k | 135 k | 825 k | 0.010 |
| LCN | 3·10^-3 | 12 k | 97 k | not within 3 M | 0.18 |
| shallow ReLU | 10^-3 | 389 k | not within 3 M | not within 3 M | 0.31 |

Distances to the LCN over levels 1 to 4 with these single runs (level 1 unresolved, so
equal for all): TTN D_abs 0.38, D_shape 0.28, time shift ×0.79; shallow ReLU D_abs ≥ 1.83,
D_shape ≥ 0.78.

Read with caution, the pilot is compatible with H1 and H2 against the shallow network,
and suggests the second row of H3: the TTN unlocked the last level sooner after the
third than the LCN did (t_4/t_3 of 2.6 against 6.1), while t_3/t_2 was 6 to 7 for both.
Whether this survives seeds, widths, batch size and depth 5 is what the stage measures.

Other observations used in the design:

* One step down the rate grid multiplied the TTN's unlock times of levels 2, 3 and 4 by
  2.6, 3.0 and 3.7: a D_abs of 1.11 and a D_shape of 0.12 between a model and itself.
  Hence the rate step as a yardstick, and D_shape for H2 and H3.
* One grid step above the best rate can fail outright (the LCN at 3·10^-3). Hence four
  rates and the edge rule.
* Residual excess at a constant rate after 3 M samples: TTN 0.033, LCN 0.010; with an
  average of the weights the TTN's fell to 0.011. Hence weight averaging, and a grammar
  whose last threshold at depth 5 is about 0.03 (0.025 to 0.041 over the three grammar
  seeds) and not a quarter of that.

**Never run:** the lazy LCN, beyond checks that it is the linearisation it should be
and seconds-long dry runs; the TTN and the LCN at depth 5 on this task; batch 128; the
widths of this protocol; anything on a GPU.

## 10. Limits and open risks

What this comparison gives up by being small (each is covered by a stage of the
extended protocol):

* **No anchor on the published laws.** The LCN is trained with Adam in the standard
  parametrisation; the published experiments use plain SGD in a mean-field
  parametrisation. That this code's LCN behaves as published is not checked here
  (stage `s0`, 13.5 GPU-hours at the same assumptions, does it). The comparison between
  the four models does not need it; a statement about "the published scaling law" does.
* **One pair.** No weight-shared pair and no model without a built-in tree. The claim
  is "like a deep ReLU network of the same connectivity, when the tree is given".
* **No controls**: initialisation of the TTN, plain SGD, batch size, widths, a second
  grammar, permuted inputs.
* **No classification**, so no law in the depth.

Risks within the comparison:

* **Narrow range.** A "law" here is four or five points, before the asymptotic regime.
  Agreement at depths 4 and 5 does not show agreement at depth 10.
* **The lazy LCN is untested.** Its learning-rate grid is the LCN's and has not been
  piloted. Its training problem is convex, so a rate that is off costs time and leaves
  more noise but cannot trap it; the edge rule applies. Its outcome is open: it may
  stall early (then H2 is easy to read) or follow the LCN for several levels (then the
  third row of the table in section 6 applies).
* **Bounds for the rivals** depend on the budgets. If a rival is slow but not stalled,
  its margin can be "undetermined" at 10^8 samples.
* **Depth 5 is the expensive part** (19 of 24 GPU-hours) and has no pilot for the TTN
  and the LCN. If the LCN does not unlock level 5 within 10^8 samples at any rate, the
  comparison at depth 5 is over the levels it did unlock, and says so.
* **Learning-rate resolution.** Half a decade between rates. One step of the grid
  changed D_shape by 0.06 to 0.17 in the pilot, so a D_shape below about 0.15 cannot be
  told from the effect of the grid; the pilot's 0.28 between TTN and LCN is about twice
  that. If the distinction between the two rows of H3 matters, both models can be rerun
  at intermediate rates with `--lrs`.
* **The last level.** Its threshold is an extrapolation, not a midpoint between two
  floors, and the pilot's clearest deviation between TTN and LCN sits there. The
  residual excess is in every table to tell a difference in learning from a difference
  in optimiser noise.
* **Few seeds.** Six pairs on three grammars; pairs on the same grammar are not
  independent, so the bootstrap intervals are rough.
* **Parameter mismatch** (section 3) and **the TTN's initialisation**, which is part of
  the model tested.
* **Depth 3** is within reach of memorisation (section 2).

## 11. Choices and reproducibility

Choices the published papers do not fix, to be reported with any result: biases in the
ReLU networks (present, initialised at zero); the scale of the first ReLU layer
(variance 1/2 per patch input for the LCN); the readout from the last position only;
Adam's constants; the weight average and its exponent; the thresholds of section 5.1;
the dummy token's value (v^(-1/2) in every component); the test set size; the
standardisation floor in the internal synonym test; the expansion point of the lazy LCN
(the initial weights, output at initialisation kept).

Every job records its full configuration, the git commit, the library versions and the
device in `config.json`. Grammar, test set, probe set, initialisation and data stream
are functions of the seeds in the configuration. The tests (`python -m pytest -q`) cover
the grammar and the exact predictors against brute force, the exact TTN solution, the
linearised model (equal to the network before the first update, linear in its weights,
expansion point never moved), the trainer (replica independence, a job split per
learning rate reproducing the unsplit one, exact resume, refusal to mix
configurations), the stage definitions and the split over machines, the scores (lower
bounds and margins included) and the analysis on planted data.

## References

* F. Cagnetta, L. Petrini, U. M. Tomasini, A. Favero, M. Wyart, "How Deep Neural
  Networks Learn Compositional Data: The Random Hierarchy Model", Phys. Rev. X 14,
  031001 (2024). [arXiv:2307.02129](https://arxiv.org/abs/2307.02129)
* F. Cagnetta, M. Wyart, "Towards a theory of how the structure of language is acquired
  by deep neural networks", NeurIPS 2024.
  [arXiv:2406.00048](https://arxiv.org/abs/2406.00048)
* F. Cagnetta, A. Favero, A. Sclocchi, M. Wyart, "Scaling Laws and Representation
  Learning in Simple Hierarchical Languages: Transformers vs. Convolutional
  Architectures" (2025). [arXiv:2505.07070](https://arxiv.org/abs/2505.07070)
* F. Cagnetta, A. Favero, M. Wyart, "What Can Be Learnt With Wide Convolutional Neural
  Networks?", ICML 2023. [arXiv:2208.01003](https://arxiv.org/abs/2208.01003)
