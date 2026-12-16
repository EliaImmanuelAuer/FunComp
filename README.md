# FunComp

A 1D CNN that takes two random bijections of [0, 1], sampled at the same points, and outputs one sequence of the same length.

## Sizes

All sizes come from a = c = e = 3:

| Symbol | Value | Meaning | Constant in [model.py](model.py) |
|---|---|---|---|
| b = 2^a | 8 | sample points per bijection | `NUM_SAMPLES` |
| d = 2^c | 8 | convolution layers | `NUM_LAYERS` |
| f = 2^e | 8 | channels of the hidden layers | `CHANNELS` |

## Network

[model.py](model.py) defines `FunCompNet`:

| Layer | Operation | Channels | Length |
|---|---|---|---|
| 1 | conv-3 → BN → ReLU | 2 → 8 | 8 |
| 2–7 | conv-3 → BN → ReLU | 8 → 8 | 8 |
| 8 | conv-3 | 8 → 1 | 8 |

- **Convolutions:** kernel 3 with zero padding 1, so the length stays at 8 throughout. The receptive field of each output is 17 points, wider than the input, so every output position sees all 8 samples of both bijections.
- **Biases:** the 7 convolutions followed by BN have none, since BN would remove them. The final convolution has one.
- **Input and output:** input `(batch, 2, 8)`, one channel per bijection; output `(batch, 1, 8)`.
- **Parameters:** 1,337: 1,200 in the first 7 convolutions, 112 in BN and 25 in the final convolution (24 weights, 1 bias).
- **Variant without BN:** `FunCompNet(batch_norm=False)` has no BatchNorm; instead every convolution is affine (has a bias): 7 × (conv-3 → ReLU), then the final conv-3. 1,281 parameters. train.py selects it with `BATCH_NORM = False`.

## Data

[data.py](data.py) generates the inputs with NumPy on the CPU:

- **Bijections:** each is a cubic warp, as in PeakCount: the cubic w with w(0) = 0, w(1) = 1, w′(0) = α and w′(1) = β, i.e. w(x) = (α+β−2)x³ + (3−2α−β)x² + αx.
- **Parameters:** w is monotone exactly when α, β ≥ 0 and α + β − √(αβ) ≤ 3. (α, β) is drawn uniformly from that region without rejection, split into a kite and an elliptic sector. With the same uniform numbers this gives exactly PeakCount's values.
- **Pairs:** the two bijections of a pair are drawn independently.
- **Sample points:** 0, 1/7, …, 1 (`linspace(0, 1, 8)`). So the first sample is always 0 and the last always 1.
- **Interface:** `generate_batch(batch_size, rng)` returns the samples `(batch_size, 2, 8)` as float32 and the parameters `(batch_size, 2, 2)` as (α, β) per bijection.

Models run on the GPU via torch-directml.

## Training

[train.py](train.py) trains `FunCompNet` to output the **composition u(v(xᵢ))**, where u is the bijection in input channel 0 and v the one in channel 1. The target is computed exactly from the two cubics' parameters; v(xᵢ) generally lies between the sample points, so the network has to interpolate u.

- **Data:** fresh pairs for every batch (NumPy, seed 0).
- **Loss:** mean squared error over the 8 outputs.
- **Optimizer:** by default Schedule-Free AdamW as in PeakCount: learning rate 2.5e-3, linear warmup over the first 5% of all steps, default betas, no weight decay. [optim.py](optim.py) is copied from PeakCount; it runs entirely on DirectML. Training happens at the gradient point y; evaluation and the saved weights use the averaged weights x.
- **Schedule:** batch 64 and 200 steps per epoch, as in PeakCount (12,800 pairs per epoch), for 5 epochs, a tenth of PeakCount's 50.
- **BatchNorm:** the running statistics are collected during training, at y. So before every evaluation they are reset and re-estimated at x on 50 fresh batches of 64 pairs (seed 2, the same batches every time, no gradients).
- **Evaluation:** the test MSE on 16,384 fixed pairs (seed 1), after every epoch and once before training (epoch 0). As a reference, outputting xᵢ itself gives a test MSE of 0.0421.
- **Outputs:** each run writes `runs/<date>_<time>/` with `config.json`, `log.csv` (one row per evaluation), `model.pt` (the final weights x with recalibrated BN statistics, ignored by git) and `training.png`.

### First run

`runs/2026-12-15_21-04-23`, 1,000 steps in 0.7 minutes:

| Epoch | Training MSE (at y) | Test MSE (at x) |
|---|---|---|
| 0 | – | 0.645 |
| 1 | 0.0852 | 0.00277 |
| 2 | 0.00226 | 0.00130 |
| 3 | 0.00165 | 0.000887 |
| 4 | 0.00126 | 0.000704 |
| 5 | 0.00113 | **0.000561** |

![Test and training MSE per epoch of the first run](runs/2026-12-15_21-04-23/training.png)

- **It learns the composition:** after 5 epochs the test MSE is 75 times lower than that of outputting xᵢ (0.0421). The root mean squared error is about 0.024 on values in [0, 1].
- **Still improving:** the test MSE drops in every epoch, by about 20% in the last one.
- **The test MSE is below the training MSE** for two reasons, not because of overfitting (every training pair is new). The training MSE is the mean over the whole epoch, including its earlier, worse steps, while the test MSE is measured at the epoch's end. And the training MSE is measured at the gradient point y, the test MSE at the averaged weights x.

### 50 epochs

`runs/2026-12-15_21-07-08`: the same settings with 50 epochs (10,000 steps, warmup over the first 500), in 5.5 minutes:

| Epoch | Training MSE (at y) | Test MSE (at x) |
|---|---|---|
| 0 | – | 0.645 |
| 1 | 0.263 | 0.0218 |
| 5 | 0.00140 | 0.000756 |
| 10 | 0.000912 | 0.000394 |
| 20 | 0.000708 | 0.000252 |
| 30 | 0.000487 | 0.000191 |
| 40 | 0.000336 | 0.000159 |
| 50 | 0.000292 | **0.000138** |

![Test and training MSE per epoch of the 50-epoch run](runs/2026-12-15_21-07-08/training.png)

- **Four times better than the 5-epoch run:** the test MSE of 0.000138 is about 300 times lower than that of outputting xᵢ (0.0421). The root mean squared error is about 0.012.
- **Still improving, but slowly:** the test MSE fell by about 13% over the last 10 epochs.
- **A slower start:** after 5 epochs this run is at 0.000756, worse than the 5-epoch run's 0.000561. The warmup is 5% of all steps, so here it lasts 500 steps instead of 50, and the learning rate is still rising during the first 2.5 epochs.

### 500 epochs

`runs/2026-12-15_21-51-31`: the same settings with 500 epochs (100,000 steps, warmup over the first 5,000), in 69.6 minutes:

| Epoch | Training MSE (at y) | Test MSE (at x) |
|---|---|---|
| 0 | – | 0.645 |
| 5 | 0.00700 | 0.00513 |
| 50 | 0.000342 | 0.000121 |
| 100 | 0.000196 | 0.0000677 |
| 200 | 0.000100 | 0.0000409 |
| 300 | 0.0000748 | 0.0000309 |
| 400 | 0.0000707 | 0.0000269 |
| 500 | 0.0000597 | **0.0000253** |

![Test and training MSE per epoch of the 500-epoch run](runs/2026-12-15_21-51-31/training.png)

- **Five times better than the 50-epoch run:** the test MSE of 2.5·10⁻⁵ is about 1,700 times lower than that of outputting xᵢ (0.0421). The root mean squared error is about 0.005.
- **Levelling off:** the test MSE still fell in almost every epoch, but only by about 6% over the last 100 epochs, against 25% over epochs 200–300.
- **Already better at epoch 50:** 0.000121 against the 50-epoch run's final 0.000138, despite a learning rate that only reached its full value at epoch 25.

### Examples

The first 16 of the fixed test pairs with the 500-epoch model ([visualizations/examples.py](visualizations/examples.py)). The columns are the pairs; the rows are function 1 (u), function 2 (v), the actual composition u(v(x)) and the prediction. Each plot shows the 8 samples as dots, connected by a natural cubic spline, on [0, 1] × [0, 1]. The prediction row also shows the actual composition as a faint line and gives the MSE over the 8 points.

![16 test pairs: u, v, the actual composition u(v(x)) and the prediction](visualizations/examples.png)

The predictions cover the actual compositions almost exactly; the faint lines behind them are hardly visible. The MSE of the 16 examples ranges from 4.6·10⁻⁶ to 4.7·10⁻⁵, with a mean of 2.5·10⁻⁵, equal to the test MSE. With the 50-epoch model, the same 16 examples had a mean of 1.3·10⁻⁴ and visible wobbles in #0, #1 and #5.

### With and without BatchNorm

`runs/2026-12-16_12-08-10`: the variant without BN and with affine convolutions, trained exactly like the 50-epoch BN run (same optimizer, schedule, seed and test set; no BN recalibration), in 4.0 minutes. [comparisons/compare_runs.py](comparisons/compare_runs.py) draws the test MSE of both:

![Test MSE per epoch of the 50-epoch runs with and without BatchNorm](comparisons/bn_vs_affine.png)

| Epoch | Test MSE with BN | Test MSE without BN (affine) |
|---|---|---|
| 0 | 0.645 | 0.386 |
| 1 | 0.0218 | 0.0490 |
| 5 | 0.000756 | 0.00172 |
| 10 | 0.000394 | 0.00116 |
| 25 | 0.000229 | 0.000667 |
| 50 | **0.000138** | 0.000299 |

- **BatchNorm helps:** without it the test MSE after 50 epochs is 2.2 times higher. The BN model is ahead in every epoch after the initialization.
- **The gap is largest in the middle:** about 3 times at epochs 10–25, shrinking to 2.2 by epoch 50; the affine model was still improving a little faster at the end (by 21% over the last 10 epochs, against 13%).
- **Faster per epoch:** 4.0 minutes against 5.5, since there is no BN to compute and no recalibration before each evaluation.

### The ResNet paper's optimizer

`runs/2026-12-16_12-20-18`: the BN model for 50 epochs with `OPTIMIZER = "sgd"`, the optimizer of the ResNet paper, in 4.8 minutes. Everything else is as in the 50-epoch Schedule-Free run (batch 64, 200 steps per epoch, seed 0, test set, BN recalibration before each evaluation).

- **SGD** with momentum 0.9 and learning rate 0.1, as in the paper.
- **Weight decay** 1e-4 (L2, added to the gradient), only on the convolution weights, not on the BN parameters or the final bias.
- **Schedule:** the learning rate is divided by 10 when the training error plateaus, as in the paper's ImageNet training. Here: torch's `ReduceLROnPlateau` with its defaults (patience 10 epochs, relative threshold 1e-4, no floor), stepped with each epoch's mean training MSE. log.csv records each epoch's learning rate.

![Test and training MSE per epoch with the ResNet paper's optimizer](runs/2026-12-16_12-20-18/training.png)

| | Schedule-Free AdamW | SGD as in the ResNet paper |
|---|---|---|
| Test MSE after 5 epochs | 0.000756 | 0.00107 |
| Test MSE after 50 epochs | **0.000138** | 0.000142 |
| Lowest test MSE (epoch) | 0.000138 (50) | 0.000123 (46) |
| Minutes | 5.5 | 4.8 |

- **About as good after 50 epochs:** 0.000142 against Schedule-Free's 0.000138.
- **Very noisy at learning rate 0.1:** in epochs 10–39 the test MSE jumped between 0.00020 and 0.0020 from epoch to epoch, while the training MSE crept down only slowly.
- **One reduction:** the training MSE plateaued after epoch 39, so epochs 40–50 ran at learning rate 0.01. The training MSE then halved at once (0.00119 → 0.00052), and the test MSE settled between 0.00012 and 0.00046. Its lowest value, 0.000123 after epoch 46, is below Schedule-Free's, but the last epoch is higher again.

### 500 epochs: Schedule-Free AdamW vs. SGD

`runs/2026-12-16_12-27-29`: the SGD setup above for 500 epochs, in 38.4 minutes. Its first 50 epochs are identical to the 50-epoch SGD run (same seeds, and the plateau rule doesn't depend on the run length). [comparisons/compare_runs.py](comparisons/compare_runs.py) compares its test MSE with the 500-epoch Schedule-Free run:

![Test MSE per epoch over 500 epochs: Schedule-Free AdamW vs. SGD](comparisons/sf_vs_sgd_500.png)

Its own chart: [runs/2026-12-16_12-27-29/training.png](runs/2026-12-16_12-27-29/training.png).

| Epoch | Schedule-Free AdamW | SGD (learning rate in that epoch) |
|---|---|---|
| 5 | 0.00513 | 0.00107 (0.1) |
| 50 | 0.000121 | 0.000142 (0.01) |
| 100 | 0.0000677 | 0.000158 (0.01) |
| 200 | 0.0000409 | 0.000103 (0.001) |
| 300 | 0.0000309 | 0.0000970 (10⁻⁸) |
| 500 | **0.0000253** | 0.0000970 (10⁻⁸) |

- **Schedule-Free AdamW wins clearly:** 2.5·10⁻⁵ against 9.7·10⁻⁵, 3.8 times lower. SGD's lowest test MSE, 9.2·10⁻⁵ after epoch 203, is still above Schedule-Free's value at epoch 200 (4.1·10⁻⁵).
- **SGD is ahead only at the start:** it is better in 17 of the 500 epochs, all among the first 46: mostly while Schedule-Free's learning rate is still warming up (25 epochs here), and twice, epochs 42 and 46, just after SGD's first cut to 0.01.
- **SGD froze after about 210 epochs.** The plateau rule cut the learning rate after epochs 39 (to 0.01) and 162 (to 0.001), and then, since the cuts no longer helped, every 11 to 21 epochs: 10⁻⁴ from epoch 212, 10⁻⁵ from 223, 10⁻⁶ from 234, 10⁻⁷ from 255 and 10⁻⁸ from 266, where torch's `ReduceLROnPlateau` stops (it ignores reductions smaller than 10⁻⁸). From then on the weights hardly change: the training MSE stays at about 1.4·10⁻⁴ and the test MSE at 9.7·10⁻⁵. Without a floor, the last 230 epochs were wasted.

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
