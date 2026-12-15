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

## Data

[data.py](data.py) generates the inputs with NumPy on the CPU:

- **Bijections:** each is a cubic warp, as in PeakCount: the cubic w with w(0) = 0, w(1) = 1, w′(0) = α and w′(1) = β, i.e. w(x) = (α+β−2)x³ + (3−2α−β)x² + αx.
- **Parameters:** w is monotone exactly when α, β ≥ 0 and α + β − √(αβ) ≤ 3. (α, β) is drawn uniformly from that region without rejection, split into a kite and an elliptic sector. With the same uniform numbers this gives exactly PeakCount's values.
- **Pairs:** the two bijections of a pair are drawn independently.
- **Sample points:** 0, 1/7, …, 1 (`linspace(0, 1, 8)`). So the first sample is always 0 and the last always 1.
- **Interface:** `generate_batch(batch_size, rng)` returns the samples `(batch_size, 2, 8)` as float32 and the parameters `(batch_size, 2, 2)` as (α, β) per bijection.

Models run on the GPU via torch-directml. The target and the training are not defined yet.

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
