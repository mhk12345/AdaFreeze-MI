# AdaFreezeNet

Motor imagery decoding for new users without calibration.

This repository holds the code, the trained networks, and the scores of the paper *AdaFreezeNet: Correcting the misplaced decision boundary of motor imagery decoders for calibration-free use on unseen datasets*.

![AdaFreezeNet is trained once on public EEG and then follows each new user without labels](docs/overview.png)

Deep networks that were trained on other people often rank the trials of a new person well but place the decision boundary in the wrong spot. One hand is then recognized much less often than the other. AdaFreezeNet keeps the trained network frozen and moves only the decision threshold, with a running mean of the network's own outputs. It needs no labels and changes no weight.

## Results

Balanced accuracy for new people, with two classes unless stated. The gain is the effect of the running threshold, in percentage points with its 95% interval.

| Test | People | Trained threshold | AdaFreezeNet | Gain |
| --- | --- | --- | --- | --- |
| Three unseen datasets (Yang2025, Dreyer2023, Weibo2014) | 147 | 63.45% | 64.89% | +1.44 [1.03, 1.89] |
| OpenBMI, new people | 54 | 71.26% | 73.46% | +2.20 [1.35, 3.06] |
| BCI Competition IV-2a, new people, four classes | 9 | 47.77% | 50.15% | +2.38 [1.16, 3.54] |
| Test planned in advance on five further datasets | 136 | 64.33% | 66.21% | +1.88 [1.34, 2.51] |

The recall of the weaker hand rose by 10.8, 10.7, and 12.5 points in the three groups with two classes. None of these 337 people lost more than five points. The threshold does not help people whose trials the network cannot rank (AUC below 55).

## Quick start

Python 3.11 or later with numpy and PyTorch is enough to use the decoder.

```
git clone https://github.com/mhk12345/AdaFreeze-MI.git
cd AdaFreeze-MI
python -m pip install numpy torch
python tests/test_decoder.py
python examples/decode_a_stream.py
```

Decode one trial after the other:

```python
from adafreezenet import AdaFreezeNet

decoder = AdaFreezeNet("networks/matched/onset/db_atcnet-2026.pt")
for trial in session:              # 17 channels by 400 samples, in volts
    answer, probabilities = decoder.predict(trial)   # 0 left hand, 1 right hand
decoder.reset()                    # before the next person
```

Use the running threshold behind your own classifier:

```python
from adafreezenet import RunningThreshold

rule = RunningThreshold(k=10)
answer = rule.correct(log_probabilities).argmax()    # one trial, one value per class
```

### Input

| Property | Value |
| --- | --- |
| Channels, in this order | C1, C2, C3, C4, C5, C6, CP1, CP2, CP3, CP4, Cz, FC1, FC2, FC3, FC4, Fz, Pz |
| Reference | Mean of these 17 channels |
| Filter and sampling rate | 4 to 40 Hz, 160 Hz |
| Unit | Volts |
| Trial | 2.5 s (400 samples). The `onset` networks start with the imagery, the `shifted` networks 0.5 s later. |

For better accuracy, use a network from `networks/matched_aligned` with `AdaFreezeNet(path, align=True)`. It also aligns the input with the covariance of the trials recorded so far, still without labels.

## Folders

| Folder | Content |
| --- | --- |
| `adafreezenet` | The decoder: running threshold, running Euclidean alignment, and the network definitions |
| `networks` | 50 trained networks. `db_atcnet` is the backbone of AdaFreezeNet. `atcnet`, `eegnet`, and `eegnet_4_2` are the networks used for comparison. There are two windows and five random seeds of each. |
| `training` | Data splits, training policies, and the programs of the training runs |
| `adaptation` | T-TIME, Tent, SAR, and T3A on the same frozen networks |
| `confirmation` | The test planned in advance: plan, checksums, preparation of the public recordings, scoring, and the repetition with a causal filter |
| `source-study` | The library behind the training, the preparation of the public datasets, and the source-diversity experiment |
| `analysis` | Scores of every network for every person, and the statistics |
| `examples`, `tests` | A small example and the tests of the decoder |

AdaFreeze-MI, the name of this repository, is also the name of our meta-learning method. The paper compares it with the supervised training that AdaFreezeNet uses.

## Reproduce the paper

**1. The main numbers from the stored scores.** This takes less than a minute and also needs pandas.

```
python -m pip install pandas
cd analysis
python main_results.py
```

The other programs in `analysis` compute the score tables from the predictions of all networks. These predictions are not in this repository because of their size.

**2. The planned test from the public recordings.** Read `confirmation/PLAN.md` first. `prepare_confirmation.py` downloads the five datasets from the NEMAR catalogue and prepares them. `score_confirmation.py` applies the networks and prints the outcomes. The top of each file explains its arguments. `SEAL.json` holds the checksums that were stored before any network was applied to these recordings.

**3. The training.** Install the versions in `requirements.txt` with Python 3.12, then the library with `python -m pip install -e source-study`. `source-study/REPRODUCE.md` lists the public sources and prepares the training data, Yang2025, and Dreyer2023. `training/prepare_weibo.py` prepares Weibo2014. `training/run_last.py` trains the networks of AdaFreezeNet and needs a GPU. The meta-learning policies are in the function `fit` of `training/training.py`.

## Data

This repository contains no EEG recordings. All results use public datasets, which keep their own terms: PhysioNet EEGMMIDB, OpenBMI, Cho2017, Yang2025, Dreyer2023, Weibo2014, BCI Competition IV-2a and IV-2b, Stieger2021, GuttmannFlury2025, Brandl2020, Wang2025, and Zhou2021. Please cite them when you use them.

## Limits

The decoder was tested offline on recordings of healthy adults, with both classes used about equally often. If a user gives almost only one command, the threshold moves toward that command. This is research software and not a medical device.

## Credits

The backbone is DB-ATCNet by Zhou et al. (IEEE Access, 2024, [doi:10.1109/ACCESS.2024.3404634](https://doi.org/10.1109/ACCESS.2024.3404634)), with group and layer normalization in place of batch normalization. The adaptation methods follow the public code of [T-TIME](https://github.com/sylyoung/DeepTransferEEG) (MIT license) and the papers of Tent, SAR, and T3A. ATCNet, EEGNet, and Euclidean alignment follow their papers. Parts of the code were written with the help of AI tools and checked against the stored results.

## Citation

The paper is in preparation. Its reference will be added here.

## License

No license has been chosen yet. Until then, all rights are reserved.
