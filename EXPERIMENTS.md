# How we compared CNNs on Caltech 101 Silhouettes

We wanted to know whether three convolutional blocks recognise a silhouette more reliably than one, and whether the answer changes with the hidden activation or the amount of training data. We compared the networks on the same images within each repetition. The most useful quantity for this question is the difference between two accuracies on the same test set.

## 1. Why we changed the evaluation

Our first experiment used one split (seed 42) to choose settings for every run. The search scored candidates on validation accuracy only. However, changing the seed for the main runs reassigned the same images to different subsets. This allowed some images that influenced our choices to appear in the later test sets.

We checked the original row indices and compared the pixel arrays themselves. Each range below covers the five original seeds. The two columns count different forms of overlap and should be read separately.

| Original train/validation/test split | Test rows also in the tuning validation set | Test rows identical to a training image in the same run |
|---|---:|---:|
| 80/10/10 | 69–98 | 3–5 |
| 40/20/40 | 319–364 | 19–22 |
| 10/10/80 | 684–716 | 23–37 |

For the revised experiment, we reserved the test images for each repetition before choosing any settings for that repetition. We kept exact copies together. The original measurements remain in the top level of `results/`. All revised measurements live in `results/grouped/`. We never pool the two sets of measurements.

## 2. What counts as a different image?

The [Caltech 101 Silhouettes dataset](https://people.cs.umass.edu/~marlin/data.shtml) contains 8,671 binary images of 28 by 28 pixels. We transposed each reshaped MATLAB row to recover its original orientation. The object is black (0) and the background is white (1). We converted the labels from 1–101 to integer indices 0–100.

We compared all 784 bits of each image. The 8,671 rows contain **8,625 distinct pixel patterns**. Eight patterns occur more than once, with group sizes 2, 2, 2, 2, 2, 3, 16 and 25. Every copy in each group has the same label. We kept all rows so the class frequencies and total sample size are preserved.

A practical example is the dollar bill class. It has 52 images, of which 25 have identical pixels. A 40% share of that class would contain about 21 rows. An exact class proportion would force us to break up the group. We kept it intact and allowed small departures from the target class proportions.

### How we made each partition

1. We calculated the number of examples of each class in each subset using a stratified split. These counts set the targets. We discarded the provisional row assignments.
2. We placed repeated groups in decreasing order of size. Among subsets with enough room for the group in that class, we sampled in proportion to the remaining quota. If the group was too large for any subset, we used the largest remaining quota, breaking ties by seed.
3. We filled the remaining places with unique images. When a group exceeded its quota, we adjusted the class counts. We moved singleton places between subsets using the smallest increase in squared deviation from the target counts.
4. We checked that every row occurs exactly once, every class is present in all three subsets, and every repeated pattern belongs to a single subset. We saved these indices for replay.

| Train/validation/test | Training rows | Validation rows | Test rows | Minimum training rows per class |
|---|---:|---:|---:|---:|
| 80/10/10 | 6,935 | 868 | 868 | 25 |
| 40/20/40 | 3,468 | 1,734 | 3,469 | 13 |
| 10/10/80 | 867 | 867 | 6,937 | 3 |

Seeds 0–4 give five paired repetitions for each split. Within a repetition, every network uses the same indices and the same seed for initialisation and batch shuffling. Different architectures have different weight shapes. The seed controls the random draws without implying identical weights. Images may change roles across repetitions, so the five scores are repeated holdout measurements on one dataset.

## 3. What we held fixed and why

Each baseline block applies a 3 by 3 convolution with stride 1 and one pixel of zero padding, the chosen activation, and 2 by 2 max pooling with stride 2. Padding makes pooling the only operation that reduces spatial resolution. In the three-block network the side length falls from 28 to 14 to 7 to 3.

| Network | Filters by block | Inputs to the classifier | Trainable parameters |
|---|---|---:|---:|
| One block | 128 | 25,088 | 2,535,269 |
| Three blocks | 32, 64, 128 | 1,152 | 209,125 |
| One block with global average pooling | 128 | 128 | 14,309 |

The final feature at a single location has a theoretical receptive field of 4 by 4 input pixels after one block and 22 by 22 after three. The shallow network still supplies the classifier with all 14 by 14 locations in each of 128 maps. This explains why a shallower network can have a much larger classifier. The comparison varies both depth and the allocation of parameters. It cannot isolate depth from every other architectural change.

Each image has one label. We used 101 output scores and cross-entropy, which applies log-softmax and negative log-likelihood together. The predicted class is the index of the largest score. Softmax preserves that ordering. We can therefore obtain the same prediction directly from the scores.

We chose Adam for its adaptive update sizes and kept the moment decay factors at 0.9 and 0.999 throughout. Fixing those factors lets us compare learning rates without changing how the optimiser averages gradients and squared gradients.

## 4. How we selected settings

Each of the 15 split and seed combinations has its own search. Only the training and validation arrays enter a search fit. We used the three-block network to limit the cost of tuning and kept the selected settings fixed across depths and extensions within that repetition. This can favour the three-block model, so the comparison concerns shared settings rather than the best possible settings for each architecture.

| Stage | What we varied | Additional fits per partition |
|---|---|---:|
| A | ReLU learning rates 0.0001, 0.0005, 0.001 and 0.003 crossed with batches of 32, 64 and 128, with no weight decay | 12 |
| B | L2 weight decay 0.0001, 0.0005 and 0.001 at the winning ReLU rate and batch size. The stage A winner also competes at zero decay | 3 |
| C | Sigmoid learning rates 0.0005, 0.001, 0.003 and 0.01 at the winning batch size and decay | 4 |

We ranked candidates by **highest validation accuracy**, using lower validation loss to break ties. Giving each activation its own learning rate avoids assuming that an update size which works well for ReLU is also suitable for Sigmoid. This is a staged search. We did not examine every interaction between the settings.

For each baseline and extension we trained a new instance with the selected settings. We restored the checkpoint with the best validation accuracy, again breaking ties by lower validation loss, and evaluated it once on the test subset. The test results are descriptive comparisons of the specified models. We did not use them to change the search.

### Why we count updates

With batches of 128, one pass over 6,935 training images gives 55 updates. One pass over 867 images gives only seven. An equal number of epochs would give the larger training set almost eight times as many updates.

Let S be the number of batches per epoch, including the final partial batch. We checked validation at complete epochs and used the following rules.

- **Minimum training.** We allowed early stopping from epoch ceil(1,200 / S). We tracked validation loss and eligible checkpoints from the first epoch. The learning rate stayed constant.
- **Patience.** We stopped after max(10, ceil(800 / S)) consecutive epochs without a loss decrease greater than 0.0001, once the minimum was reached. The ten-epoch floor avoids stopping after very few validation measurements.
- **Maximum training.** We stopped at epoch ceil(6,000 / S) at the latest. This permits fewer than S extra updates to finish the last epoch. For S = 55 the limit is 110 epochs, or 6,050 updates.

The lower limit gives slowly improving models time to learn. The upper limit bounds the cost of all 415 fits. We chose the limits in advance and did not optimise them in the search. The best checkpoint can precede the stopping epoch.

## 5. What the additional runs test

We used the largest and smallest training sets to compare the same changes under different amounts of supervision. We held the selected baseline settings fixed. Each change has a specific comparison.

| Change | Where we applied it | Question |
|---|---|---|
| Batch normalisation (BN) | Before each activation in the three-block models, omitting convolution biases | Does normalising the inputs to the activation help both activations? |
| Dropout | Immediately before the ReLU models' classifier at probability 0.5 | Does randomly masking half the features help the larger classifier more? |
| BN and dropout together | Three blocks with ReLU | Does dropout add anything after normalisation? |
| Horizontal flips | With probability 0.5 during training only, on top of BN and dropout | Does showing reflected shapes help beyond those two changes? |
| Global average pooling (GAP) | Average each 14 by 14 feature map in the one-block ReLU model | How much accuracy remains when the classifier loses the positions of those features? |

We chose 0.5 as a fixed, substantial amount of masking and to give the original and reflected orientations equal probability. We tested one strength of each change. The GAP comparison also changes the classifier size, so it cannot identify a unique cause of an accuracy difference.

**Run count.** We performed 15 × 19 = 285 tuning fits, 3 × 2 × 2 × 5 = 60 baseline fits and 2 × 7 × 5 = 70 extension fits. The four short timing measurements are separate from these 415 fits.

## 6. How to read the measurements

- **Test accuracy** counts correct classifications divided by the number of test rows. We report the arithmetic mean and sample standard deviation over five seeds. The standard deviation describes the spread of the five scores.
- **Balanced accuracy** averages the 101 class recall values with equal weight. An error on an uncommon class matters more here than it does in the overall score.
- **Paired differences** compare the two models for each seed first and then average the five differences in percentage points. Rounding occurs after subtraction. The flip comparison uses BN plus dropout as its immediate control.
- **Learning curves** average the runs still training at each epoch. We display epochs with at least three active seeds. Training accuracy is measured during updates, while validation accuracy uses the model at the end of the epoch. Late epochs can contain a different mix of seeds.
- **Time** includes training, validation and checkpoint handling, with device synchronisation before reading the end time. Test scoring and file writing are excluded from the recorded fit times.

### Timing check

The initial benchmark used a budget of 550 steps at batch size 64. There are 109 batches per epoch on 6,935 images, so this ran six complete epochs. Dividing by ten understated the cost. The revised benchmark requests ten epochs and divides by the epoch count returned by training. We used seed 0, the 80/10/10 partition, ReLU, learning rate 0.001 and zero weight decay. Each entry below is the mean time per epoch from one ten-epoch measurement.

| Device | One block | Three blocks |
|---|---:|---:|
| Apple GPU (MPS) | 0.4758 s | 0.2649 s |
| CPU | 1.4326 s | 1.8562 s |

These timings depend on this machine, batch size and implementation. They explain our choice of MPS. They do not predict the relative speed of the two models on other hardware.

## 7. What the paired results show

The 285 tuning fits took 1,199.05 seconds. The 60 baseline and 70 extension fits took another 751.77 seconds. This adds up to 32.5 minutes of training and validation on MPS. Across the 15 searches, 13 selected zero weight decay. ReLU selected a learning rate of 0.001 in 11 searches and 0.003 in four. The complete choices are in Table 2 of the report.

We subtracted the score of the second model from the first for each seed. The table gives the mean difference in percentage points, its sample standard deviation and the number of positive differences out of five.

| Comparison | 80/10/10 | 40/20/40 | 10/10/80 |
|---|---:|---:|---:|
| Three blocks minus one, ReLU | +3.76 ± 1.42 (5/5) | +3.33 ± 1.30 (5/5) | +2.76 ± 0.58 (5/5) |
| Three blocks minus one, Sigmoid | +8.78 ± 4.33 (5/5) | +7.83 ± 3.27 (5/5) | −1.26 ± 1.31 (1/5) |
| ReLU minus Sigmoid, one block | +8.92 ± 3.26 (5/5) | +9.81 ± 1.98 (5/5) | +2.83 ± 1.29 (5/5) |
| ReLU minus Sigmoid, three blocks | +3.89 ± 1.00 (5/5) | +5.31 ± 1.40 (5/5) | +6.84 ± 0.82 (5/5) |

**The exception matters.** Three blocks helped ReLU across all splits. With Sigmoid and only 867 training images, three blocks scored 49.6% against 50.9% for one. The deeper Sigmoid network reached 58.9% with batch normalisation. This improvement is consistent with the hidden activations being easier to optimise, although we did not record gradients or saturation directly.

**The comparison determines what dropout appears to do.** Adding dropout to the three-block ReLU baseline improved accuracy in all ten pairs across the two extension splits. Adding dropout after BN reduced the mean by 0.12 percentage points on 80/10/10 and 0.67 on 10/10/80. On 80/10/10 the changes in numbers of correct predictions were +11, +8, −8, −7 and −9 out of 868. That is one fewer correct prediction per run on average, with two seeds favouring dropout. We would choose BN alone for its simplicity and performance. Five repetitions give little support for a precise ranking between the two best models on this split.

**Spatial information and capacity changed together.** The one-block GAP model had 14,309 parameters and scored 30.4% on 80/10/10, against 68.8% for the flattened classifier. Its mean training accuracy in the selected epoch was only 30.4%. This result is consistent with underfitting. Its settings were chosen on a different architecture, so the drop cannot be attributed entirely to removing spatial positions.

## 8. How to check these results

Run `python verify_results.py` from the project root after installing the dependencies and providing the dataset. The audit reconstructs the partitions from the original pixels and seeds, checks the 415 expected records, replays validation selection and stopping from the histories and checks each test accuracy against the number of test rows. It verifies consistency of the saved records. Independently reproducing the predictions requires retraining, since we did not save model weights or per-image predictions.

| File in `results/grouped/` | What it records |
|---|---|
| `partitions.json` | Input and training code fingerprints, training budget, exact train, validation and test row indices |
| `best_hparams.json` | The 15 sets of training settings, keyed by split and seed |
| `runs.csv` | One row per fit, including checkpoint epoch, validation scores, test metrics and duration. Test fields are empty for tuning rows |
| `histories.json` | Per-epoch loss and accuracy for training and validation |
| `env_info.json` and `eda_summary.json` | Hardware and software, timings and dataset counts |

The results describe these networks on one dataset. The seeds share images across repetitions. The three split ratios also change the validation and test sets, and the settings can change with them. We can make paired comparisons within a split. Comparisons across splits are descriptive. A repeated pixel pattern is kept together, but a transformed or near-identical image may still appear in another subset.
