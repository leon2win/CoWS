# CoWS reproduction

This is a runnable reproduction of **CoWS: Self-Supervised Representation
Pre-Training for Cross-Machine Fault Diagnosis**.  It preserves the paper's
core experiment: a waveform and its STFT spectrogram are encoded separately,
then paired representations are aligned by a symmetric batch contrastive loss.

## Data contract

Put a pickle file at `Data/<machine>/load<condition>.pkl`.  It must contain a
dictionary mapping class identifiers to arrays shaped
`[samples_per_class, signal_length]`.  Classes must have the same sample count.
The upstream project names machines `Bearing`, `HITBearing`, `HUSTBearing`, and
`XJTUBearing`.

## Commands

```bash
python main.py                              # structural smoke test
python CoWS.py --dataset Bearing --load 0  # pre-train
python Evaluation.py --label_ratio 0.01    # linear evaluation
```

`Checkpoint/CoWS_<dataset>_load<load>.pth` is written after pre-training.
Reported paper metrics cannot be validated without the original dataset splits
and the authors' released checkpoint; neither is bundled in this workspace.
