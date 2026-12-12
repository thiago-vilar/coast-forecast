# Training of experiment 06

The network was trained once, on one RTX 3090, for 30 epochs (299 h). The checkpoint with the lowest validation CRPS
(epoch 21) is the one used everywhere in the paper; inference uses its EMA weights.

| File | Content |
|---|---|
| `experiment06.yaml` | every setting of the run, read from the training code's own summary |
| `logs/experimento06.jsonl` | one line per epoch: losses, validation CRPS/MAE/RMSE, CSI, learning rate, samples |
| `logs/experimento06_summary.json` | final summary written by the training code (configuration, data IDs, last epoch) |
| `logs/*_20260914*.log`, `logs/*_resume_*.log` | console of the first launch and of the resume after a DataLoader worker was killed |
| `logs/*preflight*.json` | automatic checks of data, masks and normalization before transfer and before training |

Cluster paths in the logs were replaced by `<network>`, `<data_zarr>`, `<conda-env>` and `<home>`.

To train again (GPU with bf16, ~24 GB):

```bash
cd network
cp .env.cluster.example .env          # then set OAF_DATA_ROOT
python -u run_pipeline.py --env-mode cluster --run-name experimento06 --fold 8 --epochs 30 --precision bf16
```

`network/PASSOS.md` is the step-by-step runbook used on the cluster (Portuguese), including the resume and
watchdog commands. The validation, calibration and blind-test evaluation files (`experimento06_validation_*.json`,
`experimento06_calibration_2020_2021.json`, `experimento06_blindtest_2022_2025_*.json`) are large and are in the
Zenodo data record.
