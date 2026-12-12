# Architecture (experiment 06)

`network/oceanatmo/model.py`, class `OceanAtmoForecastNet`, 64,306,059 parameters. A longer description in
Portuguese, with tensor shapes at every stage, is in `network/painel_arquitetura_rede.md`.

**Inputs** for an issue day D (batch of one):

* fast branch: 16 daily ERA5 fields, D−16 … D−1, 25 channels, 241 × 481;
* slow branch: D−64 … D−17 summarized as 12 four-day means, same channels;
* ocean branch: the last 12 complete ORAS5 months, 5 channels, with a sea mask and the age of each month;
* fixed fields (land–sea mask, orography) and a calendar encoding.

**Encoder.** A five-level U-Net encoder (64, 128, 192, 256, 384 channels) with GroupNorm (8 groups). ConvLSTM cells
(Shi et al., 2015) at levels 2, 3 and 4 (hidden 192, 256, 384) carry a spatial memory through the 16 fast days.
The slow branch is encoded separately and enters at the bottleneck.

**Ocean branch.** Partial (masked) convolutions (Liu et al., 2018) ignore land cells; channels 32, 64, 128, 256;
attention over the 12 months; latent width 256.

**Coupling at the bottleneck** (about 4° per cell, 16 × 31):

1. FiLM (Perez et al., 2018): the ocean sets a gain γ and a shift β for each atmospheric channel, h' = γ ⊙ h + β;
2. gated cross-attention: h' = h + tanh(α) · Attention(h, ocean), with α initialized at 0 so the gate starts closed;
3. a latent graph of 6 blocks lets distant regions exchange information in one step.

**Decoder** back to the 41 × 25 coastal grid, one map per lead D+0 … D+8.

**Output head** (`network/oceanatmo/losses.py`, contract `shifted_hurdle_v2`): per cell and lead, the probability of
rain (≥ 1 mm) and a mixture of three Gamma distributions for the amount. Band probabilities are areas under the same
distribution, so the six INMET bands are always coherent.

**Loss**: negative log-likelihood (weight 1.00) + exceedance cross-entropy at 1, 10, 20, 50, 100 mm (0.10) + soft
FSS (0.10) + gradient term (0.05); extra weight on land cells (+0.5) and on the RMR (+0.3).

Ablation switches (`--no-recurrence`, `--no-ocean`, `--no-graph` in `network/train.py`) exist but no ablated network
was trained for the paper.
