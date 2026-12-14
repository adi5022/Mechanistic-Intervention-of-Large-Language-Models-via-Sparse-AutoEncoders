# Mechanistic-Intervention-of-Large-Language-Models-via-Sparse-AutoEncoders

Inference-time editing of GPT-2 Small through sparse autoencoder (SAE) features. Features of a pretrained SAE (`gpt2-small-res-jb`, layer 8, `blocks.8.hook_resid_pre`) are scaled during the forward pass so that a chosen next word, usually a true answer that GPT-2 ranks below first, becomes its top prediction. No retraining and no weight changes. Only the change caused by the edit is added to the residual stream, so SAE reconstruction error is not injected.

## Results

### Main comparison: gradient descent against a fixed-strength sweep

300 held-out CounterFact prompts whose true answer starts at rank 2 to 1000. Both methods draw from the top 200 SAE features over all prompt positions ([Entry 29](docs/Research_Journal/29.md), GTX 1660 Ti).

| Method | Target reached rank 1 | Median same-prompt KL | Mean time per prompt |
|---|---|---|---|
| Sweep, mute 0.6 / boost 0.5 | 94 / 300 (31.3%) | 0.259 | 49.7 s |
| Sweep, mute 1.0 / boost 2.0 (same 0x to 3x range as below) | 161 / 300 (53.7%) | 0.600 | 38.5 s |
| Gradient descent, one multiplier (0x to 3x) per feature | **271 / 300 (90.3%)** | **0.144** | **7.7 s** |

Read with these limits:
- Rank 1 is a low bar. The median target probability at rank 1 is 7.7%.
- Only the gradient-descent loss has a side-effect (KL) term, so its lower same-prompt KL is partly by construction. On 20 unrelated prompts its KL (0.0088) is below the wide sweep (0.029) but above the 0.6 / 0.5 sweep (0.0045).
- Next word only, one run, one model, one layer. Only two sweep settings were run.
- The method is given the target word. It has not been compared with putting the fact in the prompt, or with ROME, IKE or DiffMean on the same prompts.

### Rank 1 is not evidence that a fact was recovered

- An additive variant that switches on silent features pushed **random unrelated words** to rank 1 on 20 of 20 prompts (multipliers alone: 1 of 20). It is not treated as a fix ([Entry 30](docs/Research_Journal/30.md)).
- Reworded prompts: the multiplier edit reached rank 1 on only 9% of rewordings (40 prompts).
- With the edit kept on during generation, loops rose from 0% to 12%, and the target overrode "Do not say the word X" more often (45% unedited, 68% edited).
- The earlier rule "cannot be steered, so the model does not know it" is withdrawn.

### Sweep design studies

These use smaller, hand-picked prompt sets and earlier settings (Top N 120, mute 0.6, boost 0.5).

- **Candidate source** ([Entry 20](docs/Research_Journal/20.md), 13 prompts): features from all prompt positions reached rank 1 on 10 of 13, last token only on 4 of 13.
- **Safety filter** (rejects a mute or boost that, applied alone, worsens the target's rank or probability): in a 45-prompt pilot, rank 1 on 29 with the filter and 19 without; in a 131-prompt, last-token study, 41 and 35. Data: `docs/Research_Journal/packs/entry21_*`; the journal write-up is not finished. The gradient-descent method does not use this filter.
- **Batched evaluation** ([Entry 14](docs/Research_Journal/14.md), layer benchmark): model forward calls per prompt and layer fell from 126 to 6, with identical safety decisions.

The **10 of 13** and **271 of 300** figures measure different things and are not before-and-after numbers. 10 of 13 compares two candidate sources inside the fixed sweep on 13 hand-picked prompts. 271 of 300 compares gradient descent with that sweep on 300 held-out prompts.

### Learned strengths (partial result)

Measured only on a stand-in computed from cached states, not the real sweep ([Entry 26](docs/Research_Journal/26.md), 300 test prompts). One better global pair (mute 0.98, boost 1.81) reached rank 1 on 38.7% against 25.0% for 0.6 / 0.5, with about double the side effects. A network choosing strengths per prompt (39.7%) was not distinguishably better than the global pair.

### Transfer to GPT-2 Medium (side study)

The change an edit makes in Small is mapped into Medium's residual stream by a linear map ([Entries 31 to 37](docs/Research_Journal/)). Every pre-set bar for transferring edits or facts failed.

| Test | Result |
|---|---|
| Edit tuned in Small, added to Medium (88 test records) | median target rank 142 to 14; rank 1 on 8% |
| Map trained on edits | rank 1 on 18% (bar: 50%) |
| Edit re-tuned while reading Medium's output (a ceiling, not a transfer) | rank 1 on 95% |
| Medium's state replaces Small's | Small's accuracy falls from 8.3% to 7.2% |
| 50/50 mix of the two states | held-out accuracy 8.5% to 9.5% (needs Medium at run time) |

The gain on reworded prompts was not shown to differ from pushing a random word ([Entry 33](docs/Research_Journal/33.md)), so these results do not show that a fact was transferred.

A ROME baseline runs on GPT-2 Small ([log](docs/rome_baseline/PROGRESS.md)); the head-to-head comparison with the methods above has not been run.

## Running it

**Windows + NVIDIA GPU** (the recorded results used Python 3.13.7 and torch 2.6.0+cu124). `requirements.txt` pins `torch==2.13.0` and a matching `torchvision`, which is not that environment. To match it, install torch first and skip those two lines:

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
findstr /v /b "torch" requirements.txt > requirements-notorch.txt
.venv\Scripts\pip install -r requirements-notorch.txt
.venv\Scripts\streamlit.exe run experiment_app.py
```

**macOS (Apple Silicon)**, using MPS with a CPU fallback:

```bash
bash scripts/setup_mac.sh            # creates .venv, installs mac_requirements.txt, prints the device
bash scripts/run_app_mac.sh          # app at http://localhost:8501
bash scripts/get_data_mac.sh         # only for the test tools: CounterFact and the hard set
python tools/check_mac_parity.py     # compare with saved Windows results (--full adds the additive self-checks)
```

- Device order is `cuda`, `mps`, `cpu`; force one with `FEATURESCALPEL_DEVICE`.
- The app has been launched on Apple Silicon, but the parity check has not been recorded there.
- Compare timings only within one machine.
- The main editor is in the **Prototype lab** tab; the sweep is in **Hybrid mute and boost**.
- Cross-model transfer has its own tab and a web demo (`transfer_demo/`; the page needs Node.js, `npm install` in `transfer_demo/web`).

## Reproducing

```bash
# Candidate-source study (about 5 minutes on a CUDA GPU)
python run_batch.py data/candidate_source_batch_spec.json

# Gradient descent against the sweep (needs datasets/counterfact.json and the built hard set;
# about 9 hours on a GTX 1660 Ti for all 300 prompts)
python tools/compare_sweep_vs_gradient.py --n-per-band 0
```

## Where things are

| What | Path |
|---|---|
| App | `experiment_app.py` |
| Gradient-descent editor | `src/gradient_editing.py` |
| Sweep and safety filter | `src/hybrid_runner.py`, `src/editing.py` |
| Transfer study | `src/transfer/`, `tools/transfer/`, [plan and gates](docs/cross_model_transfer/PLAN.md) |
| Research journal and data packs | `docs/Research_Journal/` |
