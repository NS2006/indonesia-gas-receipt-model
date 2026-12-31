# Gas Station Receipt Reader (Florence-2 + DoRA)

Reads a photo of an Indonesian gas station receipt and returns its date, product, litres, price per litre, discount and total as JSON. The model is Microsoft's Florence-2, fine-tuned with DoRA on synthetic receipts, because few real ones are public.

![Flow: generate, train, test](docs/flow.png)

## The two notebooks

| Step | Notebook | What it does |
|---|---|---|
| 1 | `synthetic-gas-station-receipt-dataset.ipynb` | Makes a new random batch of receipts for `train` and `val` |
| 2 | `receipt-detection.ipynb` | Trains the model, then tests it on real receipts |

Both run on a local PC and on Kaggle without changing any path. Synthetic receipts are only used for training and validation. Real receipts are only used for testing.

## Run on a local PC (Windows)

You need Python 3.11 or 3.12. Training needs an NVIDIA GPU. Generating receipts does not.

### Set up once

1. Open PowerShell in this folder and create the virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   ```

2. Activate it. Do this again in every new terminal:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` first. It only affects that window.

3. Install PyTorch with GPU support:

   ```powershell
   pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
   ```

4. Install the rest:

   ```powershell
   pip install -r requirements.txt
   ```

5. Check that the GPU is found. This should print `True`:

   ```powershell
   python -c "import torch; print(torch.cuda.is_available())"
   ```

6. Put your real receipts in `dataset/test`, named `1.jpg`, `2.png` and so on, together with `gt.json`.

On Linux or macOS, use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

### Every training round

1. Start Jupyter, or open the notebooks in VS Code and choose `.venv` as the kernel:

   ```powershell
   jupyter notebook
   ```

2. Run all cells of the generator. The new batch replaces `dataset/train` and `dataset/val`. `dataset/test` is never touched.
3. Run all cells of `receipt-detection.ipynb`.

To keep training on the same batch, skip step 2.

## Run on Kaggle

**Generator**

1. Upload the notebook and turn **Internet** on. It does not need a GPU.
2. Set `KAGGLE_DATASET` to your own `username/dataset-name`.
3. Run all cells. Each run saves a new version of that one dataset.

**Train and test**

1. Upload `receipt-detection.ipynb`, turn **Internet** on and choose a GPU.
2. Attach two datasets. Their names do not matter:
   - the synthetic dataset from the generator (train and val)
   - your real receipts with `gt.json` (test). Keep this dataset **private**.
3. For a new batch, update the synthetic dataset to its latest version in the notebook's input panel.
4. Run all cells.

Kaggle clears `/kaggle/working` between sessions. To continue training in a new session, also attach the output of the earlier run, which contains the `models` folder.

## Folders

```
receipt-detection-model/
├── synthetic-gas-station-receipt-dataset.ipynb
├── receipt-detection.ipynb
├── requirements.txt
├── docs/flow.png
├── dataset/                  not on GitHub
│   ├── train/                made by the generator
│   ├── val/                  made by the generator
│   ├── test/                 your real receipts + gt.json
│   └── dataset_info.json     the seed and settings of this batch
├── models/                   not on GitHub, made on the first run
│   ├── florence-2-base-ft/   the original Florence-2
│   └── <RUN_NAME>/           best_model, last_checkpoint, checkpoints
└── fonts/                    optional, see below
```

## What happens when you run training again

| Situation | Result |
|---|---|
| No trained model yet | Starts from the original Florence-2 |
| Same dataset | Continues after the last finished epoch |
| New dataset | Continues from the best model, after measuring it on the new val receipts. That result is the loss to beat, because losses from two datasets cannot be compared. |

To start over and keep the old model, change `RUN_NAME`.

## Settings to know

Each notebook has a configuration cell near the top.

| Setting | Notebook | Meaning |
|---|---|---|
| `SEED` | Generator | `None` makes a new random batch. A number makes the same batch every time. |
| `TOTAL_NUM_RECEIPTS` | Generator | Receipts per layout, train and val together. Use 20 for a quick try. |
| `RECEIPT_YEARS` | Generator | First and last year for receipt dates |
| `RUN_TRAINING`, `RUN_TESTING` | Train and test | Turn either part off |
| `EPOCHS` | Train and test | Total epochs over all runs, not per run |
| `BATCH_SIZE` | Train and test | `"auto"` fits it to the GPU. The effective batch stays 48. |

## What is reproducible

- **Every batch:** the seed is saved in `dataset_info.json` and in each checkpoint's `training_metadata.json`. Put it in `SEED` with the same settings to make the same receipts and the same split again.
- **Same images on Kaggle and local:** both need the same fonts. Set `EXPORT_FONTS = True` on Kaggle, download the `fonts` folder, and put it next to the notebooks. Otherwise Windows uses its own similar fonts.
- **Training:** shuffle and dropout are seeded, and a stopped run continues from its last finished epoch. Different GPUs or batch sizes still give slightly different losses.
- **Model code:** the Florence-2 revision and the main package versions are fixed.

## Limitations and future work

- One receipt per photo. Photos with several receipts need a step that finds and crops each one first.
- Handwritten values, such as the odometer reading, are not read.
- Training needs a GPU.
