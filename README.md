<div align="center">

# 🔬 Medical Cross Attention Transformer Using Agentic AI

**Skin Cancer Screening from Smartphone Images and Clinical Data with Uncertainty-Aware Agentic Triage**

Smartphone Photo + Clinical Form → Cross-Attention Transformer → Follow-up Questions → Uncertainty Check → Referral Decision

![Status](https://img.shields.io/badge/status-research%20prototype-orange?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Jinja2-009688?style=flat-square&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Colab](https://img.shields.io/badge/Colab-notebook-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

**Ask what is missing. Admit what is uncertain. Refer when it matters.**

</div>

---

![Front page of the web app](docs/app/front_page.png)

The system screens a skin lesion from a smartphone photo and a short clinical form. A bidirectional
cross-attention transformer predicts one of six classes. Three agents ask for missing answers, check
the prediction and decide on referral. Everything is Python.

Research prototype. Not a medical device and not for clinical use.

## Results so far

Five-fold cross-validation on all 2,298 PAD-UFES-20 images, split by patient, with the image encoder frozen
at its ImageNet weights. Values after ± are the standard deviation over folds.

| Model | Balanced accuracy | AUROC |
|---|---|---|
| Image only | 0.590 ± 0.029 | 0.892 |
| Clinical only | 0.604 ± 0.024 | 0.873 |
| MetaBlock | 0.619 ± 0.034 | 0.879 |
| Concatenation | 0.672 ± 0.012 | 0.925 |
| **Bidirectional cross-attention** | **0.708 ± 0.010** | **0.933** |

Known limits: a one-direction version scores about the same (0.721), melanoma has only 52 images, 11 images
are Fitzpatrick type V or VI, and the model does not transfer well to HAM10000 (0.46 on four classes).
All numbers are in `results/`.

## Architecture

![System architecture](docs/diagrams/1_system.png)

`docs/diagrams/` also has the model and the agent flow.

## Set up

```
pip install -r requirements.txt
```

1. Download PAD-UFES-20 from https://data.mendeley.com/datasets/zr7vgbcyr2/1 and unpack it, inner zips
   included, into `data/`. The folder needs `metadata.csv` and the images, in any sub-folders.
2. The ImageNet weights for the image encoder download by themselves on the first run.

## Run

| Step | Command |
|---|---|
| Check the table for label leaks | `python -m mcat audit` |
| Train every model on all five folds | `python -m mcat train` |
| Train one model on one fold | `python -m mcat train --models xattn --folds 0` |
| Run every experiment, write tables and charts | `python -m mcat evaluate` |
| Domain-shift test on HAM10000 | `python -m mcat ham --ham path/to/ham10000` |
| Start the web app at http://127.0.0.1:8000 | `python -m mcat app` |
| Run the tests | `python -m pytest` |

By default the image encoder is frozen and its output is stored once, so training works without a GPU.
With a GPU, add `--unfreeze 4` to both `train` and `evaluate` to fine-tune the last four encoder blocks.
`notebooks/fine_tune_on_colab.ipynb` does this on a free Colab GPU.
Folds that are already trained are skipped, so an interrupted run can simply be started again.
Use a different `--work` folder for each setting, or the second run overwrites the first.

The app can use a local language model to pick among the allowed next steps and to reword the summary.
Install Ollama, run `ollama pull llama3.2:3b`, then `python -m mcat app --local-model llama3.2:3b`.
Without it, fixed rules do the same job.

## Demo cases

`demo-cases/` has six PAD-UFES-20 photos, with the answers to enter and the recorded diagnoses in
`demo_cases.pdf`. The app's model was not trained on these patients. Six cases show how the app works. They
do not measure how accurate it is.

## Results are written to `work/results`

`models.csv` has the comparison of all models, `results.json` has every number, and the charts are PNG files.
The `results/` folder holds the 25 December 2026 run with a frozen image encoder. A trained model for the app is in
`work/app`, so `python -m mcat app` works straight away.

## Rules that keep the results honest

- Splits are by patient. No patient is in both training and test.
- The main model uses the 8 fields recorded for every lesion. The other 13 are blank only for benign
  lesions, so a blank gives the answer away. Models named `..._21_leaky` include them for comparison only.
- "Don't know" answers in training are replaced with a random known value, for the same reason.
- Temperature, stopping point and referral limits come from validation patients.
- The language model never sees the photo and cannot edit a probability, a class or a referral rule.

## Code

| File | Job |
|---|---|
| `mcat/data.py` | Load and check the table, encode answers, split by patient |
| `mcat/models.py` | The cross-attention model and the baselines |
| `mcat/train.py` | Experiments, training and prediction |
| `mcat/metrics.py` | Scores, calibration, confidence intervals, risk-coverage |
| `mcat/evaluate.py` | Every experiment, plus tables and charts |
| `mcat/explain.py` | Grad-CAM, clinical factors, faithfulness test |
| `mcat/agents.py` | The three agents, the referral rules and the orchestrator |
| `mcat/app.py`, `mcat/templates/` | Web application |

## Sources

- PAD-UFES-20: Pacheco et al. (2020), Data in Brief 32, 106221. Source of the photos in `demo-cases/` and `docs/app/`.
  The photos are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); those in `docs/app/` are cropped and one has a heatmap drawn over it.
- MetaBlock: Pacheco and Krohling (2021); formula follows github.com/paaatcha/MetaBlock.
- HAM10000: Tschandl et al. (2018), Scientific Data 5, 180161.

---

## 👤 Author

<div align="center">

**Bollu Jnana Keerthana**

B.Tech Computer Science and Engineering · SRM Institute of Science and Technology

[GitHub](https://github.com/Jnana1964) . [Portfolio](https://jnana1964.github.io) . jnanabollu@gmail.com

</div>
