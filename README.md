# TS‑Supervised‑Imputation

Label‑Guided Imputation via Forest‑Based Proximities for Improved Time Series Classification.

This repository contains a simple, notebook‑driven demo showing how to impute missing values in time‑series data using supervised signals. The methods include Random‑Forest‑based GAP, quantile variants, ROCKET‑based pipelines, and baselines. The only thing you need to run is the `Demo.ipynb` notebook.

## Getting Started

### Install

You can install the environment either with the package metadata or the requirements file:

```bash
pip install -r requirements.txt
```

Python 3.8+ is recommended.

### Run the demo

Open the demo notebook:

```bash
jupyter notebook Demo.ipynb
```

The notebook loads a small dataset from `aeon`, introduces missingness (MAR and MNAR), then runs a variety of imputation models and reports reconstruction/joint metrics alongside basic plots.

## Files

- `Demo.ipynb`: End‑to‑end demonstration notebook. This is the only file you need to run.
- `rfgapimpute.py`: High‑level API for running different imputation strategies (RFGAP, QGAP, RDST, REDCOMETS, ROCKET, FreshPRINCE) and simple statistical imputers.
- `rfgap.py`: Core Random‑Forest GAP imputation components.
- `helpers.py`: Utility functions, plotting helpers, proximity mixins, and time‑series flattening.
- `makemissing.py`: Utilities to induce missingness (MAR/MNAR) in arrays/DataFrames for experimentation.
- `missingmetrics.py`: Metrics for evaluating imputation and downstream classification performance (DTW distances, Wasserstein metrics, etc.).
- `models/`: Model wrappers and pipelines used by the demo.
  - `ClassicModels.py`: Classic/statistical imputation utilities and baselines.
  - `FreshPrince.py`: FreshPRINCE‑based classifier/regressor wrappers used in GAP pipelines.
  - `QAUNT.py`: Quantile‑based GAP variant (QGAP).
  - `RDST.py`: RDST imputation components.
  - `Redcomets.py`: REDCOMETS imputation components.
  - `RFGAP_Rocket.py`: ROCKET‑based GAP pipeline.
- `requirements.txt`: Minimal dependency set to run the notebook and models.
- `setup.py`: Package metadata (useful for editable installs).
- `LICENSE`: License file.

## Citation

If you use this repository, please cite the ICMLA paper:

> "Label‑Guided Imputation via Forest‑Based Proximities for Improved Time Series Classification"

## License

MIT License. See `LICENSE` for details.
