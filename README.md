# MCDM-WVAD

MCDM-WVAD scores video segments using multiple normal reference vectors and refines anomaly probabilities with normal and abnormal memory banks. It combines the original and refined score paths at 70:30 in the paper's main experiments. The implementation accepts precomputed RGB I3D features.

## Install

Use Python 3.10 or 3.11. Install PyTorch 2.7.1 for your platform from the [PyTorch instructions](https://pytorch.org/get-started/previous-versions/#v271), then run:

~~~bash
python -m pip install -e .
~~~

The original runs used Python 3.10 and PyTorch 2.7.1 with CUDA 11.8. The evaluation command requires NumPy and scikit-learn. Use CUDA for the original training and large inference workloads. If you use Conda, activate the environment before running the commands so its numerical libraries are on the search path.

## Paper configurations

| Dataset | RGB I3D features | Test scope | Quantitative setting | Headline metric |
| --- | --- | ---: | --- | ---: |
| ShanghaiTech | 10 crops × 2048 channels | 199 videos | 70:30, β = 0.5 | 95.1248% ROC-AUC |
| XD-Violence | 5 crops × 1024 channels | 800 videos | 70:30, β = 0.5 | 85.3164% standard AP |

ShanghaiTech uses the weakly supervised RTFM split. The main experiment uses the local detector checkpoint at step 1000 with seed 2023. XD-Violence uses a retained local detector checkpoint and the re-learned normal references and adapters. The detector checkpoint hashes are in `configs/`. The ShanghaiTech qualitative figure in the paper uses a separate β = 1.0 run.

The archived adapter ablation values are in [experiments/adapter-ablation.csv](experiments/adapter-ablation.csv). To run the model, follow [the reproducibility guide](REPRODUCE.md) for feature layout, weight conversion, training and evaluation. See [NOTICE.md](NOTICE.md) for upstream attribution and release status.

## License

Released under the [MIT License](LICENSE). Upstream datasets, features and detector implementations follow their respective terms; see [NOTICE.md](NOTICE.md).
