# Code availability for The Visual Computer

The [journal's submission guidelines](https://link.springer.com/journal/371/submission-guidelines) list Code availability among the declarations that can accompany the paper. The declaration below reflects the published repository.

## Declaration

> Code availability. The MCDM-WVAD implementation and evaluation configurations are available at https://github.com/kkyy-111/MCDM-WVAD under the MIT License. The repository describes how to obtain the benchmark inputs and the model artifacts used by the evaluation scripts.

## Release status

- The repository is published at https://github.com/kkyy-111/MCDM-WVAD under the MIT License.
- Full test-set inference from RGB I3D features reproduced the paper's 70:30 scores on 199 ShanghaiTech and 800 XD-Violence videos at the displayed precision. Normal-reference calibration and fitting completed on training subsets, and the three adapter variants completed short training runs on each dataset.
- The dataset distributions and detector source are obtained from their respective providers. Refer to NOTICE.md for attribution.
- The exact detector and downstream weights remain with the authors. Readers obtain the detector code, features and labels from the upstream providers listed in NOTICE.md and retrain the downstream stages with the documented commands in REPRODUCE.md.
