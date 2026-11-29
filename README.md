# FocalSwap

Does a user's latest search help a recommender rank the next item? FocalSwap takes a trained scorer and evaluates the same target against the same candidates after masking or replacing search episodes. It reports how often the target moves and how much the original search changes its reciprocal rank (RR).

Jiandong Ding · WSDM 2027 Full Paper · [Do Search-Augmented Recommenders Use the Latest Search Episode? (arXiv)](https://arxiv.org/abs/2611.06044v2)

## Try it with three rankings

From a terminal with Git and Python 3.10 or newer, run the following commands. The core audit runs on CPU with NumPy.

```sh
git clone https://github.com/jdding/focalswap.git
cd focalswap
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
focalswap examples/rankings.jsonl --output outputs/rank-audit.json
```

Each line of the [sample export](examples/rankings.jsonl) gives the target's rank with the original history (`full`), a neutral mask (`C0`) and a matched replacement (`C2`). The three C2 comparisons are a win, a loss and a tie. Two of three targets change rank, and the mean RR difference is exactly zero. The saved report gives both estimates.

```python
import json
from pathlib import Path

report = json.loads(Path("outputs/rank-audit.json").read_text())
metrics = report["scopes"]["all_source"]["controls"]["C2"]["metrics"]
print(metrics["rank_response"]["estimate"])        # 0.6666666666666666
print(metrics["signed_contribution"]["estimate"])  # 0.0
```

## Use your own recommender

- **Already have scores or ranks?** Export one JSON object per recommendation and intervention scope. Keep the candidate order fixed and use `null` when a replacement is unavailable. The CLI accepts score lists and midpoint target ranks. [Input format and report fields](docs/integration.md#analyze-exported-scores-or-ranks)
- **Have a model you can call?** Run `python examples/custom_model.py` to score eight synthetic recommendations. Then adapt `predict(row)` and the search replacements to your model. The example writes the scores, donor assignment and aggregate report to `outputs/custom_model/`. [Model example](examples/custom_model.py) · [Integration guide](docs/integration.md)

## What the paper found

For SESRec and UniSAR, the primary comparisons did not establish a positive contribution from the latest episode. The full-history result in UniSAR depended on the control. On the same **66,139 recommendations from 2,170 users**, masking lowered mean RR at all three checkpoints. Replacing the history with observed searches matched on category and activity profile changed 44.1–44.8% of target ranks.

| UniSAR checkpoint | Full − mask (C0) | Full − matched (C2) | Paired C0 − C2 [97.5% CI] |
| --- | ---: | ---: | ---: |
| S1 | +5.427 | −1.177 | +6.604 [+5.238, +7.951] |
| S2 | +2.016 | −0.755 | +2.770 [+1.582, +3.962] |
| S3 | +3.197 | −0.354 | +3.551 [+2.272, +4.819] |

Values are in **10⁻³ RR units** for the original donor assignment. A positive paired contrast means that the matched search ranked the target higher on average than the mask. The adjusted all-source intervals also lay above zero for all five alternative assignments at each checkpoint. The same-user temporal control (C3) gave a positive pointwise latest-episode interval at S3 on its own eligible rows. [Table 3(a) values](paper/figures/source_data/table3_checkpoint_summary.csv) · [Intervention results](evidence/README.md)

![Figure 1 from the paper. Each intervention holds the scorer, candidates, target and earlier recommendation history fixed while changing the latest search episode or all search episodes.](paper/figures/fig1_protocol.png)

## Reproduce the paper results

The Python standard library is sufficient to rebuild Table 3(c) from the 30 released aggregate readouts.

```sh
python tools/donor_mapping_summary.py --input evidence/donor_mapping_readouts.csv \
  --output-summary outputs/table3c.csv --output-tex outputs/table3c.tex
```

The [reproduction guide](docs/reproduction.md) also gives the commands for Figures 2–4 and identifies the upstream data, code and checkpoints for native model runs.

## Cite

```bibtex
@inproceedings{ding2027focalswap,
  author    = {Jiandong Ding},
  title     = {Do Search-Augmented Recommenders Use the Latest Search Episode?},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  year      = {2027},
  doi       = {10.1145/3862322.3863570},
  url       = {https://arxiv.org/abs/2611.06044v2}
}
```

FocalSwap code is available under the MIT license. The paper’s figures and tables are reproduced from Jiandong Ding’s WSDM paper under CC BY 4.0. Upstream models, weights and datasets retain their respective terms. [Code license](LICENSE) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Machine-readable citation](CITATION.cff)
