# Reproducing the WSDM results

Run the commands below from the repository root. The tables and figures use published aggregates. Rescoring individual recommendations additionally requires the model-specific inputs described below. [Paper](https://arxiv.org/abs/2611.06044v2)

## Check the tables

```sh
bash scripts/run_smoke.sh
python tools/donor_mapping_summary.py --input evidence/donor_mapping_readouts.csv \
  --output-summary outputs/table3c.csv --output-tex outputs/table3c.tex
```

Both commands run with the Python standard library. The first checks the paper file hashes, numerical results and local tool imports statically. The second groups 30 readouts by checkpoint and search scope. In `outputs/table3c.csv`, each checkpoint has five alternative donor assignments and five positive all-source paired intervals. `outputs/table3c.tex` reproduces the paper's Table 3(c). [Table 3(a) checkpoint estimates](../paper/figures/source_data/table3_checkpoint_summary.csv) · [Table 3(b) preferences and C1 estimates](../paper/figures/source_data/table3_checkpoint_supplement.csv) · [Table 3(c) reference CSV](../paper/figures/source_data/table3_donor_sensitivity.csv)

## Redraw Figures 2–4

```sh
python -m pip install '.[plots]'
python paper/figures/make_fig2_main_evidence.py
python paper/figures/make_fig3_swap_specificity.py
python paper/figures/make_fig4_control_sensitivity.py
```

| Paper figure | What it shows | Output in `paper/figures/` |
| --- | --- | --- |
| 2 | Routing opportunity in both datasets, plus swap preference and routing on KuaiSAR | `fig2_main_evidence.pdf` |
| 3 | Qilin matched-search results across ten buckets | `fig3_swap_specificity.pdf` |
| 4 | Latest-episode contributions, full-history controls and the paired mask–matched gap | `fig4_control_sensitivity.pdf` |

Each script also writes PNG and SVG. In Figure 4, panel (a) reads the latest-episode mask and matched estimates from Table 3(a). Panels (b) and (c) use the full-history controls and paired differences on common support. The [figure and table index](../paper/figures/table_figure_manifest.json) lists the plotting inputs and LaTeX sources. [Figure 1](../paper/figures/fig1_protocol.png) is the protocol diagram from the camera-ready paper.

The paper figures used Matplotlib 3.9.4 with Arial. Other Matplotlib versions or system fonts can change the rendering.

## Score native checkpoints

The public repository supplies the evaluation adapters and aggregates. To rerun the checkpoint scores, supply the upstream runtime, processed inputs and a checkpoint compatible with that runtime's item, user and search vocabularies. The generic CLI accepts exports from other models and datasets. [Integration guide](integration.md)

Native evaluation uses the dependencies in `requirements.txt`. Install them in a separate Python environment.

```sh
python -m pip install -r requirements.txt
```

### UniSAR on KuaiSAR

Use the [UniSAR revision used in the paper](https://github.com/TengShi-RUC/UniSAR/tree/1a14a246066cd1aa6ee789c57ff2c7499f3d7379). The adapter expects `MODEL_ROOT/UniSAR/` to be its Git checkout. Set `UNISAR_DATA` to the processed KuaiSAR directory containing `dataset/` and `vocab/`, and `UNISAR_CHECKPOINT` to the corresponding trained checkpoint. Use a dedicated work directory for the prepared vocabulary. The three paper seeds are 20230601, 20230602 and 20230603. Match each seed to its [checkpoint SHA-256](../evidence/checkpoint_input_reference.json).

```sh
python tools/unisar_semantic_control_ladder.py \
  --official-root "$MODEL_ROOT" --processed-data-root "$UNISAR_DATA" \
  --checkpoint "$UNISAR_CHECKPOINT" --work-dir outputs/unisar-work \
  --reports-dir outputs/unisar --report-prefix unisar_s1 \
  --split test --row-limit 0 --max-eval-rows 0 \
  --expected-split-rows 157192 --seed 20230601 --device cpu
```

For S1 this writes `outputs/unisar/unisar_s1_control_scores.csv` and `unisar_s1_integrity.json`. The split contains 157,192 rows before donor eligibility filtering. The all-source C0–C2 comparison uses their common eligible subset.

### SESRec on search episodes

Use the [upstream SESRec implementation](https://github.com/Ethan00Si/SESREC-SIGIR-2023/tree/de9c0ae10066704d2e97783ce2e6985a4dea508e) under `MODEL_ROOT/SESREC-SIGIR-2023/`. Supply a compatible checkpoint and the same runtime configuration used for training, including the reserved neutral item, query and session entries. Set `SESREC_EPISODES` to the split-labelled episode JSONL and `ITEM_METADATA` to a Parquet table with `item_id` and `first_level_category_id`. The adapter reads the episode ID, user, split and source, pre-search history, search items and tokens, post-search items and target. [ID and candidate construction](../tools/sesrec_five_view_readout.py) · [Donor matching fields](../tools/transition_backbone.py)

```sh
python tools/sesrec_five_view_readout.py \
  --official-root "$MODEL_ROOT" --examples-path "$SESREC_EPISODES" \
  --item-metadata "$ITEM_METADATA" --checkpoint "$SESREC_CHECKPOINT" \
  --reports-dir outputs/sesrec --report-prefix sesrec \
  --split test --row-limit 0 --max-eval-rows 0 --eval-candidates-only \
  --finite-neutral-controls --device cpu
```

Zero row limits load every input row and evaluate the requested split. SESRec exposes one search session, so changing its latest search also changes its entire search input. Its same-category replacement uses the SESRec candidate set. [SESRec estimates and eligible counts](../evidence/sesrec_paired_control.json)

The [original public snapshot](https://github.com/jdding/focalswap/tree/cd2a740902f1b5b1e528bf72efe8c2dedb2f6194) preserves the filenames used in the first release.
