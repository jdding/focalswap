# Paper results and evaluation populations

Use these files to look up an estimate, its control and the recommendations on which it was measured. In each intervention the target, candidates, recommendation history and trained scorer stay fixed. Signed contribution is mean RR with the original search minus mean RR with the specified control. RR is the reciprocal of the target rank.

| Question | Population and measure | Data |
| --- | --- | --- |
| Does the latest search episode help? | SESRec and three UniSAR checkpoints. The primary comparisons did not establish a positive latest-episode contribution. At UniSAR S3 the same-user temporal control C3 gave a positive pointwise interval on its separately eligible 155,678 rows. | [Table 3(a)](../paper/figures/source_data/table3_checkpoint_summary.csv) · [UniSAR control-specific populations](unisar_control_ladder_summary.csv) · [SESRec paired estimates](sesrec_paired_control.json) |
| How much does the full search history help? | All three UniSAR checkpoints use the same 66,139 rows and 2,170 users. Table 3(a) reports RR with the original history minus RR under each control and the paired C0–C2 difference. | [Figure 4 values and intervals](../paper/figures/source_data/fig4_control_sensitivity.csv) · [Paired contrasts](unisar_control_reversal_contrasts.csv) |
| How often does the target move? | Full-history C2 replacement changes 44.1–44.8% of target ranks. The rank-change rate counts both improvements and losses. | [Rank movement](response_effect_shape.csv) · [Win/tie preferences](checkpoint_half_tie.csv) |
| Does the donor assignment matter? | Five alternative C2 assignments on the same support at each checkpoint. Each of the 15 all-source paired intervals lies above zero. Intervals apply within an assignment. | [All 30 scope-by-assignment readouts](donor_mapping_readouts.csv) · [Table 3(c)](../paper/figures/source_data/table3_donor_sensitivity.csv) |
| What does C1 preserve? | On the common rows, C1 retained 47.4% of original whole-history categories on average. About 15.4% of histories had zero overlap. These descriptive results leave the contribution of retained categories, activity and mask perturbation unresolved. | [Category retention](c1_category_retention.json) · [C1 estimates](checkpoint_c1_all_source.csv) |
| What happens with identical candidates across models? | Six controlled SESRec/UniSAR runs share evaluation rows, candidates and donors. The native checkpoint results above use each model's own candidates. | [Controlled comparison](common_surface_summary.csv) · [Candidate definition](common_candidate_contract.json) |
| Can the audit detect a known search signal? | A planted signal on Qilin and GenSAR's native search-item task provide positive calibrations. | [Planted dose curve](positive_control_dose_curve.csv) · [GenSAR calibration](gensar_persrc_calibration.json) |
| Where do the behavior and text analyses show an advantage? | KuaiSAR's routing gain falls below the shuffled threshold. Qilin's clearest matched-search advantage occurs in the high-taxonomy-overlap subset. | [KuaiSAR replacements](kuaisar_swap_ladder_metrics.csv) · [Qilin matched buckets](../paper/figures/source_data/fig3_swap_specificity.csv) |

For UniSAR, C0 masks the selected input, C1 prioritizes the activity profile, C2 matches category and profile, and C3 draws an earlier search from the same user. For SESRec, L2 uses a shared search-item category. Check the eligible counts for the control and scope before comparing estimates. [Control definitions](../paper/figures/source_data/control_contract.json)

Table 3 reports RR contrasts in units of 10⁻³. Data columns ending in `_x1e3` use the table's scale. Columns such as `delta_rr` in the underlying control summaries use RR units. [Commands for Table 3(c) and Figures 2–4](../docs/reproduction.md)

Some source fields preserve the original experiment's filenames, including row-level inputs. The table above links to the public aggregates for each result.
