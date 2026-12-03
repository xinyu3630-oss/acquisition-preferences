# Result and file map

Paths are relative to this package. Original table references are in provenance/table_reference.json.

## T1 Table 1 选中状态特征

checkpoint=2000；对每种子新选状态先求均值，再跨10个训练种子求均值与样本SD；joint_speed、distance_to_target、selected_novelty保留三位小数。

B1000至B2000之间新选状态；novelty为选择前nearest-history距离；方法各自标准化空间，不作绝对同尺度效用解释。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/selection_log.csv](../experiment/results/e14_reacher_controls_10seed_20261123/selection_log.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/selection_by_seed.csv](../experiment/results/e14_reacher_controls_analysis_20261123/selection_by_seed.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/selection_summary.csv](../experiment/results/e14_reacher_controls_analysis_20261123/selection_summary.csv)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## T2 Table 2 E14成功率

Random/Coverage/RandomFilter/SpeedCap；B=1000,2000,3000；每种子100场景success均值，再跨种子100–109求均值与样本SD，乘100，保留一位小数。

60 epochs；表中4种方法，Fig 1包含全部6种；样本SD不是置信区间。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv](../experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv)
- [experiment/results/e14_reacher_controls_10seed_20261123/rows.csv](../experiment/results/e14_reacher_controls_10seed_20261123/rows.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/summary.csv](../experiment/results/e14_reacher_controls_analysis_20261123/summary.csv)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## T3 Table 3 开发组训练时长

B=2000；E16提供60/120 epochs，E17只取240 epochs；每种子210–212先平均100场景，再求种子均值与样本SD，乘100。

E17中的120-epoch数据复用E16；只计一次。各时长有独立闭环采集历史，不是同一训练集的时长干预。

- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/episodes.csv](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/episodes.csv)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/rows.csv](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/rows.csv)
- [experiment/results/e17_reacher_epochs240_dev_20261124/config.json](../experiment/results/e17_reacher_epochs240_dev_20261124/config.json)
- [experiment/results/e17_reacher_epochs240_dev_20261124/episodes.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/episodes.csv)
- [experiment/results/e17_reacher_epochs240_dev_20261124/rows.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/rows.csv)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/summary.csv](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/summary.csv)
- [experiment/results/e17_reacher_epochs240_dev_20261124/summary.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/summary.csv)
- [paper_analysis/e14_extension/run_e16_closed_loop_epochs.py](../paper_analysis/e14_extension/run_e16_closed_loop_epochs.py)
- [paper_analysis/e14_extension/run_e17_epochs240.py](../paper_analysis/e14_extension/run_e17_epochs240.py)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## T4 Table 4 E18成功率

B=2000；120/240 epochs；6种方法；每种子300–304先平均100个共享新场景，再求均值与样本SD，乘100。

开发组不并入；两个时长使用同一5种子队列，不计为10个独立种子。

- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/rows.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/rows.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/summary.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/summary.csv)
- [paper_analysis/e14_extension/run_e18_frozen_confirmation.py](../paper_analysis/e14_extension/run_e18_frozen_confirmation.py)
- [paper_analysis/e14_extension/run_e16_closed_loop_epochs.py](../paper_analysis/e14_extension/run_e16_closed_loop_epochs.py)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## T5 Table 5 跨任务配对差异

E6表内存History−Coverage，稿件取Coverage−History：均值变号，区间[lo,hi]变为[−hi,−lo]；PM取Coverage−Random；PMCAP取SpeedCap−Coverage。所有效应与区间乘100。

PointNav 5种子×50场景、种子内场景重采样；PointMass基线10种子、过滤5种子×100共享场景、双向重采样；点态95%未校正；5种子是10种子的子集。

- [experiment/results/e6_coverage_ablation_5seed/config.json](../experiment/results/e6_coverage_ablation_5seed/config.json)
- [experiment/results/e6_coverage_ablation_5seed/episodes.csv](../experiment/results/e6_coverage_ablation_5seed/episodes.csv)
- [experiment/results/e6_coverage_ablation_5seed/rows.csv](../experiment/results/e6_coverage_ablation_5seed/rows.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/episodes.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/episodes.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/rows.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/rows.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/episodes.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/episodes.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/rows.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/rows.csv)
- [experiment/results/e6_coverage_ablation_5seed/paired_analysis.csv](../experiment/results/e6_coverage_ablation_5seed/paired_analysis.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/paired_analysis.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/paired_analysis.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/paired_analysis.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/paired_analysis.csv)
- [experiment/scripts/11_analyze_paired_results.py](../experiment/scripts/11_analyze_paired_results.py)
- [experiment/scripts/22_analyze_mujoco_pointmass_e11.py](../experiment/scripts/22_analyze_mujoco_pointmass_e11.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py)

## F1 Fig 1 E14性能曲线

6种方法×3预算，success乘100，final_distance保持m；误差条取种子样本SD。

不得把SD解释为置信区间；final_distance在终止时测量。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv](../experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv)
- [experiment/results/e14_reacher_controls_10seed_20261123/rows.csv](../experiment/results/e14_reacher_controls_10seed_20261123/rows.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/summary.csv](../experiment/results/e14_reacher_controls_analysis_20261123/summary.csv)
- [paper_analysis/outputs/six_page_layout_20261126/internal/figures/performance.png](../paper_analysis/outputs/six_page_layout_20261126/internal/figures/performance.png)
- [paper_analysis/outputs/six_page_layout_20261126/internal/figures/performance.pdf](../paper_analysis/outputs/six_page_layout_20261126/internal/figures/performance.pdf)
- [paper_analysis/outputs/six_page_layout_20261126/internal/compact_figures.py](../paper_analysis/outputs/six_page_layout_20261126/internal/compact_figures.py)
- [paper_analysis/e14_extension/plot_ieee_columns.py](../paper_analysis/e14_extension/plot_ieee_columns.py)

## F2 Fig 2 E14过滤配对效应

comparison=coverage_speed_cap；reference取coverage_random_filter/coverage/random；success乘100、distance保持m；主比较星号、点态95%及41项次要比较Bonferroni区间。

主比较B2000 SC−RF单独使用未校正95%；方向为comparison−reference，距离越低越好。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv](../experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/paired_analysis.csv](../experiment/results/e14_reacher_controls_analysis_20261123/paired_analysis.csv)
- [paper_analysis/outputs/six_page_layout_20261126/internal/figures/effects.png](../paper_analysis/outputs/six_page_layout_20261126/internal/figures/effects.png)
- [paper_analysis/outputs/six_page_layout_20261126/internal/figures/effects.pdf](../paper_analysis/outputs/six_page_layout_20261126/internal/figures/effects.pdf)
- [paper_analysis/outputs/six_page_layout_20261126/internal/compact_figures.py](../paper_analysis/outputs/six_page_layout_20261126/internal/compact_figures.py)
- [paper_analysis/e14_extension/plot_ieee_columns.py](../paper_analysis/e14_extension/plot_ieee_columns.py)

## F3 Fig 3 E18主比较

SC−RF、B2000；120/240 epochs；success效应及区间乘100；粗线95%，细线97.5%两项Bonferroni区间。

5新种子×100新场景；两个主比较区间跨零；图中的误差线不是种子SD。

- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/primary_comparisons.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/primary_comparisons.csv)
- [paper_analysis/outputs/six_page_layout_20261126/internal/figures/primary.png](../paper_analysis/outputs/six_page_layout_20261126/internal/figures/primary.png)
- [paper_analysis/outputs/six_page_layout_20261126/internal/figures/primary.pdf](../paper_analysis/outputs/six_page_layout_20261126/internal/figures/primary.pdf)
- [paper_analysis/outputs/six_page_layout_20261126/internal/compact_figures.py](../paper_analysis/outputs/six_page_layout_20261126/internal/compact_figures.py)
- [paper_analysis/e14_extension/plot_ieee_columns.py](../paper_analysis/e14_extension/plot_ieee_columns.py)

## R1 首轮同池偏好比值

round=1且每组首100次选择；按cohort、epochs、method、training_seed；比值为每种子selected均值/pool均值，再对种子等权平均。Coverage速度/距离比值：2.56/1.45、2.65/1.46、2.78/1.48。

事后描述性分析；同池由哈希检查；20个种子×时长组不是20个独立训练种子；完整候选观测和历史向量未保存，不能重建坐标消融。

- [experiment/results/e14_reacher_controls_10seed_20261123/selection_log.csv](../experiment/results/e14_reacher_controls_10seed_20261123/selection_log.csv)
- [experiment/results/e14_reacher_controls_10seed_20261123/round_audit.csv](../experiment/results/e14_reacher_controls_10seed_20261123/round_audit.csv)
- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/selection_log.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/selection_log.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/round_audit.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/round_audit.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_selected_records.csv](../paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_selected_records.csv)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/common_pool_checks.csv](../paper_analysis/outputs/same_pool_diagnostic_20261126/common_pool_checks.csv)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_seed_means.csv](../paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_seed_means.csv)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_summary.csv](../paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_summary.csv)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_paired_seed_differences.csv](../paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_paired_seed_differences.csv)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_paired_summary.csv](../paper_analysis/outputs/same_pool_diagnostic_20261126/first_round_paired_summary.csv)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/checks.json](../paper_analysis/outputs/same_pool_diagnostic_20261126/checks.json)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/analysis_scope.json](../paper_analysis/outputs/same_pool_diagnostic_20261126/analysis_scope.json)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/analyze_same_pool.py](../paper_analysis/outputs/same_pool_diagnostic_20261126/analyze_same_pool.py)
- [paper_analysis/outputs/same_pool_diagnostic_20261126/reproduce_from_excerpt.py](../paper_analysis/outputs/same_pool_diagnostic_20261126/reproduce_from_excerpt.py)

## R2 保留率与标签预算审计

coverage_speed_cap全部轮次retained_fraction的min/max×100：79.84–80.04%；selected_above_speed_threshold=0；initial_counts=367–445；actual_queries等于budget。

包含初始演示；预算只计训练所用标签，候选池全部expert缓存和独立验证标签不等于训练预算。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/rows.csv](../experiment/results/e14_reacher_controls_10seed_20261123/rows.csv)
- [experiment/results/e14_reacher_controls_10seed_20261123/round_audit.csv](../experiment/results/e14_reacher_controls_10seed_20261123/round_audit.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/audit.json](../experiment/results/e14_reacher_controls_analysis_20261123/audit.json)
- [paper_analysis/e14_extension/run_e14.py](../paper_analysis/e14_extension/run_e14.py)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## R3 E14主比较与全部次要推断

SC−RF B2000 success=+9.3 pp [3.4,15.4]；逐种子9/10正；以及SC−RF、SC−Coverage、SC−Random各预算success/final_distance；按原字段mean_diff、ci95、family_interval取值。

50,000双向配对bootstrap，seed20261123；主比较95%；41项次要Bonferroni；区间跨零不等于等效；SC对Random和final_distance未确立优势。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv](../experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/paired_analysis.csv](../experiment/results/e14_reacher_controls_analysis_20261123/paired_analysis.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/paired_seed_differences.csv](../experiment/results/e14_reacher_controls_analysis_20261123/paired_seed_differences.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/audit.json](../experiment/results/e14_reacher_controls_analysis_20261123/audit.json)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## R4 开发组配对效应与时长交互

kind=method选SC−Coverage/RF/Random；kind=interaction选SC−Coverage的240−120；kind=duration选单方法时长差。B2000交互−5.0 pp [−14.3,4.0]；B3000 RF+6.0 [1.3,11.0]、Uncertainty−13.7 [−25.0,−1.0]。

3个复用开发种子；10,000 bootstrap、seed20261124；未校正；闭环数据不同；不能以显著性状态改变代替交互检验，也未证明收敛。

- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/episodes.csv](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/episodes.csv)
- [experiment/results/e17_reacher_epochs240_dev_20261124/config.json](../experiment/results/e17_reacher_epochs240_dev_20261124/config.json)
- [experiment/results/e17_reacher_epochs240_dev_20261124/episodes.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/episodes.csv)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/paired_effects.csv](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/paired_effects.csv)
- [experiment/results/e17_reacher_epochs240_dev_20261124/paired_effects.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/paired_effects.csv)
- [experiment/results/e17_reacher_epochs240_dev_20261124/paired_seed_differences.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/paired_seed_differences.csv)
- [paper_analysis/e14_extension/run_e16_closed_loop_epochs.py](../paper_analysis/e14_extension/run_e16_closed_loop_epochs.py)
- [paper_analysis/e14_extension/run_e17_epochs240.py](../paper_analysis/e14_extension/run_e17_epochs240.py)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## R5 固定已采集数据上的loss分离

method=coverage, labels_used=2000, epochs_per_fit=240, epoch=120或240；train_ensemble_mse与validation_ensemble_mse跨种子平均：0.04296→0.01142、0.49088→0.51033。

同一240-epoch运行内检查点，不是独立120-epoch策略；验证集来自初始策略且不参与训练。E17目录未发现保存的训练数组或模型checkpoint；本次能复核日志汇总，不能仅凭现有数组重新计算每个模型预测。

- [experiment/results/e17_reacher_epochs240_dev_20261124/config.json](../experiment/results/e17_reacher_epochs240_dev_20261124/config.json)
- [experiment/results/e17_reacher_epochs240_dev_20261124/learning_curves.csv](../experiment/results/e17_reacher_epochs240_dev_20261124/learning_curves.csv)
- [experiment/results/e15_reacher_baseline_diagnostics_20261124/config.json](../experiment/results/e15_reacher_baseline_diagnostics_20261124/config.json)
- [experiment/results/e15_reacher_baseline_diagnostics_20261124/validation_seed210.npz](../experiment/results/e15_reacher_baseline_diagnostics_20261124/validation_seed210.npz)
- [experiment/results/e15_reacher_baseline_diagnostics_20261124/validation_seed211.npz](../experiment/results/e15_reacher_baseline_diagnostics_20261124/validation_seed211.npz)
- [experiment/results/e15_reacher_baseline_diagnostics_20261124/validation_seed212.npz](../experiment/results/e15_reacher_baseline_diagnostics_20261124/validation_seed212.npz)
- [paper_analysis/e14_extension/run_e17_epochs240.py](../paper_analysis/e14_extension/run_e17_epochs240.py)
- [paper_analysis/e14_extension/run_e15_diagnostics.py](../paper_analysis/e14_extension/run_e15_diagnostics.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_core.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_core.py)

## R6 E18主比较及探索性比较

主比较B2000：+2.0/+3.0 pp；95%[−2.4,6.6]/[−3.2,9.4]；97.5%[−3.2,7.2]/[−4.2,10.4]。探索B1000：+13.8 [6.0,22.0]、+9.6 [1.8,17.6]。

50,000双向bootstrap、seed20261124；两主比较校正，其余未校正；本地冻结非外部预注册；与E14种子和场景均不同，不能单独识别训练时长因果作用。

- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/primary_comparisons.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/primary_comparisons.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/paired_effects.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/paired_effects.csv)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/analysis_audit.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/analysis_audit.json)
- [paper_analysis/e14_extension/run_e18_frozen_confirmation.py](../paper_analysis/e14_extension/run_e18_frozen_confirmation.py)
- [paper_analysis/e14_extension/run_e16_closed_loop_epochs.py](../paper_analysis/e14_extension/run_e16_closed_loop_epochs.py)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## R7 E18种子单向敏感性分析

正文对应contrast_id=E18_120_SC_RF/E18_240_SC_RF；seed_only_family_low_pp/high_pp给出97.5% [0.6,3.8]/[−2.0,7.8]。复算脚本遍历汇总CSV中的全部7项比较，因此同时登记其余5个配对矩阵作为脚本依赖，不增加正文分析或独立样本量。

事后敏感性分析，固定已观察场景；沿用相同seed重采样与分位点；不能替代预设双向主分析。

- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/episodes.csv)
- [paper_analysis/outputs/key_analysis_20261126/internal/E14_60_SC_RF_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E14_60_SC_RF_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/internal/E14_60_SC_Random_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E14_60_SC_Random_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/internal/E17_interaction_SC_Cov_240_minus_120_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E17_interaction_SC_Cov_240_minus_120_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/internal/E18_120_SC_RF_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E18_120_SC_RF_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/internal/E18_120_SC_Random_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E18_120_SC_Random_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/internal/E18_240_SC_RF_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E18_240_SC_RF_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/internal/E18_240_SC_Random_paired_matrix.npz](../paper_analysis/outputs/key_analysis_20261126/internal/E18_240_SC_Random_paired_matrix.npz)
- [paper_analysis/outputs/key_analysis_20261126/bootstrap_sensitivity.csv](../paper_analysis/outputs/key_analysis_20261126/bootstrap_sensitivity.csv)
- [paper_analysis/outputs/key_analysis_20261126/paired_seed_differences.csv](../paper_analysis/outputs/key_analysis_20261126/paired_seed_differences.csv)
- [paper_analysis/outputs/key_analysis_20261126/internal/checks.json](../paper_analysis/outputs/key_analysis_20261126/internal/checks.json)
- [paper_analysis/outputs/key_analysis_20261126/reproduce_sensitivity.py](../paper_analysis/outputs/key_analysis_20261126/reproduce_sensitivity.py)
- [paper_analysis/outputs/key_analysis_20261126/internal/analyze_existing.py](../paper_analysis/outputs/key_analysis_20261126/internal/analyze_existing.py)

## R8 PointNav基线行为

Uncertainty与Random/Coverage比较；低预算timeout、选中min_lidar_m/low_clearance；高预算success；按种子先聚合后跨种子比较。

10种子0–9、50场景；与E6五种子ablation分开；bootstrap20261107基准加方法对偏移。

- [experiment/results/e12_nav_uncertainty_10seed_20261107/config.json](../experiment/results/e12_nav_uncertainty_10seed_20261107/config.json)
- [experiment/results/e12_nav_uncertainty_10seed_20261107/episodes.csv](../experiment/results/e12_nav_uncertainty_10seed_20261107/episodes.csv)
- [experiment/results/e12_nav_uncertainty_10seed_20261107/rows.csv](../experiment/results/e12_nav_uncertainty_10seed_20261107/rows.csv)
- [experiment/results/e12_nav_uncertainty_10seed_20261107/selection_log.csv](../experiment/results/e12_nav_uncertainty_10seed_20261107/selection_log.csv)
- [experiment/results/e12_nav_uncertainty_10seed_20261107/summary.csv](../experiment/results/e12_nav_uncertainty_10seed_20261107/summary.csv)
- [experiment/results/e12_nav_uncertainty_10seed_20261107/paired_analysis.csv](../experiment/results/e12_nav_uncertainty_10seed_20261107/paired_analysis.csv)
- [experiment/scripts/08_budget_mvp.py](../experiment/scripts/08_budget_mvp.py)
- [experiment/scripts/10_analyze_selection_bias.py](../experiment/scripts/10_analyze_selection_bias.py)
- [experiment/scripts/11_analyze_paired_results.py](../experiment/scripts/11_analyze_paired_results.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_support.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_support.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py)

## R9 PointMass基线与过滤行为

B1000 Uncertainty−Coverage success=−11.3 pp [−17.0,−5.5]；更高预算区间含零；selection取min_clearance、speed、distance_to_target；过滤全部比较含零。

基线10种子，SpeedCap5种子为其子集；双向bootstrap20,000、seed20261107；未校正。

- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/episodes.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/episodes.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/selection_log.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/selection_log.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/episodes.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/episodes.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/selection_log.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/selection_log.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/summary.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/summary.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/paired_analysis.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/paired_analysis.csv)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/selection_summary.csv](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/selection_summary.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/summary.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/summary.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/paired_analysis.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/paired_analysis.csv)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/selection_summary.csv](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/selection_summary.csv)
- [experiment/scripts/21_mujoco_pointmass_e11.py](../experiment/scripts/21_mujoco_pointmass_e11.py)
- [experiment/scripts/22_analyze_mujoco_pointmass_e11.py](../experiment/scripts/22_analyze_mujoco_pointmass_e11.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_support.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_support.py)

## R10 DWU-RBF对照结果

comparison=density_uncertainty；reference=uncertainty/random/coverage；3预算×success/final_distance；按pointwise或family字段匹配稿件。

仅所测试连续动作RBF密度适配及共享训练条件；不外推到所有密度加权/校准或风险方法。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv](../experiment/results/e14_reacher_controls_10seed_20261123/episodes.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/paired_analysis.csv](../experiment/results/e14_reacher_controls_analysis_20261123/paired_analysis.csv)
- [paper_analysis/e14_extension/run_e14.py](../paper_analysis/e14_extension/run_e14.py)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)

## R11 速度阈值探索

retained_quantile=0.6/0.7/0.8/0.9；success按budget；q0.8对Coverage低两预算区间>0，高预算含零；Random比较仅局部为正。

5种子、20,000 bootstrap seed20261106；未校正阈值搜索；post-filter标准化；是E14阈值探索依据，不是阈值最优性/独立稳健性验证。

- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_analysis_config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_analysis_config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/episodes.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/episodes.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/rows.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/rows.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/selection_log.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/baseline_random_coverage/selection_log.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/episodes.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/episodes.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/rows.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/rows.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/selection_log.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p60/selection_log.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/episodes.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/episodes.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/rows.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/rows.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/selection_log.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p70/selection_log.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/episodes.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/episodes.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/rows.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/rows.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/selection_log.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p80/selection_log.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/episodes.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/episodes.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/rows.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/rows.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/selection_log.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/speedcap_q0p90/selection_log.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/paired_threshold.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/paired_threshold.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_summary.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_summary.csv)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_selection_summary.csv](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_selection_summary.csv)
- [experiment/scripts/19_run_mujoco_speedcap_sensitivity.py](../experiment/scripts/19_run_mujoco_speedcap_sensitivity.py)
- [experiment/scripts/20_analyze_mujoco_speedcap_sensitivity.py](../experiment/scripts/20_analyze_mujoco_speedcap_sensitivity.py)

## R12 SpeedCap/DistanceCap/DualCap分解

B2000 success对Coverage：+6.8 [−0.4,14.0]、+7.8 [1.4,14.0]、+9.8 [3.4,16.2]；对Random全部含零。

5种子15–19，post-filter标准化；20,000 bootstrap需显式seed20261107（脚本默认20261106不同）；种子来自匹配回放，不是原分析配置保留。

- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/config.json](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/config.json)
- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/episodes.csv](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/episodes.csv)
- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/selection_log.csv](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/selection_log.csv)
- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/rows.csv](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/rows.csv)
- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/paired_intervention.csv](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/paired_intervention.csv)
- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/selection_summary.csv](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/selection_summary.csv)
- [experiment/scripts/15_mujoco_budget_transfer.py](../experiment/scripts/15_mujoco_budget_transfer.py)
- [experiment/scripts/18_analyze_mujoco_bias_intervention.py](../experiment/scripts/18_analyze_mujoco_bias_intervention.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py)

## M1 训练预算与方法实现

检查三成员动作方差、Coverage历史+pool标准化、greedy更新、batch-only中心锚点、0.8速度分位数和RF保留数、DWU512地标与带宽阈值。

ensemble不同初始化但同数据；无bootstrap训练集；动作方差未校准；score不用expert标签；过滤前几何与早期实验不同；pool不保证后来仍相同。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [paper_analysis/e14_extension/run_e14.py](../paper_analysis/e14_extension/run_e14.py)
- [experiment/scripts/15_mujoco_budget_transfer.py](../experiment/scripts/15_mujoco_budget_transfer.py)
- [experiment/src/navlab/acquisition.py](../experiment/src/navlab/acquisition.py)
- [experiment/src/navlab/model.py](../experiment/src/navlab/model.py)
- [experiment/src/navlab/train.py](../experiment/src/navlab/train.py)

## M2 PointNav环境与专家

从EnvConfig、采样、动作执行、终止条件、A*与pure-pursuit实现查对应常数；配置查100 epochs、20初始示范、10候选轨迹、query100、50测试场景。

自定义2D环境；独立训练；不含权重迁移；报告success不等于报告collision/SPL。

- [experiment/results/e12_nav_uncertainty_10seed_20261107/config.json](../experiment/results/e12_nav_uncertainty_10seed_20261107/config.json)
- [experiment/results/e6_coverage_ablation_5seed/config.json](../experiment/results/e6_coverage_ablation_5seed/config.json)
- [experiment/src/navlab/env.py](../experiment/src/navlab/env.py)
- [experiment/src/navlab/planner.py](../experiment/src/navlab/planner.py)
- [experiment/src/navlab/data.py](../experiment/src/navlab/data.py)
- [experiment/src/navlab/evaluate.py](../experiment/src/navlab/evaluate.py)
- [experiment/src/navlab/model.py](../experiment/src/navlab/model.py)
- [experiment/src/navlab/train.py](../experiment/src/navlab/train.py)
- [experiment/scripts/08_budget_mvp.py](../experiment/scripts/08_budget_mvp.py)

## M3 Reacher环境与专家

核对连杆、动力学、RK4时步、obs缩放、IK解选择、PD参数、动作裁剪与success连续保持及终止条件。

无障碍；final_distance是在终止时，包含提前成功终止；不能当作固定150步终点距离。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/src/navlab_mujoco/env.py](../experiment/src/navlab_mujoco/env.py)
- [experiment/src/navlab_mujoco/expert.py](../experiment/src/navlab_mujoco/expert.py)
- [experiment/src/navlab_mujoco/data.py](../experiment/src/navlab_mujoco/data.py)
- [experiment/src/navlab_mujoco/evaluate.py](../experiment/src/navlab_mujoco/evaluate.py)
- [experiment/assets/mujoco/reacher2d.xml](../experiment/assets/mujoco/reacher2d.xml)

## M4 PointMass环境与专家

核对质量、阻尼、actuator gear、RK4时步、障碍采样、A*与位置速度控制、动作范数/分量限制和collision/success终止。

60 epochs；30候选轨迹；100测试场景；自定义仿真，无硬件验证。

- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json)
- [experiment/src/navlab_mujoco/pointmass_env.py](../experiment/src/navlab_mujoco/pointmass_env.py)
- [experiment/src/navlab_mujoco/pointmass_expert.py](../experiment/src/navlab_mujoco/pointmass_expert.py)
- [experiment/src/navlab_mujoco/pointmass_data.py](../experiment/src/navlab_mujoco/pointmass_data.py)
- [experiment/src/navlab_mujoco/pointmass_evaluate.py](../experiment/src/navlab_mujoco/pointmass_evaluate.py)
- [experiment/assets/mujoco/pointmass_obstacle.xml](../experiment/assets/mujoco/pointmass_obstacle.xml)

## M5 训练设置与软件版本

配置versions为已记录环境；src核对两层256 ReLU/tanh、Adam、lr0.001、batch256、weight_decay0；每次从头fit，无验证early stopping。

requirements是候选发布依赖文件，不保证足以重建全部历史运行环境；配置版本应作为冻结依据；未证明最优超参数或收敛。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json)
- [experiment/results/e17_reacher_epochs240_dev_20261124/config.json](../experiment/results/e17_reacher_epochs240_dev_20261124/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [experiment/requirements.txt](../experiment/requirements.txt)
- [experiment/requirements-lock.txt](../experiment/requirements-lock.txt)
- [paper_analysis/outputs/plos_revision_20261202/verification.json](../paper_analysis/outputs/plos_revision_20261202/verification.json)
- [experiment/src/navlab/model.py](../experiment/src/navlab/model.py)
- [experiment/src/navlab/train.py](../experiment/src/navlab/train.py)
- [paper_analysis/e14_extension/run_e14.py](../paper_analysis/e14_extension/run_e14.py)
- [experiment/scripts/15_mujoco_budget_transfer.py](../experiment/scripts/15_mujoco_budget_transfer.py)
- [paper_analysis/e14_extension/run_e16_closed_loop_epochs.py](../paper_analysis/e14_extension/run_e16_closed_loop_epochs.py)
- [paper_analysis/e14_extension/run_e17_epochs240.py](../paper_analysis/e14_extension/run_e17_epochs240.py)
- [paper_analysis/e14_extension/run_e18_frozen_confirmation.py](../paper_analysis/e14_extension/run_e18_frozen_confirmation.py)

## M6 队列设计与统计协议

依据各config的seeds/budgets/epochs/eval_scene字段与bootstrap脚本；核对E14主比较/41次要、E18两主比较及其余探索分析；PointNav nested与MuJoCo crossed区分。

支持实验与开发实验分开；E6与E10 bootstrap种子回放溯源受限；有限训练种子，bootstrap覆盖率未经校准；区间跨零不等效。

- [experiment/results/e14_reacher_controls_10seed_20261123/config.json](../experiment/results/e14_reacher_controls_10seed_20261123/config.json)
- [experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json](../experiment/results/e16_reacher_closed_loop_epochs_dev_20261124/config.json)
- [experiment/results/e17_reacher_epochs240_dev_20261124/config.json](../experiment/results/e17_reacher_epochs240_dev_20261124/config.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/config.json)
- [experiment/results/e6_coverage_ablation_5seed/config.json](../experiment/results/e6_coverage_ablation_5seed/config.json)
- [experiment/results/e12_nav_uncertainty_10seed_20261107/config.json](../experiment/results/e12_nav_uncertainty_10seed_20261107/config.json)
- [experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json](../experiment/results/e12_pointmass_uncertainty_10seed_20261107/config.json)
- [experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json](../experiment/results/e11_mujoco_pointmass_obstacle_5seed_20261106/config.json)
- [experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/config.json](../experiment/results/e10_mujoco_cap_mechanism_5seed_20261107/config.json)
- [experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_analysis_config.json](../experiment/results/e9_mujoco_speedcap_threshold_5seed_20261106/threshold_analysis_config.json)
- [paper_analysis/outputs/content_audit_20261125/internal/bootstrap_followup.json](../paper_analysis/outputs/content_audit_20261125/internal/bootstrap_followup.json)
- [paper_analysis/outputs/content_audit_20261125/internal/support_effects.csv](../paper_analysis/outputs/content_audit_20261125/internal/support_effects.csv)
- [experiment/results/e14_reacher_controls_analysis_20261123/audit.json](../experiment/results/e14_reacher_controls_analysis_20261123/audit.json)
- [experiment/results/e18_reacher_frozen_confirm_5seed_20261124/analysis_audit.json](../experiment/results/e18_reacher_frozen_confirm_5seed_20261124/analysis_audit.json)
- [paper_analysis/e14_extension/analyze_e14.py](../paper_analysis/e14_extension/analyze_e14.py)
- [paper_analysis/e14_extension/run_e16_closed_loop_epochs.py](../paper_analysis/e14_extension/run_e16_closed_loop_epochs.py)
- [paper_analysis/e14_extension/run_e17_epochs240.py](../paper_analysis/e14_extension/run_e17_epochs240.py)
- [paper_analysis/e14_extension/run_e18_frozen_confirmation.py](../paper_analysis/e14_extension/run_e18_frozen_confirmation.py)
- [paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py](../paper_analysis/outputs/content_audit_20261125/internal/audit_bootstrap_followup.py)
