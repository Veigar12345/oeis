# 最小可投清单（SCI四区导向）

> 目标：在尽量不改动原始代码目录的前提下，产出“可复现结果 + 论文初稿 + 投稿材料”。

## A. 必须完成（没有就不建议投稿）

- [ ] A1. 跑通 baseline 并保留原始日志（至少 1 次完整运行）。
- [ ] A2. 至少 3 个随机种子重复实验（同一配置）。
- [ ] A3. 产出 4 个核心指标：`Solved@K`、`Time-to-N`、`ValidRatio`、`AvgCheckTime`。
- [ ] A4. 完成最少 1 组消融（例如：无重排 vs 重排）。
- [ ] A5. 论文初稿完整 7 节（引言/相关/方法/实验/结果/威胁/结论）。
- [ ] A6. 补充材料包含：运行命令、环境依赖、随机种子、结果表原始文件路径。

## B. 强烈建议（显著提高通过率）

- [ ] B1. 每组实验 >=3 个种子，报告均值±标准差。
- [ ] B2. 显著性检验（t-test 或 Mann-Whitney U）。
- [ ] B3. 错误案例分析（至少 5 个失败序列）。
- [ ] B4. 提供可复现实验脚本（本目录 `experiments/` + `analysis/`）。

## C. 最小交付物文件结构

- `experiments/run_baseline.sh`
- `experiments/run_multi_seed.sh`
- `analysis/compute_metrics.py`
- `analysis/summarize_results.py`
- `paper_draft/outline_zh.md`
- `paper_draft/fig_table_checklist.md`
- `artifacts/`（运行后自动生成）

## D. 里程碑建议（7~14天）

1. Day1-2：baseline 单次跑通并落盘日志。
2. Day3-5：多种子复现实验 + 指标脚本。
3. Day6-8：消融实验 + 图表。
4. Day9-12：论文初稿。
5. Day13-14：润色与投稿材料整理。
