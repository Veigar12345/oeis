# SCI Q4 论文项目文件夹

这个文件夹是独立于原始代码目录的新项目空间，尽量避免改动你原来的代码文件夹。

## 文件说明

- `PAPER_PLAN_ZH.md`：基于当前仓库的论文选题与实验路线建议（中文）。

## 使用建议

1. 先在这个目录下继续补充你的实验记录、投稿清单和写作草稿。
2. 原始代码尽量只读取、不改动；若后续必须改代码，可在这里先写改造方案再执行。

## 新增：环境自检

如果实验运行失败（例如 `rl.sh` 退出码非 0），可先执行：

```bash
bash sciq4_project/experiments/check_env.sh
```

输出会保存到 `sciq4_project/artifacts/env_check/`，包括：
- `report.txt`：依赖和关键路径检查结果
- `rl_probe.log`：`rl.sh` 启动探测日志
