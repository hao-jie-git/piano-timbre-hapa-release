# Checkpoints

所有模型权重统一存放在此目录，分为两层：

- **`production/`** — 当前 UI / 主报告使用的模型（4 套）
- **`baselines/`** — 对比实验与论文 backbone

详见根目录 **`INDEX.md`** 第二部分模型说明，以及 **`configs/model_registry.json`**。

权重文件不入 Git（见 `.gitignore`）。
