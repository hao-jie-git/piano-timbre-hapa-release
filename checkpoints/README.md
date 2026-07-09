# Checkpoints

所有预训练模型权重存放在此目录，通过 **Git LFS** 随仓库提交。

克隆后请执行：

```bash
git lfs install
git lfs pull
```

## 目录说明

- **`production/`** — 主模型（HAPA best、SqueezeNet、连续乐曲）
- **`baselines/`** — 对照模型（ResNet18、ML 基线、HAPA 搜索候选 / 集成成员）

完整清单见根目录 `configs/model_registry.json`。
