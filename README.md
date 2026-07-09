# Piano Timbre HAPA — 钢琴音色识别系统

基于 **HAPA（Harmonic-Aligned Pitch-Zone Adversarial Network）** 的 8 类钢琴品牌音色识别项目，包含：

- **深度学习核心库**（谐波对齐输入 + 音区对抗 + Focal Loss）
- **训练脚本**（CNN / HAPA / 传统 ML / 连续乐曲）
- **FastAPI 后端 + React 前端** 原型平台
- **预训练模型权重**（HAPA 最优单模型、Top-5 集成、ResNet18、SqueezeNet、ML 基线等）

数据集来源：[ccmusic-database/pianos](https://huggingface.co/datasets/ccmusic-database/pianos)（CCMusic 钢琴音质数据集）。

---

## 目录结构

```
.
├── apps/
│   ├── api/          # FastAPI 后端（推理、可视化、评分、报告）
│   └── web/          # React + Vite 前端
├── src/
│   └── piano_timbre_hapa/   # 核心 Python 包（数据、模型、训练、推理）
├── scripts/          # 训练与评估脚本
├── configs/          # 训练配置与模型注册表
├── checkpoints/      # 预训练权重（Git LFS）
├── data/
│   ├── raw/          # 数据集缓存目录（需自行下载）
│   └── processed/    # 音色评分表等静态资源
└── runtime/          # 上传文件、历史记录、导出报告（运行时生成）
```

---

## 环境要求

- **Python** 3.10+
- **Node.js** 18+（前端）
- **Git LFS**（拉取 `.pth` / `.joblib` 权重）
- **GPU** 可选（CUDA 推荐；CPU 亦可推理）

---

## 快速开始

### 1. 克隆仓库并拉取权重

```bash
git clone https://github.com/hao-jie-git/piano-timbre-hapa-release.git
cd piano-timbre-hapa-release
git lfs install
git lfs pull
```

### 2. Python 环境

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

# 安装 PyTorch（按你的 CUDA 版本选择，示例为 CPU）
pip install torch torchvision torchaudio

# 安装其余依赖
pip install -r requirements.txt

# 以可编辑模式安装核心包
pip install -e .
```

> **GPU 用户**：请先到 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应 CUDA 版本的 `torch` / `torchvision` / `torchaudio`，再执行 `pip install -r requirements.txt`。

### 3. 下载数据集

```bash
python scripts/download_dataset.py
```

数据将缓存到 `data/raw/hf_datasets_cache/`。首次下载需联网，体积较大。

### 4. 环境检查

```bash
python scripts/check_env.py
```

### 5. 启动后端

```bash
# 复制环境变量模板
copy .env.example .env        # Windows
# cp .env.example .env        # Linux / macOS

python -m apps.api.main
```

默认地址：`http://127.0.0.1:8000`  
API 文档：`http://127.0.0.1:8000/docs`

### 6. 启动前端

```bash
cd apps/web
npm install
npm run dev
```

默认地址：`http://localhost:5173`

---

## 预置模型

模型清单见 `configs/model_registry.json`：

| 模型 ID | 说明 |
|---|---|
| `hapa_best` | HAPA-full 最优单模型（eval 协议） |
| `hapa_ensemble_top5` | 去重 Top-5 HAPA 多数投票集成 |
| `resnet18_eval` | ResNet18 参照模型 |
| `squeezenet_eval` | SqueezeNet 轻量 CNN |
| `ml_rf_8class` | Random Forest（8_class 音频级） |
| `ml_svm_8class` | SVM-RBF（8_class 音频级） |
| `continuous_music` | 连续乐曲音符级识别（ResNet18） |

权重路径均在 `checkpoints/` 下，已通过 Git LFS 管理。

---

## 训练

所有训练脚本从项目根目录运行。

### 下载数据（如未下载）

```bash
python scripts/download_dataset.py
```

### CNN 基线（ResNet18 / SqueezeNet 等）

```bash
python scripts/train_cnn.py --config configs/train_resnet18.yaml
python scripts/train_cnn.py --config configs/train_squeezenet.yaml
```

### HAPA-full

```bash
python scripts/train_hapa_full.py --config configs/hapa_full.yaml
```

### HAPA-lite（仅音区对抗）

```bash
python scripts/train_hapa_lite.py --config configs/hapa_lite.yaml
```

### HAPA 超参数搜索（40 + 20 阶段）

```bash
python scripts/run_hapa_search.py --config configs/hapa_search.yaml
```

### 传统 ML 基线（8_class DSP 特征）

```bash
python scripts/extract_dsp_features.py
python scripts/train_ml_baselines.py --config configs/ml_rf_full.yaml
python scripts/train_ml_baselines.py --config configs/ml_svm_full.yaml
```

### 连续乐曲模型

```bash
python scripts/train_continuous_music.py --config configs/train_continuous_music.yaml
```

### 评估

```bash
python scripts/evaluate_hapa_full.py --config configs/hapa/hapa_best.yaml --checkpoint checkpoints/production/hapa_best/best_model.pth
python scripts/evaluate_cnn.py --config configs/train_resnet18.yaml --checkpoint checkpoints/baselines/resnet18/best_model.pth
python scripts/evaluate_ml_baseline.py --config configs/ml_rf_full.yaml
```

### 单文件音频推理（CLI）

```bash
python scripts/predict_audio.py --audio path/to/note.wav --model hapa_best
```

---

## Web 平台功能

- 音频上传与波形 / Mel / MFCC 可视化
- 多模型推理（HAPA、集成、CNN、ML、连续乐曲）
- Top-3 候选概率与 HAPA 机制解释
- 概率加权音色评分（基于 `data/processed/piano_score_table.json`）
- 批量分析与报告导出

---

## 方法概要

**HAPA** 在 ResNet18 特征提取骨干上扩展：

1. **谐波对齐输入**：由钢琴键位索引（0–87）计算 f₀ 与谐波掩膜，构造三通道 Mel 输入  
   `X = [Mel, Mel + α·(Mel⊙Mask), Mask]`，最优配置 `α=0.5, K=8`
2. **音区对抗分支**：GRL + 低/中/高音区辅助分类，降低音区捷径依赖
3. **Focal Loss**：品牌 8 类主分类；音区分支为加权交叉熵（`λ_adv=0.1`）

---

## 常见问题

**Q: `git clone` 后模型无法加载？**  
A: 执行 `git lfs pull` 确保 `.pth` 文件完整下载（非 LFS 指针）。

**Q: 前端连不上后端？**  
A: 确认后端已启动，且 `apps/web/.env` 或根目录 `.env` 中 `VITE_API_BASE_URL=http://127.0.0.1:8000`。

**Q: 数据集在哪里？**  
A: 运行 `scripts/download_dataset.py`，不会随仓库提交。

---

## 许可证

研究/课程项目用途。数据集使用请遵循 [ccmusic-database/pianos](https://huggingface.co/datasets/ccmusic-database/pianos) 与 CCMusic 相关条款。

---

## 引用

若使用 CCMusic 数据集，请引用：

> Zhou M, Xu S, Liu Z, et al. CCMusic: An Open and Diverse Database for Chinese Music Information Retrieval Research. *TISMIR*, 2025.
