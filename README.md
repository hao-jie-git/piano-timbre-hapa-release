# Piano Timbre HAPA — 钢琴音色识别系统

基于 **HAPA（Harmonic-Aligned Pitch-Zone Adversarial Network）** 的 8 类钢琴品牌音色识别项目。

**仓库地址**：https://github.com/hao-jie-git/piano-timbre-hapa-release

---

## 资源位置一览

克隆仓库后，各关键资源的位置如下：

| 资源 | 路径 | 是否随仓库提交 | 获取方式 |
|---|---|---|---|
| **模型权重** | `checkpoints/` | ✅ 是（Git LFS） | `git lfs pull` |
| **原始数据集** | `data/raw/hf_datasets_cache/` | ❌ 否 | 见下方「下载数据集」 |
| **音色评分表** | `data/processed/piano_score_table.json` | ✅ 是 | 直接使用 |
| **拼接连续乐曲（8 首）** | `runtime/test_audio/synthetic/` | ✅ 是 | 直接使用，或脚本重新生成 |
| **后端代码** | `apps/api/` | ✅ 是 | 见下方「启动后端」 |
| **前端代码** | `apps/web/` | ✅ 是 | 见下方「启动前端」 |
| **训练 / 评估脚本** | `scripts/` | ✅ 是 | 从项目根目录运行 |
| **核心 Python 包** | `src/piano_timbre_hapa/` | ✅ 是 | `pip install -e .` |

### 模型权重（`checkpoints/`）

| 路径 | 说明 |
|---|---|
| `checkpoints/production/hapa_best/best_model.pth` | HAPA-full 最优单模型 |
| `checkpoints/production/cnn_squeezenet_eval/best_model.pth` | SqueezeNet |
| `checkpoints/production/continuous_music_resnet18/best_model.pth` | 连续乐曲识别模型 |
| `checkpoints/baselines/resnet18/best_model.pth` | ResNet18 参照 |
| `checkpoints/baselines/ml_rf_full/best_ml_model.joblib` | Random Forest |
| `checkpoints/baselines/ml_svm_full/best_ml_model.joblib` | SVM-RBF |
| `checkpoints/baselines/hapa_search/a|b/hapa_*/best_model.pth` | Top-5 集成成员（5 个） |

完整清单与 UI 映射见 `configs/model_registry.json`。

> **注意**：克隆后必须执行 `git lfs pull`，否则 `.pth` 文件只是 LFS 指针，模型无法加载。

### 数据集（需自行下载）

原始数据集 **不随仓库提交**（体积大、受 CCMusic 条款约束）。下载后缓存到：

```
data/raw/hf_datasets_cache/ccmusic-database___pianos/
├── 8_class/      # 音频级协议（531 train / 68 val / 69 test）
└── eval/         # 切片级协议（14678 train / 1835 val / 1839 test）
```

下载命令（需联网）：

```bash
python scripts/download_dataset.py
```

数据来源：[ccmusic-database/pianos](https://huggingface.co/datasets/ccmusic-database/pianos)（CCMusic 钢琴音质数据集）。

可选：在 `.env` 中设置 `HF_TOKEN=...` 可加速 Hugging Face 下载。

### 拼接连续乐曲（已提交）

仓库已包含 8 首由 8_class 同音源单音拼接而成的测试曲，用于连续乐曲识别验证：

```
runtime/test_audio/synthetic/
├── synthetic_pearlriver.wav
├── synthetic_youngchang.wav
├── synthetic_steinway_t.wav
├── synthetic_hsinghai.wav
├── synthetic_kawai.wav
├── synthetic_steinway.wav
├── synthetic_kawai_g.wav
└── synthetic_yamaha.wav
```

重新生成或验证（需先下载 8_class 数据集 + 拉取 continuous_music 权重）：

```bash
python scripts/validate_continuous_music.py
```

报告输出到 `runtime/reports/continuous_music/eval_report.md`。

### 前后端代码位置与启动

| 组件 | 代码位置 | 启动命令 | 默认地址 |
|---|---|---|---|
| **后端 API** | `apps/api/`（入口 `apps/api/main.py`） | `python -m apps.api.main` | http://127.0.0.1:8000 |
| **前端 Web** | `apps/web/`（入口 `apps/web/src/main.tsx`） | `cd apps/web && npm run dev` | http://localhost:5173 |
| **API 文档** | — | 后端启动后访问 | http://127.0.0.1:8000/docs |

前后端需同时运行。前端通过 `VITE_API_BASE_URL`（见 `.env.example`）连接后端。

---

## 目录结构

```
.
├── apps/
│   ├── api/              # FastAPI 后端
│   └── web/              # React + Vite 前端
├── src/piano_timbre_hapa/  # 核心 Python 包
├── scripts/              # 训练、评估、下载、验证脚本
├── configs/              # 训练配置与 model_registry.json
├── checkpoints/          # 预训练权重（Git LFS）
├── data/
│   ├── raw/              # 数据集缓存（download_dataset.py 下载）
│   └── processed/        # 音色评分表
└── runtime/
    ├── test_audio/synthetic/  # 8 首拼接连续乐曲
    ├── uploads/          # 用户上传（运行时）
    ├── history/          # 分析历史（运行时）
    └── reports/          # 导出报告（运行时）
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

### 3. 下载数据集（训练 / 完整复现需要）

```bash
python scripts/download_dataset.py
```

仅运行 Web 推理平台时，**可不下载数据集**（权重 + 评分表已足够上传音频推理）。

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

### 6. 启动前端

```bash
cd apps/web
npm install
npm run dev
```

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

---

## 训练与评估

所有脚本从**项目根目录**运行。训练前需先 `python scripts/download_dataset.py`。

```bash
# CNN 基线
python scripts/train_cnn.py --config configs/train_resnet18.yaml

# HAPA-full
python scripts/train_hapa_full.py --config configs/hapa_full.yaml

# HAPA 超参数搜索
python scripts/run_hapa_search.py --config configs/hapa_search.yaml

# 传统 ML（8_class DSP 特征）
python scripts/extract_dsp_features.py
python scripts/train_ml_baselines.py --config configs/ml_rf_full.yaml

# 连续乐曲模型
python scripts/train_continuous_music.py --config configs/train_continuous_music.yaml

# 评估
python scripts/evaluate_hapa_full.py --config configs/hapa/hapa_best.yaml --checkpoint checkpoints/production/hapa_best/best_model.pth

# 单文件推理
python scripts/predict_audio.py --audio path/to/note.wav --model hapa_best

# 连续乐曲验证（8 首拼接曲 8/8）
python scripts/validate_continuous_music.py
```

---

## Web 平台功能

- 音频上传与波形 / Mel / MFCC 可视化
- 多模型推理（HAPA、集成、CNN、ML、连续乐曲）
- Top-3 候选概率与 HAPA 机制解释
- 概率加权音色评分
- 批量分析与报告导出

---

## 方法概要

**HAPA** 在 ResNet18 特征提取骨干上扩展：

1. **谐波对齐输入**：由钢琴键位索引（0–87）计算 f₀ 与谐波掩膜，构造三通道 Mel 输入  
   `X = [Mel, Mel + α·(Mel⊙Mask), Mask]`，最优配置 `α=0.5, K=8`
2. **音区对抗分支**：GRL + 低/中/高音区辅助分类
3. **Focal Loss**：品牌 8 类主分类（`λ_adv=0.1`）

---

## 常见问题

**Q: `git clone` 后模型无法加载？**  
A: 执行 `git lfs pull`。若文件只有 100 多字节，说明 LFS 未拉取完整。

**Q: 前端连不上后端？**  
A: 确认后端已启动；检查 `.env` 中 `VITE_API_BASE_URL=http://127.0.0.1:8000`。

**Q: 数据集在哪里？**  
A: 不在仓库内。运行 `python scripts/download_dataset.py` 下载到 `data/raw/hf_datasets_cache/`。

**Q: 拼接连续乐曲在哪里？**  
A: 已在 `runtime/test_audio/synthetic/`。也可运行 `python scripts/validate_continuous_music.py` 重新生成。

**Q: 不下载数据集能做什么？**  
A: 可启动 Web 平台，上传自己的音频做 HAPA / 集成 / ML 推理；训练与完整实验复现需下载数据集。

---

## 许可证

研究/课程项目用途。数据集使用请遵循 [ccmusic-database/pianos](https://huggingface.co/datasets/ccmusic-database/pianos) 与 CCMusic 相关条款。

---

## 引用

若使用 CCMusic 数据集，请引用：

> Zhou M, Xu S, Liu Z, et al. CCMusic: An Open and Diverse Database for Chinese Music Information Retrieval Research. *TISMIR*, 2025.
