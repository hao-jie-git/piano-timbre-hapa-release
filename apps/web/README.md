# piano-timbre-hapa Web UI

React + TypeScript + Vite 前端，对接 `apps/api/` FastAPI 后端。

## 前置条件

- 项目根目录 Python 虚拟环境：`../../.venv`（创建：`scripts/bootstrap_venv.ps1`）
- Node.js 18+ 与 npm
- 根目录 `.env`（可从 `.env.example` 复制）

## 安装依赖（首次）

```powershell
cd d:\github_project\piano\apps\web
npm install
```

## 启动（推荐：一键前后端）

在项目根目录：

```powershell
.\scripts\run_ui_dev.ps1
```

Linux/macOS：

```bash
bash scripts/run_ui_dev.sh
```

浏览器打开：**http://localhost:5173**（API 默认 **http://127.0.0.1:8000**）

## 手动分别启动

**终端 1 — 后端**（项目根目录）：

```powershell
$env:PYTHONPATH="src;."
.\.venv\Scripts\python.exe -m apps.api.main
```

**终端 2 — 前端**：

```powershell
cd apps\web
npm run dev
```

## 环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | 前端请求 API 的基址 |
| `UI_API_PORT` | `8000` | 后端端口 |
| `UI_WEB_PORT` | `5173` | Vite 开发端口 |

## 构建生产包

```bash
npm run build
```

输出目录：`apps/web/dist/`
