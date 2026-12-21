# BiliMCP — B 站视频总结 MCP 服务（适配 Gemini 网页端自定义连接器）

让 `gemini.google.com` 网页端的 **关联应用 → + 自定义** 直接读取 B 站视频内容：支持完整链接、`b23.tv` 短链、BV/av 号、分 P（`?p=N`）。优先获取 B 站字幕；若视频无字幕，自动下载音频并用本地 `faster-whisper` 转写为中文文稿，同时附带视频元信息与热门评论，方便 Gemini 直接生成结构化总结。

所有 Python 环境、模型、音频与转写缓存、日志均保存在**项目目录自身**下（由 `start.bat` 自动隔离环境变量），不污染系统盘。公网 HTTPS 隧道内置官方 `ngrok` Python SDK（纯绿色，不装驱动/虚拟网卡，与代理软件 TUN 模式无冲突，走 443 端口）。

---

## 1. 环境准备（Windows）

1. 安装 [Git](https://git-scm.com/downloads)、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [FFmpeg](https://ffmpeg.org/)（Windows 可直接执行 `winget install Gyan.FFmpeg`）。
2. 克隆仓库并进入项目目录：
   ```powershell
   git clone https://github.com/AsKy-XX/Bili-MCP.git
   cd Bili-MCP
   ```
3. （推荐）提前下载本地语音识别模型（约 1.5 GB，支持断点续传，绕过 `hf-xet` 卡顿）：
   ```powershell
   uv run python download_model.py
   ```
   > 默认使用 `large-v3-turbo` + CUDA `float16`（适合 8 GB 及以上显存的 NVIDIA 显卡）。如果本机没有支持 CUDA 的 NVIDIA 显卡，先启动一次生成 `config.toml`，再把 `[whisper]` 改为：
   > ```toml
   > model = "small"
   > device = "cpu"
   > compute_type = "int8"
   > ```
   > （CPU 转写会明显慢一些；如非中国大陆网络，也可将 `hf_endpoint` 留空以直连 HuggingFace。）

---

## 2. 获取免费的 ngrok Authtoken（约 1 分钟）

1. 打开浏览器访问：https://dashboard.ngrok.com/get-started/your-authtoken （可用 Google 或 GitHub 账号一键免费登录）。
2. 复制页面上的 **Your Authtoken**。
3. **强烈推荐（免费永久固定域名）**：在 ngrok 后台左侧点击 **Domains（域名）**，免费账号自带 1 个开发域名（形如 `xxx.ngrok-free.dev` / `xxx.ngrok-free.app`，且不累积端点使用时长）。填上后每次重启 `start.bat` 连接器 URL 不会变，无需反复在 Gemini 中修改。

---

## 3. 启动与接入 Gemini

1. 双击项目目录中的 `start.bat`（或在终端执行 `cmd.exe /c "start.bat"`）。
   - 脚本会自动用 `uv` 准备 Python 3.12 环境与依赖（`pyproject.toml` 默认配置了清华 PyPI 镜像，如在海外可自行移除该镜像配置）。
2. 首次运行时，窗口会提示你直接粘贴 **ngrok Authtoken**（以及可选的固定域名），回车后自动保存到本地 `config.toml` 并立即启动服务与公网 HTTPS 隧道。
   - 若仅在本机或局域网调试（不供 Gemini 云端访问），可将 `config.toml` 中 `[tunnel]` 的 `provider` 设为 `"none"`。
3. 启动成功后，控制台会打印出完整连接器地址（同时自动复制到剪贴板并写入 `current_url.txt`）：
   ```text
   https://<你的域名>/<随机token>/mcp
   ```
4. 打开浏览器进入 `gemini.google.com` → **关联应用** → **+ 自定义** → 粘贴上述完整 URL 并保存。
5. 之后在 Gemini 对话框里直接发送 B 站链接（例如 `https://www.bilibili.com/video/BV...` 或 `https://b23.tv/...`），让它总结即可。

---

## 4. 注意事项

- **保持窗口运行**：让 Gemini 读取视频期间，需要保持 `start.bat` 窗口开启且电脑未休眠；按 `Ctrl+C` 可安全关闭服务与隧道。
- **长视频后台转写**：无字幕长视频若 40 秒内未转写完，工具会先返回视频元信息 + 简介 + 热评和 `job_id`，Gemini 可稍后自动调用 `get_transcription_result(job_id)` 获取完整文稿。已转写结果会缓存到 `cache/transcripts/`，同一视频二次查询秒回。
- **可选填写 `SESSDATA`（获取 AI 字幕 / 减少风控）**：
  - B 站未登录状态下通常不返回 AI/CC 字幕，此时会自动走本地 Whisper 转写。
  - 若想优先直接拉取 B 站 AI 字幕，或遇到 `-352` 风控，可在 `config.toml` 的 `[bilibili]` 下填入 `sessdata`：
    1. 浏览器登录 `bilibili.com` → 按 `F12` → `Application` → `Cookies` → `https://www.bilibili.com`；
    2. 复制 `SESSDATA` 的值填进 `config.toml` 的 `sessdata = "..."`，保存并重启 `start.bat`。
- **隐私与安全**：`config.toml` 包含你的 `token`、`ngrok_authtoken` 与可选的 `sessdata`，`current_url.txt` 包含访问 `token`（相当于公网连接器密码），两者均已被 `.gitignore` 忽略，**切勿提交到仓库或分享给他人**。
- **关于 ngrok 免费版警告页**：非浏览器后端请求（如 MCP 客户端）通常不会触发浏览器警告页；如果某些客户端支持自定义请求头并提示返回了 HTML，可添加请求头 `ngrok-skip-browser-warning: true`。

---

## 5. 目录结构

- `start.bat`：Windows 一键启动脚本
- `launcher.py`：同时拉起本地服务与公网隧道（支持 `ngrok` / `cloudflared` / `none`）
- `server.py`：MCP Streamable HTTP 服务（基于 `mcp 2.x` `MCPServer`）
- `bili.py`：B 站 API 客户端（含 WBI 签名、短链解析、字幕/音频/热评抓取）
- `asr.py`：本地 `faster-whisper`（CUDA/CPU + `ffmpeg` 直接解码）转写与后台任务队列
- `download_model.py`：支持断点续传的 HuggingFace 模型下载器
- `config.example.toml`：配置文件模板（运行时自动生成本地 `config.toml`）
- `tests/smoke_test.py`：端到端冒烟测试脚本
- 运行时本地生成目录（已 gitignore）：`config.toml`、`current_url.txt`、`cache/`、`models/`、`logs/`、`.uv/`、`.venv/`
