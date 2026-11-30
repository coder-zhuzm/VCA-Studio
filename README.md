# VCA-Studio V2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

一站式 **AI 翻唱、字幕式改词、音高精修与 48kHz 声学模型训练** 桌面工作台。  
面向追求高质量成品的人声翻唱制作，采用 **「本地轻量控制面 (`app/`) + 跨端重算力执行面 (`worker/`)」** 进程级解耦架构，兼顾 `8GB` 消费级显卡安全运行与云端高性能算力调度。

![VCA-Studio AI 翻唱与改词工作台](docs/images/workbench.png)

---

## 核心能力

### 1. 四步翻唱与改词闭环工作台
- **双模式素材接入**：支持整曲上传自动执行 **三段串行分离**（BS-Roformer 主伴奏分离 → Mel-Band Karaoke 去和声 → Mel-Band DeReverb 去混响）；也支持直接导入手头已有干声 / 伴奏或 **ACE Studio 修完干声**，跳过分离直奔换声或混音。
- **方案 A · 原词快速换声**：内置 `RVC v2 (48kHz)` + `FAISS` 768 维检索与清辅音气声保护（`protect`），完整保留原唱呼吸、转音与情感动态。
- **方案 B · 免乐理改词改音高**：
  - 支持搜歌拉取 LRC 时间轴对词、或 `faster-whisper large-v3-turbo` 带时间轴自动识词，配合外置 **`openvpi/SOME`** 扒谱 + **`qiuqiao/SOFA`** 音节级强制对齐与调式识别；
  - 像改字幕一样在分句输入框内 **任意增减字**，自动完成连音延展（`-`）与长音符切分、同步歌唱多音字词典注音及倒字提示；
  - 默认开启 **Scale Lock（调内防跑调吸附）** 的汉字音高条编辑器（支持 600ms 防抖自动保存），叠加原唱 RMVPE 曲线作为参考；
  - **局部改词「原唱混合保真」渲染**：未改词且未改音高的乐句直接切取原唱 `lead_dry` 送入 `RVC v2 (48k)` 保留 100% 真人表现力，仅改词/改音高乐句调用 **`SoulX-Singer`（Score-conditioned MIDI 模式）** 合成导唱再过 `RVC v2 (48k)`，并支持单句 SHA1 增量缓存与原唱 A/B 对比试听（单句试听绝不覆盖整曲主唱轨）。
- **ACE Studio 双向互通桥**：支持单独导出 UTF-8 中文歌词 `.mid` 或一键打包导出 **`.mid + 变调伴奏 .wav`（`.zip`）**，导回 `.mid` 自动防二次叠加移调；也支持将 ACE Studio 渲染的干声 `.wav` 拖回工作台秒过 `48k RVC + 棚级母带`。

### 2. 全链路音频处理流程

```mermaid
flowchart LR
  A["原曲 / 干声与伴奏导入"] --> B{"模式选择"}
  B -->|整曲输入| C["三段高保真分离<br/>BS-Roformer → Karaoke → DeReverb"]
  B -->|已有干声 / ACE干声| D["直接进入工作流"]
  C --> D

  D --> E["方案 A：原词直换<br/>RVC v2 48k + FAISS"]
  D --> F["方案 B：扒谱与改词<br/>LRC / ASR 对齐 + 自动排音 + Scale Lock"]
  F -->|内置歌声合成| G["SoulX-Singer (Score MIDI)<br/>2.82GB FP16 旁路推理"]
  F -->|外部精修互通| H["导出 UTF-8 .mid ↔ ACE Studio"]
  G --> I["RVC v2 48k 音色锁定"]
  H --> I

  E --> J["Step 4 棚级自动混音与母带<br/>Rubberband 移调 · Pedalboard 效果链 · Pyloudnorm (-10.5/-14 LUFS)"]
  I --> J
```

### 3. 歌手声学模型库与 48kHz 训练中心
- **一键导入现成模型**：直接上传外部 `.pth` 权重与 `.index` 索引即可投入使用。
- **干声 80/20 黄金配比体检**：支持按「低/中/高音歌曲 + 普通话朗读」分档上传，自动检测湿声串音并抢救、统一 `48kHz -18 LUFS` 归一化、`Silero-VAD` 留白切片，并将朗读占比默认锁定在 `20%` 上限，同时生成 `RMVPE` 歌手音域档案（`model_profile.json`）供自动智能定调。
- **自包含 RVC v2 训练内核**：集成 `48k/40k` 数据预处理、`RMVPE` 音高提取、`768` 维 ContentVec 特征、FAISS 索引自动构建及验证集过拟合监控。

![歌手模型库与 48k 训练中心](docs/images/train.png)

### 4. 棚级自动化混音与母带
- **无损伴奏移调**：通过 `ffmpeg librubberband` / `pyrubberband` 对伴奏与和声轨同步进行保共振峰移调。
- **人声效果器链**：基于 `pedalboard` 构建 90Hz 高通、去齿音、260Hz 低中频去浑浊、10kHz 空气感提亮、双级压缩与板式混响，支持无伴奏时的纯人声棚级精修母带。
- **智能母带总线**：同/跨性别和声智能混回，`pyloudnorm` 标准化至 `-10.5 LUFS`（热歌/短视频）或 `-14.0 LUFS`（流媒体标准）并配合 `-1.0 dBFS` 真峰值限制器防削波。

### 5. 跨端算力调度与显存守卫

| 运行端 | 典型硬件 | 调度方式 | 显存策略 |
| :--- | :--- | :--- | :--- |
| **本地 Windows 生产机** | `RTX 2060 SUPER 8GB` | 本地子进程直跑（`--desktop` / `--browser`） | 严格单模型驻留 + `VRAMGuard` 退出即释放（实测峰值 `<5.5GB`，`SoulX-Singer FP16` 峰值 `2.82GB`） |
| **macOS 开发机** | Apple Silicon / CPU | 本地控制面 + 轻量单句调试 | MPS / CPU 兼容回退 |
| **Google Colab** | `NVIDIA L4 24GB` | 官方 Google Drive 投递箱（无内网穿透） | 大 Batch 高速训练与长曲推理 |
| **AutoDL 云端弹性卡** | `RTX 4090 24GB` | SSH 隧道 + SFTP 同步 + 队列清空自动关机 | 云端常驻 Worker 服务 |

---

## 快速开始

### Windows (`RTX 2060S 8GB`)
```powershell
# 1. 初始化 Python 虚拟环境、PyTorch CUDA 依赖（含 pywebview / silero-vad）与前端构建
.\scripts\setup_win_2060s.ps1

# 2. （可选）外置部署 SoulX-Singer 歌声合成与 SOME+SOFA 扒谱对齐至 D:\VCA_External\
.\scripts\setup_soulx_singer.ps1
.\scripts\setup_some_sofa.ps1

# 3. 启动桌面端工作台（默认 pywebview 窗口，加 --browser 切浏览器访问）
.\scripts\run_win_2060s.ps1
```
启动后访问 `http://127.0.0.1:17860`（Windows 默认数据与模型权重统一存储于 `D:\VCA_External\{vca_data,models_cache}`，避免占用 C 盘空间）。

### macOS
```bash
chmod +x scripts/setup_macos.sh scripts/run_macos.sh
./scripts/setup_macos.sh
./scripts/run_macos.sh
```

### 云端算力接入
- **Google Colab (`L4`)**：打开 `notebooks/VCA_Colab_Worker.ipynb` 挂载 Google Drive 监听投递箱，在本地「算力节点配置」中指向对应同步目录即可。
- **AutoDL (`4090`)**：在实例运行 `python -m worker.cli serve --host 127.0.0.1 --port 18860`，在本地配置 SSH 节点参数。

---

## 工程结构与开发文档

```text
VCA-Studio/
├─ app/           # 本地轻量控制面 (FastAPI + SQLite WAL + Range 音频流 + 三端调度器)
├─ worker/        # 重算力执行包 (三段分离 / 80-20质检 / RVC v2 48k / SoulX-Singer桥接 / 自动混音)
├─ web/           # React + TypeScript + Ant Design 深色 DAW 工作台
├─ scripts/       # Windows / macOS 初始化与一键启动脚本
├─ notebooks/     # Google Colab L4 投递箱笔记本
├─ tests/         # 端到端自动化测试套件
└─ docs/          # 架构设计、当前进度与后续规划文档
```

- **最终定稿架构、现状台账与演进规划**：[docs/VCA_V2_PLAN.md](docs/VCA_V2_PLAN.md)
- **SoulX-Singer 外置部署与对接指南**：[docs/SOULX_SINGER_INTEGRATION.md](docs/SOULX_SINGER_INTEGRATION.md)

### 自动化验证
```bash
.venv/Scripts/python -m pytest -v tests/
npm --prefix web run build
```

---

## 开源协议与第三方依赖声明

本项目自身代码基于 [MIT License](LICENSE) 开源。以下第三方组件与外置预训练权重遵循各自上游协议（不随本仓库分发权重文件）：

- **pedalboard**（Spotify）：`GPL-3.0`（用于棚级人声效果链）
- **SoulX-Singer**（Soul-AILab）：`Apache-2.0`（外置歌声合成引擎）
- **openvpi/SOME**：`CC BY-NC-SA 4.0`（外置歌声转 MIDI 扒谱模型）
- **qiuqiao/SOFA**：`MIT`（外置歌声强制对齐引擎）
- **faster-whisper / Silero-VAD / RVC v2 / audio-separator**：`MIT`

> **注**：Google Colab 与 AutoDL 云端算力节点目前为远期实验性预留能力，当前开发重心与完整验证均面向本机 Windows `RTX 2060 SUPER 8GB` 本地闭环。
