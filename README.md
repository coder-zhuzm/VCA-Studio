# VCA-Studio

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向个人高质量 AI 翻唱、零乐理改词改音高与自定义 48k 声学模型训练的生产力工作台。

采用 **「`app/` 本地轻量控制面 + `worker/` 三端统一重算力执行面」** 进程级解耦架构，原生支持本地 `RTX 2060 SUPER (8GB)`、**Google Colab (`L4 24GB`)** 与 **AutoDL (`RTX 4090`)** 弹性算力调度，并提供与 **ACE Studio** 无缝互通的 UTF-8 中文歌词 `.mid` 双向桥。

---

## 核心特性

- **三段式高保真分离**：基于 `audio-separator` 严格串行执行「主伴奏分离 → Karaoke 主唱/和声拆离 → Mel-Band DeReverb 主唱去混响」，每阶段退出强制释放显存，8GB 显卡亦可稳定运行。
- **干声 80/20 黄金配比体检与建档**：支持「低音/中音/高音歌曲 + 普通话朗读」分档上传，湿声/串音自动抢救、48kHz `-18 LUFS` 归一化、80ms 呼吸保护切片，自动将朗读占比上限控制在 `20%` 并生成歌手 RMVPE 音域分位数档案（`model_profile.json`）。
- **自包含 RVC v2 (`48k`) 训练与 FAISS 检索推理**：完整支持 48k/40k 数据预处理、RMVPE 基频提取、768 维特征与 `faiss-cpu` `.index` 自动构建检索、8G/24G 显存自适应 Batch 训练与验证集过拟合监控。
- **零乐理改高改词工作台**：
  - **一键智能定调**：根据歌手舒适音域与原曲音高自动推荐最佳人声/伴奏升降调半音数（支持同性别同步移调与跨性别八度贴合）。
  - **像改字幕一样任意增减字**：增字自动转连音 `-` 并对半切分长音符，减字自动合并/转连音，内置 `pypinyin` 歌唱多音字词库与中文倒字提示。
  - **调内防跑调吸附（Scale Lock）**：Canvas 汉字音高条默认开启调式吸附（按住 `Alt` 临时解锁），避免拖音跑调。
  - **句级 SHA1 增量缓存**：改哪句只重渲染哪句，未改动句直接命中本地缓存秒级交叉淡化拼接。
  - **ACE Studio 双向互通桥**：支持导出/导入标准 UTF-8 中文歌词 `.mid`，也可直接拖回 ACE Studio 渲染好的导唱干声接管后续 48k RVC + 自动混音。
- **棚级自动混音与母带**：`pyrubberband` 伴奏无损变调 + `pedalboard` 人声效果链（90Hz 高通、去齿音、260Hz 减浑浊、10kHz 空气感、双级压缩、25ms 预延迟板式混响）+ 和声智能混回 + `pyloudnorm`（`-10.5 LUFS` 热歌 / `-14.0 LUFS` 流媒体）与 `-1.0 dBFS` 真峰值限制器。
- **三端算力一键切换**：
  - **Local**：本地 Windows (`RTX 2060S`) / macOS 独立子进程
  - **Google Colab (`L4 24GB`)**：通过官方 Google Drive 投递箱（`jobs_inbox / jobs_outbox`）与 `models_cache` 持久化缓存运行，**不使用任何内网穿透**
  - **AutoDL (`RTX 4090`)**：SSH 端口转发 + SFTP 自动同步 + 队列清空自动关机

---

## 目录结构

```text
VCA-Studio/
├─ app/           # 本地轻量控制面（FastAPI + SQLite WAL + HTTP Range 音频流 + 三端调度器）
├─ worker/        # 独立重算力执行包（分离 / 干声 QC / RVC v2 / 扒谱 / SoulX-Singer / 自动混音）
├─ notebooks/     # Google Colab L4 一键运行笔记本 (VCA_Colab_Worker.ipynb)
├─ web/           # React + TypeScript + Ant Design 前端工作台
├─ scripts/       # macOS 与 Windows (RTX 2060S) 一键初始化与启动脚本
└─ tests/         # 自动化测试套件
```

---

## 快速开始

### Windows (`RTX 2060 SUPER 8GB`)

在 PowerShell 中执行：

```powershell
.\scripts\setup_win_2060s.ps1
.\scripts\run_win_2060s.ps1
```

### macOS（开发 / 控制面 / 轻量调试）

```bash
chmod +x scripts/setup_macos.sh scripts/run_macos.sh
./scripts/setup_macos.sh
./scripts/run_macos.sh
```

启动后浏览器会自动打开 `http://127.0.0.1:17860`。

### Google Colab (`L4 24GB`) 云端算力

1. 在 Colab 中打开 `notebooks/VCA_Colab_Worker.ipynb`（运行时选择 `L4 GPU`）并依次运行 3 个单元格。
2. 在本地前端「算力节点配置」中新增 **Colab Drive 投递箱** 节点，指向本机同步的 Google Drive `VCA-Studio` 目录并设为当前激活节点。

### AutoDL (`RTX 4090`) 云端算力

1. 在 AutoDL 实例中启动远端 Worker：
   ```bash
   python -m worker.cli serve --host 127.0.0.1 --port 18860
   ```
2. 在本地前端「算力节点配置」中新增 **AutoDL SSH 隧道** 节点，填写 SSH 信息，可按需开启「队列清空后自动关机」。

---

## 自动化测试

```bash
# 后端全量测试
.venv/bin/python -m pytest -v tests/

# 前端类型检查与构建
cd web && npm run build
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
