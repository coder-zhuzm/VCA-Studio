# VCA-Studio V2 当前进度与后续规划

> **更新时间**：2026-11-29  
> **当前分支**：`main`  
> **架构蓝图**：[VCA_V2_IMPLEMENTATION_PLAN.md](./VCA_V2_IMPLEMENTATION_PLAN.md)

---

## 1. 总体进度概览

VCA-Studio V2 已完成 **P0–P3 主体架构重构** 与 **Windows `RTX 2060 SUPER (8GB)` 真机全链路打通**，涵盖本地轻量控制面（`app/`）、三端算力执行面（`worker/`）、深色 DAW 工作台（`web/`）以及 **`SoulX-Singer` 歌声合成引擎旁路接入**。

```mermaid
flowchart LR
  P0["控制面底座<br/>FastAPI + SQLite WAL + Range流"] -->|已完成| P1["核心音频管线<br/>三段分离 + 80/20清洗 + RVC 48k + 自动混音"]
  P1 -->|已完成| P2["改词与互通<br/>搜词对轴 + 自动排音 + ACE桥 + SoulX-Singer"]
  P2 -->|已完成| P3["DAW 前端工作台<br/>4步闭环 + 实时日志 + DESKTOP壳"]
  P3 -->|下一阶段| P4["精度与体验升级<br/>混合保真拼接 + SOME/SOFA + 云端联调"]
```

---

## 2. 已完成能力清单

### 2.1 控制面与调度 (`app/`)
- **本地服务与流式传输**（`app/server.py`、`app/main.py`）：`FastAPI + Uvicorn + WebSocket` 实时任务日志流、HTTP `206 Partial Content` 音频分片播放、`pywebview` 独立桌面窗口与 `--browser` 双模式启动。
- **持久化存储**（`app/db/schema.sql`、`app/db/repo.py`）：SQLite `WAL` 模式，管理工程、歌手模型、任务队列、算力节点与系统设置。
- **歌词搜寻与对轴服务**（`app/services/lyric_lookup.py`）：对接歌词检索（主源 + 兜底源，内置 QPS 节流），支持 `[mm:ss.xx]` 时间轴解析与制作人员元数据行过滤。
- **免乐理排音与 MIDI 互通**（`app/services/score_reflow.py`、`app/services/midi_io.py`、`app/services/pitch_advisor.py`）：支持任意增减字自动切分/连音、`pypinyin` 多音字注音、倒字检测、UTF-8 中文歌词 `.mid` 双向导出导入（兼容 ACE Studio）及智能最佳升降调推荐。
- **三端算力调度器**（`app/dispatchers/`）：统一抽象 `local_runner`、AutoDL SSH 隧道（含自动关机）与 Google Drive 投递箱（`colab_drive`）。

### 2.2 核心算力管线 (`worker/`)
- **三段式高保真分离**（`worker/pipelines/separate.py`）：串行加载 **BS-Roformer（主伴奏）→ Mel-Band Karaoke（去和声）→ Mel-Band DeReverb（去混响）**，CUDA 自动开启 `use_autocast=True`，单模型驻留并在 `finally` 释放显存。
- **干声 80/20 体检与建档**（`worker/pipelines/dataset_qc.py`）：支持低/中/高歌与朗读分类清洗、湿声检测抢救、48kHz `-18 LUFS` 归一化、Silero-VAD 呼吸缓冲切片、朗读占比默认 `20%` 上限截断，以及 `RMVPE` 音域分位数建档 `model_profile.json`。
- **RVC v2 (`48k`) 训练与推理内核**（`worker/pipelines/rvc_core/`）：完整支持 48k/40k 特征提取（768 维 ContentVec）、`RMVPE` 提音高、训练（3.0s 裁剪窗口 + 显存守卫）、`FAISS` C++ `reconstruct_batch` 与平方反比检索，以及对齐 `RVC1006Nvidia` 的 `protect` 与 5 阶 48Hz 高通滤波。
- **改词歌声合成与增量化渲染**（`worker/pipelines/svs_render.py`、`worker/pipelines/soulx_bridge.py`）：
  - **主引擎**：旁路隔离接入 `Soul-AILab/SoulX-Singer`（`--control score --fp16`），单次加载批量推理后退出子进程彻底回收显存；内置 `pypinyin` 语境音素转换、`u:` 变体及 `phone_set.json` 安全回退映射（详见 [SOULX_SINGER_INTEGRATION.md](./SOULX_SINGER_INTEGRATION.md)）。
  - **离线兜底**：Windows 中文单字独立合成 + 纯 NumPy 自相关测音高 + `ffmpeg rubberband` 保共振峰变速变调对齐，支持 `slur` 稳定元音延音。
  - **增量缓存**：按乐句计算 SHA1 缓存键，仅重渲染选中或脏数据乐句，时间轴交叉淡化拼接。
- **棚级自动混音与母带**（`worker/pipelines/auto_mix.py`）：自动探测 `.venv` 内置 `ffmpeg`（`librubberband` 滤镜）无损变调、`pedalboard` 人声效果器链（高通、去齿音、260Hz 消浑浊、10kHz 空气感、双级压缩、板式混响）+ 和声智能混回 + `pyloudnorm` 母带归一化（`-10.5` / `-14.0 LUFS`）。

### 2.3 深色 DAW 前端工作台 (`web/`)
- **翻唱与改词工作台**（`web/src/pages/Workbench.tsx`）：4 步闭环交互，支持「已有干声/伴奏直导」与「整曲三段分离」切换、「方案 A：原词 RVC 48k 直换」与「方案 B：改词/定调/ACE 互通」双路线、带原唱 RMVPE 参考线的 Scale-Locked 汉字音高条、单句 A/B 对照试听，以及同工程渲染后焦点与草稿状态保持。
- **歌手模型库与训练中心**（`web/src/pages/DatasetTrain.tsx`）：支持页面直接上传导入外部 `.pth + .index` 模型与本地一键训练。
- **混合算力节点配置与全局任务抽屉**（`web/src/pages/ComputeNodes.tsx`、`web/src/App.tsx`）：支持实时查看任务日志、进度及一键取消运行中任务。

---

## 3. 当前验证基线与真机环境

- **测试硬件**：Windows + `NVIDIA GeForce RTX 2060 SUPER (8GB)` + Python `3.12.4` + Node `v24.12.0`
- **单元测试**：`.venv\Scripts\python.exe -m pytest -v tests/` → **23 passed in 24.34s**
- **前端构建**：`npm --prefix web run build` → **构建通过**（Vite 生产包已输出至 `web/dist/`）
- **SoulX-Singer 真机基准**：
  - 推理形态：旁路隔离包 `D:\VCA_External\soulx_pkgs`（`transformers==4.41.2`）+ 模型 `D:\VCA_External\models_cache\soulx_singer\model.pt`
  - 实测显存与耗时（`FP16`）：峰值显存 **`2.82 GB`**，加载 `28.04s`，单句合成 `7.24s`；串联 `1_48k` RVC 48k + FAISS 全链路完成耗时 **`33.40s`**，无 OOM。

---

## 4. 后续迭代规划

### P0 · 短期体验与音质保真（优先）
1. **局部改词“原唱混合保真”拼接**：在 `svs_render.py` 中利用已传入的 `reference_vocal_path`（`lead_dry`），对于**未改词且未改音高**的乐句直接切取原唱干声过 RVC 48k，仅对真正改词/改旋律的乐句走 `SoulX-Singer` 合成，使整首歌最大程度保留真人原唱韵味。
2. **工作区变更整理提交**：核对当前工作区修改与新增文件，按模块拆分为清晰的 Git Commit 记录。
3. **全曲真机压测**：使用完整歌曲实测三段分离耗时与显存峰值，以及批量 30+ 句 `SoulX-Singer` 连续推理的稳定性、音量电平一致性（针对 `SoulX-Singer` 输出峰值偏轻做适度前置电平匹配）和 Step 4 混音听感。

### P1 · 扒谱与对齐精度升级
1. **接入 `openvpi/SOME`**：替代当前基于 RMVPE 连续曲线规则切分的离散音符提取，解决复杂滑音/颤音导致碎音符的问题。
2. **接入 `openvpi/SOFA` 并完善映射**：拉取中文歌声强制对齐模型权重，并在 `worker/pipelines/transcribe_score.py` 中完善 `_run_sofa_forced_alignment` 将 `word_spans` 精确映射到对应 MIDI 音符的逻辑。

### P2 · 云端协同与进阶打磨
1. **云端节点实机联调**：完成 Google Colab (`L4 24GB`) 与 AutoDL (`RTX 4090`) 的远程 `SoulX-Singer` / `RVC` 队列投递与自动关机验收。
2. **和声重渲染与混响扩展**：增加“跨性别翻唱时原曲和声自动过目标 RVC 后混回”选项，以及用户自定义录音棚卷积混响（IR WAV）导入面板。
3. **长音频分段与导出增强**：增加导唱对比开关（切换试听 `SoulX` 原始导唱 vs `RVC` 套模后成品）及多格式成品导出（WAV / FLAC / MP3）。
