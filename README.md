# VCA-Studio V3.1

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

一站式 **本地 AI 翻唱、自动精修、限定区间改词、本地精修曲库与 48kHz 声学模型训练** 桌面工作台。  
**选模型，拖入干声或整曲，一键入队**——先交付完整 RVC 直接换声干声 **A**（永久只读），再仅为检出异常的乐句生成局部精修候选 **B**，在同一个时间点无跳转 A/B 对比并按版本导出。

面向 **Windows 单卡 `8 GB` 显存** 本地离线闭环（模型备齐后完全断网运行，不依赖 ACE Studio 订阅），采用 **「本地轻量控制面 (`app/`) + 隔离重算力执行面 (`worker/`)」** 进程级解耦架构，提供 Windows / macOS / Linux **一键启动脚本**，并 **100% 向下兼容、完整保留 V2 改词工作台、模型库与 48kHz 训练中心**。

---

## 界面总览（V3 三页主流程）

> 注：界面设计稿中的歌名与进度数值仅作示意；实际队列阶段严格按「素材准备 → 基础换声 → 逐句检查 → 局部修复 → 结果整理」顺序执行。

### 1. 新建翻唱（首页只保留一个主操作）
选模型、拖入或批量添加干声/整曲（自动识别输入类型并允许一键修正）、可选绑定伴奏与歌词、开启或关闭「自动精修」，点击 **加入队列** 即可继续投下一首；高级参数按模型自动记忆并支持另存预设。

![VCA-Studio V3 新建翻唱](docs/images/v3_create.png)

**已有歌词？** 可直接导入本地 LRC 或文本；也可在「添加歌词 → 在线搜词」按歌名、歌手匹配，预览并确认版本后使用。在线查询需自备妖狐 API Key，严格离线模式下可继续使用本地歌词。[配置与版本核对](docs/YAOHUD_LYRICS.md) · [V3.1 智能歌词工作台](docs/VCA_V31_LYRICS_WORKSPACE.md)

### 2. 任务队列（一首歌只占一条任务）
持久化 FIFO 单卡串行队列：单卡一次只驻留一个重模型；基础干声 **A** 写入完成即可抢先试听，后台继续生成问题句精修候选 **B**，待试听任务不占 GPU、不阻塞下一首；支持单任务取消、异常中断重启续跑与分轨歧义手工恢复。

![VCA-Studio V3 任务队列](docs/images/v3_queue.png)

### 3. 精修台（只听需要判断的几秒）
左侧按优先级列出标红乐句（时间、歌词、可解释疑因），顶部 WaveSurfer 峰值波形直观高亮异常区；双 `<audio>` 同步时钟实现同时间点 **A/B 无缝切换**（不跳回句首、不触发重新推理、默认循环本句 `±0.5s` 上下文），支持 `Space` / `A` / `B` / `Enter` / `Ctrl+Z` 快捷键、原词强制重做、多版本导出与随时回退原始直出 **A**。

![VCA-Studio V3 精修台 A/B 乐句对比](docs/images/v3_review.png)

---

## 核心架构与音频链路

```mermaid
flowchart LR
  A["拖入干声 / 整曲<br/>(可选伴奏与歌词)"] --> B{"1. 素材准备<br/>自动识别输入类型"}
  B -->|整曲输入| C["三段串行分离<br/>BS-Roformer → Karaoke → DeReverb<br/>(严格标签识别 / 歧义暂停可手工选轨)"]
  B -->|已有干声| D["跳过分离<br/>沿用原干声"]
  C --> D

  D --> E["2. 基础换声 (版本 A)<br/>RVC v2 48k + FAISS + Protect<br/>写盘即刻可播放 · 永久只读保护"]
  E -->|关闭自动精修| J["5. 结果整理与导出<br/>版本化 WAV · 始终可回退 v1"]
  E -->|开启自动精修| F["3. 逐句检查<br/>RMVPE F0 + 乐句切分<br/>5 类可解释异常检测 + 误报护栏"]
  F -->|全曲正常 / 缺 SoulX| J
  F -->|检出问题句| G["4. 局部修复 (候选 B)<br/>SoulX-Singer (control=melody F0)<br/>单次转调记账 → RVC 48k → 质检门控"]
  G --> H["A/B 精修台<br/>同点切换 · 逐句定稿 · 交叉淡化拼接"]
  H --> J
```

---

## V3 核心能力亮点

### 1. 严格分轨防误选与可恢复机制（M0-01）
- 剥离输入文件名与模型名后缀后，再基于分隔符输出元数据与标准音轨标签解析（绝不按列表下标硬猜）。
- 当分离器产物存在歧义或空轨时，抛出结构化 `StemSelectionError` 并将任务暂停为 **`需要选择音轨`**，在队列中手工指定映射并可按模型持久化记住，恢复后无需重跑前置步骤。

### 2. SoulX-Singer F0 旋律局部精修（M1-01 / M1-02）
- 在原有 V2 `control="score"`（改词 MIDI 驱动）基础上，新增 V3 **`control="melody"`**（原词 F0 旋律曲线驱动）：
  - 直接读取 `SoulX-Singer` 的 `config.yaml` 音频帧率，按时间轴在浊音区间内做对数 Hz 重采样并严格对齐帧数，保留原唱滑音与气韵。
  - **单次转调记账**：将音区偏置与目标移调合并为单次移调（SoulX 侧 `k+o`，RVC 侧反向 `-o`），杜绝二次叠加移调。
- 显式乐句动作（`auto` / `keep_direct` / `clean_local` / `rvc_retry` / `resing_midi` / `resing_f0`）与 `dirty` 状态彻底解耦；支持**唱词和音高都不变时**仍对指定乐句强制生成候选 B，且绑定源音频、`.pth`、`.index` 内容摘要缓存，绝不污染母带 A。

### 3. 可解释乐句诊断与保守自动精修（M3-01 / M3-02）
- 面向五类真实翻唱瑕疵提供可解释标签：**和声残留 (`harmony_bleed`)、八度跳变 (`octave_jump`)、换声发糊 (`rvc_mumble`)、原干声含糊 (`source_mumble`)、句间杂音 (`inter_phrase_noise`)**；内置**自然颤音 / 气声起音 / 快唱密集音节**三类误报护栏，不展示无根据的“相似度分数”。
- 仅对标红乐句生成至多 1 个候选 **B** 并经过静音/削波/越界质检门控；当本地未部署 `SoulX-Singer` 时，任务平滑降级为 `completed_direct_only` 并交付完整直接换声 **A**，绝不静默退回低质机械合成。

### 4. 三层离线能力矩阵与零隐式联网（M4-01）
离线模式（设置页开关或环境变量 `VCA_OFFLINE_MODE=1`）启用后，系统在控制面与执行面双重拦截联网行为（禁止在线搜词 `/api/lyrics/*`、禁止云端算力调度、导出 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 并拦截分离器与 Whisper 隐式下载），并将本地模型就绪度清晰划分为三层：

| 能力层级 | 所需本地权重 | 缺失时表现 |
| :--- | :--- | :--- |
| **1. 干声直换 (`direct_rvc`)** | `rmvpe/rmvpe.pt` + `contentvec/pytorch_model.bin` + 歌手 `.pth` | 提示缺失项路径，不尝试联网下载 |
| **2. 整曲分离 (`full_song_separation`)** | `BS-Roformer` + `Mel-Band Karaoke` + `Mel-Band DeReverb` | 仍可直接拖入干声完成翻唱 |
| **3. 自动精修 (`auto_refine`)** | `SoulX-Singer/model.pt`（可选 `Whisper` / `SOME` / `SOFA`） | 自动降级交付完整直出版本 **A** |

**首次使用整曲分离**　打开右上角「设置 → 本机离线能力与资源清单」。在允许联网时关闭「严格离线模式」，点「一键安装缺失项」，也可逐项点击「安装」。下载仅涉及整曲分离的三个公开模型、对应配置和模型目录，不上传音频。干声直换可跳过这一步。

默认「自动测速」使用 4 线程下载大模型。可以改为「国内镜像优先」（HF-Mirror / GH-Proxy）或「仅 GitHub 源站」，可选 1、2、4、8 线程。自动测速及镜像优先会访问第三方镜像，下载文件均按内置 SHA-256 校验。

下载中可查看速度与当前文件预计剩余时间。点「暂停」可换源、调整线程后继续。重启客户端后再点安装，会复用已保存的模型分片。源站不支持分片时自动改为单连接，该文件中断后需要重新下载。旧版下载器的临时文件无法续传，已完整安装的模型会保留。

安装过程中可关闭弹窗。完成后面板会自动刷新，确认「整曲分离」已就绪后可重新开启严格离线。若校验失败，按提示检查原文件后重试。严格离线环境可使用 `scripts/import_offline_bundle.py` 导入本地包，保留 `audio_separator` 下的配置和 `download_checks.json`。

### 5. V3.1 音质专项与工作流增强（Q01–Q11）
- **版本一致性与统一候选质检（Q01 / Q02 / Q03）**：
  - 每次局部重唱按 `take_id` 独立留档并绑定内容摘要、时间区间与歌词快照；A/B 采纳与撤回和 `score_json` 在同一 SQLite 事务提交，409 冲突零副作用。
  - 自动精修、手动重唱、试听、采纳与导出共用统一门禁（`vca_candidate.py`），SoulX 导唱预检异常直接提前终止且单句隔离；支持默认关闭的逐句诊断追踪（`vca_trace.py`）定位首错阶段。
- **歌词音素安全、音高保护与串行决策路由（Q04 / Q05 / Q06 / Q07）**：
  - 改词前执行容量预检（防截字/越句），阻止未确认歌词或不支持方言的自动普通话重唱；独立离线 F0 复核器保护颤音、滑音、换气与有意八度跳进。
  - 去混响损伤检测按句对齐比较 `lead_raw` 与 `lead_dry`，仅问题句备选换源（绝不拿全曲混音替代）；按决策表串行回退并实施跨重启尝试上限（单句 ≤2 / 全曲 ≤6）。
- **异音检测、真峰值回读与四分类精修台（Q08 / Q09）**：
  - 区分源削波、模型尖刺、接缝爆音、持续窄带啸叫（仅标注不自动陷波）与监听回授；导出支持 `vocal_pcm` / `master_mix` 与 ITU-R BS.1770 真峰值回读（优先 `ffmpeg ebur128`，次选 4× SciPy）。
  - 精修台按 **`待补词 / 待试听 / 保留 A / 已采用`** 四桶归类，默认聚焦待判断乐句、展示候选取舍与拒收原因，提供**仅试听等响开关**（不改导出文件）与全场景 B→A 回退。
- **独立可控扩展模块（Q10 / Q11）**：
  - **本地精修曲库（Q10，`PUT /api/v3/library/enabled`）**：沉淀已分离干轨与人工校对歌词/乐谱，切换目标音色直接复用，跳过重复分离与识词，支持原文件变更/缺失检测、重定位与版本回退。
  - **限定区间局部改词（Q11，`PUT /api/v3/bounded_edit/enabled`）**：支持在单句内圈定子区间改词并显式展示含淡化边界，仅重唱区间内片段，区间外严格保持原 16/24/32-bit 或 float 立体声 PCM 逐采样一致。

### 6. 完整保留 V2 专业工作台与 48kHz 训练中心
顶部导航栏可随时无缝切换至完整保留的 V2 页面，且 V3/V3.1 数据库表（V3 核心 3 表 `v3_covers` / `v3_model_presets` / `v3_stem_mappings` + Q10 曲库 3 表 `v3_song_library` / `v3_song_library_versions` / `v3_song_voice_runs`）与工程输出目录（`projects/<id>/v3/`）均为**纯增量设计**，100% 兼容并保护旧 V2 工程与歌手模型：
- **V2 改词与混音工作台 (`/workbench`)**：字幕式任意增减字排音、Scale Lock 汉字音高编辑、ACE Studio UTF-8 `.mid` 双向互通、Rubberband 无损移调 + Pedalboard 棚级人声链 + Pyloudnorm（`-10.5 / -14.0 LUFS`）自动母带。
- **V2 模型库与 48kHz 训练中心 (`/train`)**：外部 `.pth` / `.index` 一键导入、低/中/高音歌曲 + 朗读 `80/20` 黄金配比质检、Silero-VAD 切片、歌手音域建档与自包含 RVC v2 训练。

<details>
<summary>展开查看 V2 专业改词工作台与 48kHz 训练中心界面</summary>

![V2 AI 翻唱与改词工作台](docs/images/workbench.png)

![V2 歌手模型库与 48kHz 训练中心](docs/images/train.png)

</details>

---

## 快速开始

### 一键启动（日常推荐）

初始化好 `.venv` 后，可直接通过项目根目录的一键脚本启动（自动检查服务是否已运行避免重复拉起、自动检测前端源码更新并构建 `web/dist`、后端 `/api/health` 就绪后自动打开桌面窗或默认浏览器）：

- **Windows**：直接双击根目录 **`start_vca_studio.bat`**（或在终端运行 `.\start_vca_studio.bat`）
  - 常用参数：`.\start_vca_studio.bat --browser`（强制浏览器模式）、`--rebuild`（强制重新构建前端）、`--port 17861`（指定端口）
  - 若需要独立桌面快捷方式 `.exe`，可在 PowerShell 运行 `.\scripts\build_launcher_exe.ps1` 生成 `VCA-Studio.exe`
- **macOS / Linux**：
  ```bash
  ./start_vca_studio.sh             # 支持 --browser / --rebuild / --port <PORT>
  ```

### Windows 首次环境初始化（`RTX 2060 SUPER 8GB` 本地主力环境）
```powershell
# 1. 初始化 Python 虚拟环境、PyTorch CUDA 依赖（含 pywebview / silero-vad）与前端构建
.\scripts\setup_win_2060s.ps1

# 2. （可选）外置部署 SoulX-Singer 歌声合成与 SOME+SOFA 扒谱对齐至 D:\VCA_External\
.\scripts\setup_soulx_singer.ps1
.\scripts\setup_some_sofa.ps1

# 3. 检查本地离线资源三层就绪度与许可声明（零联网）
.\.venv\Scripts\python.exe scripts\import_offline_bundle.py --check --cache-dir D:\VCA_External\models_cache

# 4. 启动工作台（双击 start_vca_studio.bat，或使用 PowerShell 脚本）
.\start_vca_studio.bat
# 或：.\scripts\run_win_2060s.ps1
```
启动后默认访问 `http://127.0.0.1:17860`（Windows 下运行数据与模型权重统一收口于 `D:\VCA_External\{vca_data,models_cache}`，避免占用 C 盘）。

### macOS（开发 / 轻量调试）
```bash
chmod +x scripts/setup_macos.sh scripts/run_macos.sh start_vca_studio.sh
./scripts/setup_macos.sh
./start_vca_studio.sh
```

### 离线资源包导入与匿名盲听评测
```bash
# 从本地 ZIP 或解压目录安全导入离线模型权重（防路径穿越）
python scripts/import_offline_bundle.py --bundle path/to/vca_offline_pack.zip --cache-dir D:\VCA_External\models_cache

# M1-03 / Q12：生成 Direct / SoulX-F0 / SoulX-MIDI (-16 LUFS 等响) 严格匿名盲听包与评测报告模板
python scripts/eval_m1_three_way.py --help
```

### 自动化验证
```bash
# 后端全量单元测试（含 Red Line #10、V3 M0~M4 与 V3.1 Q01~Q12 离线门禁回归）
pytest -q tests/

# 前端 TypeScript 类型检查 + Vite 生产构建
npm --prefix web run build
```

---

## 工程结构与开发文档

```text
VCA-Studio/
├─ start_vca_studio.bat             # Windows 双击一键启动脚本（自动构前端/防重复拉起/就绪开页）
├─ start_vca_studio.sh              # macOS / Linux 一键启动脚本
├─ vca_candidate.py                 # V3.1 统一候选质检门禁（Q03/Q08 异音检测与真峰值回读）
├─ vca_trace.py                     # V3.1 默认关闭的逐句检查点诊断追踪与首错定位（Q01）
├─ app/                             # 本地轻量控制面（严禁 import worker）
│  ├─ main.py                       # 本地启动入口（/api/health 就绪等待、pywebview 缺失自动退回浏览器）
│  ├─ server.py                     # FastAPI 主入口、V2 API、离线模式守卫
│  ├─ v3_routes.py                  # V3 / V3.1 REST & WebSocket API（队列/精修/曲库/限定改词/离线体检）
│  ├─ db/                           # SQLite WAL Schema（V2 + V3 + Q10 曲库增量表）与原子事务仓储
│  ├─ services/                     # V3 持久化队列编排、PCM 位深保真拼接、离线清单、V2/Q04/Q11 排音
│  └─ dispatchers/                  # 本地子进程调度器（全局单卡互斥锁，含 Colab / AutoDL 预留）
├─ worker/                          # 隔离重算力执行面（python -m worker.cli run --job job.json）
│  ├─ cli.py                        # 统一 Worker CLI（含离线环境变量注入与 VRAMGuard）
│  └─ pipelines/                    # 三段分离 / RVC 48k / SoulX F0+MIDI 桥接 / 乐句诊断 / 局部精修 / 自动混音
├─ web/                             # React 19 + TypeScript（V3 Tailwind 4/Radix/Motion + V2 AntD 6 隔离共存）
│  └─ src/v3/                       # V3 首页、队列、四分类 A/B 精修台、本地曲库、F0 Canvas、Zustand Store
├─ scripts/                         # 环境初始化、.exe 启动器构建、外置引擎部署、离线包导入与 Q12 盲听评测
├─ tests/                           # 全链路自动化测试套件（M0~M4 + V3.1 Q01~Q12 + V2 回归）
└─ docs/                            # 架构、部署与历史规划文档
   ├─ VCA_V3_ARCHITECTURE.md        # V3 / V3.1 架构规格、API 契约、离线矩阵与 8GB 实机验收手册
   ├─ SOULX_SINGER_INTEGRATION.md   # SoulX-Singer 双模式（F0 旋律 / MIDI 改词）部署与对接指南
   └─ VCA_V2_PLAN.md                # V2 阶段历史架构与定稿记录（归档参考）
```

- **V3 / V3.1 架构规格、API 契约与 8 GB 实机验收手册**：[docs/VCA_V3_ARCHITECTURE.md](docs/VCA_V3_ARCHITECTURE.md)
- **SoulX-Singer 双模式（F0 / MIDI）外置部署与对接指南**：[docs/SOULX_SINGER_INTEGRATION.md](docs/SOULX_SINGER_INTEGRATION.md)
- **V2 历史架构与定稿记录**：[docs/VCA_V2_PLAN.md](docs/VCA_V2_PLAN.md)

---

## 开源协议与第三方依赖声明

本项目自身代码基于 [MIT License](LICENSE) 开源。以下第三方组件与外置预训练权重遵循各自上游协议（不随本仓库分发模型权重文件）：

| 组件 / 权重 | 协议 | 商用合规提示 | 用途 |
| :--- | :--- | :--- | :--- |
| **SoulX-Singer**（Soul-AILab） | `Apache-2.0` | 允许（遵守协议条款） | V3 F0 局部精修 & V2 改词导唱 |
| **RVC v2 / RMVPE / ContentVec / audio-separator** | `MIT` | 允许 | 48kHz 声学换声与三段人声分离 |
| **faster-whisper / Silero-VAD / qiuqiao/SOFA** | `MIT` | 允许 | 可选离线识词、VAD 切片与强制对齐 |
| **pedalboard**（Spotify） | `GPL-3.0` | 注意 GPL 传染条款 | V2 棚级人声效果链 |
| **openvpi/SOME**（预训练权重） | **`CC BY-NC-SA 4.0`** | **仅限非商业用途（NC）** | 可选歌声转 MIDI 扒谱（缺失时自动回退 RMVPE 颤音平滑切分） |

> **实机验收状态说明**：当前 `main` 分支已完成 V3（M0 ~ M4-01）、V3.1 音质专项（Q01 ~ Q11 全部实现 + Q12 评测脚本/匿名盲听模板/离线门禁）与一键启动脚本；Linux CPU 自动化验证基线为 `pytest -q tests/` **143 passed, 0 failed, 1 skipped**（含真实子进程调度、P0/P1/P2 审计与 Q01–Q12 回归）、`npm --prefix web run build` 0 error 及 `1183×820` 浏览器端到端烟雾通过。Windows `RTX 2060 SUPER 8GB` 真实权重显存双口径实测、本机 `ffmpeg` 真峰值回读校验、物理断网整曲回归与 Q12 24 组留出盲听请按 [docs/VCA_V3_ARCHITECTURE.md](docs/VCA_V3_ARCHITECTURE.md) 第 6、7 节验收清单执行。
