# VCA-Studio V2 架构重构与落地执行规格书（供研发模型直接照此施工）

> **文档性质**：已与用户完成全部需求澄清与技术选型拍板的**定稿执行蓝图（Single Source of Truth）**。
> **核心原则**：执行模型请严格遵照本文档的架构边界、模型选型、数据结构与「十条防踩坑红线」编码落地，**严禁擅自缩水音频管线或回退旧版缺陷设计**。

---

## 1. 已锁定的需求、硬件与边界约束

1. **阶段定位**：一期纯自用生产力工具，核心追求 **「全流程自动化 + 最高成品音质」**；先重后端硬核能力闭环，前端务实清晰够用即可；**彻底不做实时变声**。
2. **真实开发与运行硬件**：
   - **开发机**：macOS（日常写码、跑前后端控制面与轻量单句测试）；
   - **本地测试/生产机**：Windows 台式机（`NVIDIA RTX 2060 SUPER, 8GB 显存`）；
   - **云端算力 1（赠送算力白嫖主力）**：**Google Colab (`NVIDIA L4, 24GB 显存`)**，需提供一键启动 `.ipynb` 笔记本；
   - **云端算力 2（弹性租卡主力）**：**AutoDL (`RTX 4090, 24GB 显存`)**，支持 SSH 隧道一键直连与任务跑完自动关机。
3. **干声训练集真实来源**：歌手专门录制的 **「低音歌曲 + 中音歌曲 + 高音歌曲 + 普通话朗读」** 干声文件。
4. **改音高与改词真实交互诉求**：
   - 用户**不懂专业乐理**，拒绝复杂五线谱/专业编曲器参数；
   - 核心诉求是 **「一键智能定声高（升降调）+ 像改字幕一样整首任意增减字改词 + 自动锁死调式防跑调的汉字音高条微调」**；
   - 用户本机已安装使用 **ACE Studio**，一期同步提供低成本 **`.mid`（含 UTF-8 中文歌词与曲速）双向导入导出互通桥**：云端 `L4` 在线时可走内置 `SoulX-Singer` 全自动出改词导唱；本地离线或精修时可一键导出 `.mid` 喂给 ACE Studio 出干声，再拖回本系统秒过 `48k RVC + 棚级自动混音`。

---

## 2. 现有仓库代码审计与去留决策

必须在本仓库内演进为 **「`app/` 本地轻量控制面 + `worker/` 三端统一重算力执行面」** 架构，对旧代码的处置如下：

| 现有文件 | 旧实现问题 | V2 改造指令 |
| :--- | :--- | :--- |
| `app/main.py` & `app/api/bridge.py` | 耦合 `window.pywebview.api`，试听靠 `read_work_audio` 把整首 WAV 转 Base64 字符串过桥，大文件爆内存且无法拖动定位 | 新增 `app/server.py`（`FastAPI + Uvicorn + WebSocket`，默认监听 `127.0.0.1:17860`），提供支持 HTTP `Range` 的流式音频静态路由；`main.py` 改为启动本地 FastAPI 后用浏览器或 `pywebview` 加载 |
| `app/application/work_service.py` & `storage.py` | 979 行单体，频繁全量重写 `works.json`，写死本地 `SLOT.run` | 升级为 `app/db/sqlite_store.py`（Python 内置 `sqlite3` 开启 `WAL` 模式），统一抽象 `ComputeDispatcher`（支持 `local` / `autodl_ssh` / `colab_drive` 三种后端） |
| `app/infrastructure/rvc_engine.py` | 调 `rvc-python` CLI，**仅支持推理、完全不支持训练**，无 48k 训练与 `.index` 构建能力 | 废弃对 `rvc-python` 的依赖；在 `worker/` 内集成 `Applio / RVC-v2` 核心训练与推理代码（MIT 协议），完整支持 48k/40k 数据预处理、RMVPE 提 F0、HuBERT/ContentVec 提特征、训练与 FAISS 建索引 |
| `app/infrastructure/uvr_worker.py` | 用老旧 `5_HP-Karaoke-UVR.pth` 当主分离模型，缺标准三段剥离 | 重写为 `worker/pipelines/separate.py`：基于 `audio-separator` 串行执行 **Mel-Band 主伴奏分离 → Karaoke 去和声 → Mel-Band DeReverb 去混响** |
| `app/infrastructure/pitch_analyzer.py` | 16kHz 自相关切碎音符，`align_lyrics` 按总时长等分歌词 | 废弃旧对齐算法；新建 `worker/pipelines/transcribe_score.py`，采用 **`SOME` + `RMVPE` + `faster-whisper / Paraformer` + `SOFA`** 生成字音精确对齐的 `score.json` |
| `app/application/stitch_service.py` | 绝对时间轴拼接逻辑清晰，但缺人声混音链与交叉淡化细节 | 保留绝对时间轴思想，升级为支持「乐句级（Phrase）增量缓存重渲染交叉淡化拼接」+ `worker/pipelines/auto_mix.py` 棚级母带混音 |

---

## 3. V2 目录结构、数据库与核心数据契约

### 3.1 目标目录结构
```text
VCA-Studio/
├─ app/                           # 本地轻量控制面 (Mac / Win 通用，启动仅需轻量依赖)
│  ├─ server.py                   # FastAPI 入口 (REST + WebSocket 任务流 + Range 音频文件流)
│  ├─ main.py                     # 桌面/本地启动器 (--browser 或 pywebview 壳)
│  ├─ config.py                   # 路径与全局配置
│  ├─ db/
│  │  ├─ schema.sql               # SQLite 表结构 (datasets, models, projects, jobs, compute_nodes)
│  │  └─ repo.py                  # SQLite WAL 仓储封装
│  ├─ services/
│  │  ├─ score_reflow.py          # 免乐理分句任意增减字自动排音、调式检测与吸附、倒字提示
│  │  ├─ midi_io.py               # 基于 mido 的 ACE Studio 兼容 UTF-8 中文歌词 .mid 导入导出
│  │  └─ pitch_advisor.py         # 基于模型舒适音域与原曲音高的自动最佳升降调计算
│  └─ dispatchers/
│     ├─ base.py                  # ComputeDispatcher 抽象接口
│     ├─ local_runner.py          # 本地子进程调度 (Win 2060S / Mac MPS)
│     ├─ autodl_ssh.py            # AutoDL SSH 端口转发 + SFTP 自动同步 + 跑完自动关机
│     └─ colab_drive.py           # Google Drive 同步投递箱调度器 (jobs_inbox / jobs_outbox)
├─ worker/                        # 重算力执行包 (独立 pyproject.toml，部署于 Win 2060S / Colab L4 / AutoDL)
│  ├─ pyproject.toml
│  ├─ cli.py                      # python -m worker.cli run --job job.json (本地/Colab/SSH 统一调用契约)
│  ├─ http_server.py              # AutoDL 远端常驻轻量 Worker HTTP 服务
│  ├─ vram_guard.py               # 显存守卫上下文管理器 (退出阶段强制 del + gc + cuda.empty_cache)
│  └─ pipelines/
│     ├─ separate.py              # 三段式 Mel-Band-Roformer 分离管线
│     ├─ dataset_qc.py            # 低中高歌+朗读 80/20 配比清洗、湿声抢救、Silero-VAD 切片、音域统计
│     ├─ rvc_core/                # 精简自包含的 RVC v2 (48k/40k) 训练 + RMVPE + FAISS 索引 + 推理实现
│     ├─ transcribe_score.py      # SOME + RMVPE + ASR + SOFA 扒谱对齐 + Krumhansl 调式识别
│     ├─ svs_render.py            # SoulX-Singer (MIDI Score 模式) 句级导唱渲染 + RVC 48k 串联套模
│     └─ auto_mix.py              # pyrubberband 伴奏变调 + pedalboard 人声效果器链 + IR 卷积混响 + pyloudnorm 母带
├─ notebooks/
│  └─ VCA_Colab_Worker.ipynb      # Google Colab L4 一键运行笔记本 (Drive 缓存模型权重 + 监听投递箱)
└─ web/                           # React + TypeScript + Ant Design 前端工作台
```

### 3.2 `VocalScore` 乐谱与改词核心数据结构（`score.json`）
前后端与 Worker 统一使用以下 JSON 结构描述扒谱、改词与音高编辑状态：
```json
{
  "version": 1,
  "bpm": 120.0,
  "detected_key": { "root": "C", "mode": "major", "scale_pitch_classes": [0, 2, 4, 5, 7, 9, 11] },
  "transpose_vocal_semitones": -3,
  "transpose_inst_semitones": -3,
  "f0_reference": { "hop_sec": 0.01, "hz": [0.0, 261.6, 263.1] },
  "phrases": [
    {
      "id": "phr_001",
      "index": 0,
      "start": 12.40,
      "end": 16.80,
      "orig_lyrics": "原来你是我最想留住的幸运",
      "new_lyrics": "原来你是我最想守护的风景",
      "dirty": false,
      "rendered_wav": "phrase_caches/phr_001_a8f3c1.wav",
      "notes": [
        { "id": "n_001", "start": 12.40, "end": 12.75, "midi": 64, "char": "原", "pinyin": "yuan", "type": "lyric" },
        { "id": "n_002", "start": 12.75, "end": 13.10, "midi": 66, "char": "来", "pinyin": "lai", "type": "lyric" },
        { "id": "n_003", "start": 13.10, "end": 13.35, "midi": 67, "char": "-", "pinyin": "-", "type": "slur" }
      ]
    }
  ]
}
```
* `type` 枚举：`"lyric"`（实字发音）、`"slur"`（一字多音连音拖腔，对应字符 `"-" `）、`"rest"`（休止静音）。

---

## 4. 六大核心算力管线精确技术选型与参数规范

### 4.1 三段式高保真分离 (`worker/pipelines/separate.py`)
使用 `audio-separator` 包，**严格串行加载三个模型（每步跑完立即释放显存，保证 `2060S 8GB` 峰值显存 `<5.5GB`）**：
1. **主伴奏分离**：默认权重 `model_bs_roformer_ep_317_sdr_12.9755.ckpt`（或 `mel_band_roformer_kim_ft_unwa.ckpt`） → 产出 `stems/vocals_all.wav` + `stems/instrumental.wav`。
2. **主唱/和声剥离**：输入 `vocals_all.wav`，加载 `mel_band_roformer_karaoke_aufr33_viperx.ckpt` → 产出 `stems/lead_raw.wav` + `stems/backing_harmonies.wav`。
3. **主唱去混响**：输入 `lead_raw.wav`，加载 `dereverb_mel_band_roformer_anvuew.ckpt`（备选 `UVR-DeEcho-DeReverb.pth`） → 产出 `stems/lead_dry.wav`。

### 4.2 「低中高歌曲 + 朗读」干声清洗与音域建档 (`worker/pipelines/dataset_qc.py`)
1. 支持传入带分类标签的音频文件列表：`tag in {"song_low", "song_mid", "song_high", "speech"}`。
2. **湿声/伴奏残留检测与自动抢救**：对每条干声抽样检测背景伴奏能量与混响衰减；超阈值自动调用 4.1 的 Karaoke + DeReverb 洗干后再切片。
3. **智能切片与 80/20 黄金配比**：
   - 采样率统一转为无损 `48000Hz` 单声道 `float32`，响度归一至 `-18 LUFS`；
   - 使用 `Silero-VAD` 结合短时能量谷值切分为 `3.5s ~ 10.0s` 片段（切点两端保留 `80ms` 自然呼吸缓冲，严禁硬切吞字头）；
   - 计算歌唱总有效时长 $T_{\text{song}}$ 与朗读总时长 $T_{\text{speech}}$：若 $T_{\text{speech}} > 0.25 \times T_{\text{song}}$，按信噪比（SNR）从高到低择优截取朗读切片使占比锁定在 **`20%`**。
4. **音域基因提取**：对全部歌唱切片运行 `RMVPE`，统计有声帧基频分位数 `p05, p15, p50, p85, p95`（单位 Hz 与浮点 MIDI 音高），写入训练产出的 `model_profile.json`。

### 4.3 RVC v2 (`48k`) 训练与推理 (`worker/pipelines/rvc_core/`)
1. **默认规格**：采样率 `48k`，版本 `v2`（`768` 维 ContentVec 特征），音高提取器强制默认 `rmvpe`；预训练底模默认 `f0G48k.pth` / `f0D48k.pth`（兼容导入 `Ov2Super` 等第三方 48k 歌唱底模）。
2. **硬件自适应超参**：
   - `Colab L4 (24GB)` / `AutoDL 4090`：`batch_size = 12 ~ 16`, `fp16 = True`；
   - `Win RTX 2060S (8GB)`：`batch_size = 4`, `fp16 = True`；
   - 默认总轮数 `250 epochs`（每 `25 epochs` 保存检查点，同时记录验证 Mel Loss 曲线，出现连续上升过拟合迹象时标记最佳轮次检查点）。
3. **自动构建索引**：特征提取完成后立即用 `faiss-cpu` 训练并写出 `added_*.index`，推理默认 `index_rate = 0.70, protect = 0.33, filter_radius = 3, rms_mix_rate = 0.8`。

### 4.4 扒谱对词、免乐理增减字重排与 ACE Studio 互通桥
1. **扒谱与字音对齐 (`transcribe_score.py`)**：
   - `openvpi/SOME` 提取歌唱离散音符（自动平滑人声颤音，避免切碎）；
   - `RMVPE` 提取 10ms 连续参考曲线；
   - 若用户未粘贴原歌词，用 `faster-whisper`（或 `FunASR Paraformer-zh`）识别中文原词；再用 `openvpi/SOFA`（无 SOFA 环境时提供基于 CTC / DTW 音节能量边界的确定性对齐回退）将每个汉字及拖腔 `-` 对齐到 `SOME` 音符上；
   - 用 Krumhansl-Schmuckler 音高类轮廓算法识别全曲大/小调音阶 `scale_pitch_classes`，供前端默认开启「调内防跑调吸附」。
2. **分句任意增减字自动排音算法 (`app/services/score_reflow.py`)**：
   - 输入：原乐句音符列表 $N$（长度 $M$）与新输入纯汉字串 $S$（字数 $K$）。
   - 若 $K = M_{\text{lyric}}$（实字数相等）：保持原有的 `slur ("-")` 位置不变，1:1 替换实字并通过 `pypinyin` 生成不带调号拼音（内置歌唱常用多音字词库）。
   - 若 $K > M_{\text{lyric}}$（**增字**）：① 优先按时长从长到短将句内已有的 `slur ("-")` 音符转为 `lyric` 实字；② 若仍差 $\Delta$ 个字，优先挑时长 $>0.35\text{s}$ 的最长音符对半切分（切分后单音符下限不低于 `0.12s`），直到音符数等于 $K$。
   - 若 $K < M_{\text{lyric}}$（**减字**）：将句尾或短促过渡音符改为 `slur ("-")` 连音（或合并相邻同音高碎音符），使实字恰好填满 $K$ 个主干音符。
3. **ACE Studio `.mid` 双向桥 (`app/services/midi_io.py`)**：
   - 导出 `.mid`：写入 Tempo Track（`bpm`）与单轨 `note_on / note_off`（已叠加 `transpose_vocal_semitones`），并在每个实字/连音音符起始 tick 写入 UTF-8 编码的 `MetaMessage('lyrics')`；同时将伴奏按 `transpose_inst_semitones` 变调导出在同一文件夹，方便一键拖进 ACE Studio。
   - 导入回流：支持用户拖入 ACE Studio 导出的 `.mid`（更新 `score.json`）或直接拖入 ACE Studio 渲染好的导唱干声 `.wav`（直接跳过内置 SVS，进入 RVC 48k 套模 + 自动混音）。

### 4.5 内置改词导唱合成 (`worker/pipelines/svs_render.py`)
- 主引擎集成 `Soul-AILab/SoulX-Singer`（Apache-2.0，Score-conditioned MIDI 模式）：按乐句（`Phrase`，前后各带 `0.3s` 呼吸上下文）渲染出改词后的干净导唱干声 → 紧接送入 4.3 的目标 `RVC v2 (48k)` 模型做音色锁定与 48kHz 升频 → 写入 `phrase_caches/` 供前端单句秒级试听。

### 4.6 棚级自动化混音与母带 (`worker/pipelines/auto_mix.py`)
1. **伴奏高保真变调**：当 `transpose_inst_semitones != 0`（建议范围 `[-5, +5]`），使用 `pyrubberband`（Rubber Band R3 引擎）对 `instrumental.wav` 与 `backing_harmonies.wav` 同步无损移调。
2. **人声后期效果器链（基于 `pedalboard`）**：
   - `HighpassFilter(cutoff_frequency_hz=90)`（切低频浑浊喷麦声）
   - 齿音抑制（`5.5kHz–8.5kHz` 动态压制或窄带衰减） + 中低频泥泞衰减（`260Hz, -2.5dB, Q=1.5`） + 高频空气感提亮（`HighShelfFilter(10000Hz, +2.0dB)`）
   - 双级压缩：`Compressor(threshold_db=-18, ratio=3.5, attack_ms=8, release_ms=80)` 稳住字头与副歌动态
   - 空间融合：内置干净录音棚板式混响脉冲响应（IR WAV 或 `pedalboard.Reverb(room_size=0.45, wet_level=0.18, dry_level=0.88)` + `25ms` 预延迟高切滤波），彻底消除干声贴脸感。
3. **和声智能混回与母带**：
   - 同性别翻唱：原曲分离出的 `backing_harmonies.wav` 默认以 `-5dB` 混入；跨性别翻唱（`abs(transpose_vocal - transpose_inst) >= 6`）：默认静音原和声，或可选将和声轨也过一遍目标 RVC 模型再混回；
   - 母带总线：`pyloudnorm` 响度标准化（预设档位：`短视频/热歌 -10.5 LUFS`、`流媒体标准 -14.0 LUFS`） + `Limiter(threshold_db=-1.0)` 严防削波爆音。

---

## 5. 执行模型严禁触碰的「十条防踩坑红线」

1. **【显存红线】** 在 `RTX 2060S (8GB)` 上，任何两个深度学习模型**严禁同时驻留显存**！每个阶段函数退出前必须在 `finally` 块中显式执行 `del model; gc.collect(); torch.cuda.empty_cache()`。
2. **【Colab 封号红线】** `notebooks/VCA_Colab_Worker.ipynb` 中**严禁安装或调用 `cloudflared`、`ngrok`、`localtunnel` 等任何内网穿透工具暴露 FastAPI 端口**！必须走官方 `google.colab.drive.mount` 读写 Google Drive 投递箱目录（并将 HuggingFace / Roformer / RVC 底模统一缓存到 `/content/drive/MyDrive/VCA-Studio/models_cache/` 避免重复下载）。
3. **【音频流红线】** 前端试听与波形/音高条加载**严禁再走 Base64 字符串过桥**！一律走本地 FastAPI 的 HTTP `Range` 文件流接口（支持 `206 Partial Content`）。
4. **【MIDI 中文乱码红线】** Python `mido` 库默认用 `latin-1` 编码 `MetaMessage('lyrics', text=...)`，直接传中文字符串会抛 `UnicodeEncodeError`！导出 `.mid` 时必须通过底层 UTF-8 字节构造歌词 Meta 事件（或在写出时覆盖编码为 `utf-8`），并用单元测试验证导出的 `.mid` 重新解析能无损读回中文汉字。
5. **【RVC 引擎红线】** 严禁继续用 `rvc-python` 包充当训练引擎；FAISS `.index` 检索在推理时必须确保真实生效（日志需打印检索索引加载路径与特征维度 `768` 校验）。
6. **【跨平台路径红线】** 代码需在 macOS 开发机与 Windows `2060S` 机双端运行，所有路径操作一律使用 `pathlib.Path`，子进程调用统一处理中文路径、空格路径与 UTF-8 环境变量（`PYTHONUTF8=1`）。
7. **【朗读占比红线】** 训练歌唱模型时，若用户混入过多朗读音频，`dataset_qc.py` 必须默认将朗读切片时长上限截断在总训练时长的 `20%`（允许高级参数手动解锁），防止训成缺乏颤音的白嗓模型。
8. **【防跑调默认态红线】** 前端音高字块编辑器必须**默认开启「调内吸附（Scale Lock）」**，上下拖动音符时自动吸附到 `detected_key.scale_pitch_classes` 对应的 MIDI 音高上，仅在按住修饰键（如 `Alt`）或手动关闭开关时才允许停留在调外半音。
9. **【局部渲染缓存红线】** 修改某一句（Phrase）的歌词或音高后，点击试听只能重推 `dirty == true` 的单句（计算 `notes + model_id + params` 的 SHA1 作为缓存文件名），未改动句必须直接命中本地缓存秒拼。
10. **【协议隔离预留】** 虽然一期纯自用允许使用 `SoulX-Singer`（Apache-2.0）、`pedalboard`（GPLv3）及各类预训练权重，代码中仍须保持 `worker/` 与 `app/` 进程级解耦（仅通过 JSON 任务文件 / HTTP 通信，不在 `app/` 中直接 `import worker` 的 GPL 库），为日后商业化闭源客户端预留干净物理边界。

---

## 6. 分步开发里程碑与验收清单（按此顺序逐阶段提交）

### Step 1：V2 控制面底座 + 三段分离 + 干声训练推理 + 自动混音 + Colab/AutoDL 节点
- [ ] **1.1** 实现 `app/db/`（SQLite WAL）与 `app/server.py`（FastAPI + WS 任务状态流 + HTTP Range 音频流），编写 API 自动化测试。
- [ ] **1.2** 创建 `worker/` 包与 `vram_guard.py`，实现 `separate.py`（Mel-Band 三段分离）与 `auto_mix.py`（`pyrubberband` + `pedalboard` + `pyloudnorm` 母带链）。
- [ ] **1.3** 实现 `dataset_qc.py`（低中高歌+朗读 80/20 清洗切片 + 音域统计 `model_profile.json`）与 `rvc_core`（48k 训练、自动建 `.index`、推理）及 `pitch_advisor.py`（自动最佳升降调推荐）。
- [ ] **1.4** 实现 `dispatchers/`（本地子进程 + AutoDL SSH 隧道直连与自动关机 + Colab Drive 投递箱）及一键启动 `notebooks/VCA_Colab_Worker.ipynb`。

### Step 2：自动扒谱对齐 + 免乐理任意增减字排音 + ACE Studio 双向桥 + `SoulX-Singer`
- [ ] **2.1** 实现 `transcribe_score.py`（`SOME` + `RMVPE` + ASR + `SOFA`/对齐回退 + 调式识别），产出标准 `score.json`。
- [ ] **2.2** 实现 `score_reflow.py`（任意增减字自动切分/连音、`pypinyin` 多音字注音）与 `midi_io.py`（UTF-8 中文歌词 `.mid` 双向导入导出，打通 ACE Studio），补齐增减字边界单测与 MIDI 编解码单测。
- [ ] **2.3** 实现 `svs_render.py`（`SoulX-Singer` 句级导唱渲染 + 串联 `RVC 48k` 套模 + 句级缓存拼接）。

### Step 3：实用型 React 前端接入与 Windows `RTX 2060S` 打包联调
- [ ] **3.1** 改造 `web/src/api/` 对接本地 FastAPI + Range 流式播放器，新增「算力节点管理栏（Local / Colab / AutoDL）」与「干声上传体检与一键训练页」。
- [ ] **3.2** 实现实用型「免乐理改高改词工作台」：顶部一键智能定调滑块 + 左侧分句任意增减字输入框 + 右侧带原唱曲线与调内锁（Scale Lock）的 Canvas 汉字音高条 + 单句重渲染循环试听 + 一键导出/导入 ACE Studio `.mid`/干声按钮。
- [ ] **3.3** 提供 Windows `RTX 2060S` 与 macOS 一键环境初始化脚本，完成全链路真机验收。
