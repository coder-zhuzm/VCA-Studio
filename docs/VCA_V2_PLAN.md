# VCA-Studio V2 最终定稿架构、现状台账与演进规划（历史归档）

> **V3 演进提示**：VCA-Studio 已演进至 **V3（一键入队翻唱、可解释乐句诊断、SoulX F0 局部自动精修、A/B 精修台与三层离线闭环）**，同时 100% 保留并兼容本文档描述的全部 V2 改词工作台、48kHz 训练中心与数据库记录。最新 V3 架构与接口规格请参阅 **[VCA_V3_ARCHITECTURE.md](./VCA_V3_ARCHITECTURE.md)** 与 **[README.md](../README.md)**。  
> **文档性质**：V2 阶段历史架构规格与施工记录（归档参考）。  
> **最后更新时间**：2026-11-30（Phase 1 ~ Phase 3 本地闭环已全部落地并通过 35 项自动化测试）  
> **硬件基准**：Windows 台式机（`NVIDIA GeForce RTX 2060 SUPER, 8GB VRAM`）本地闭环优先；macOS 作为日常代码开发辅助机。

---

## 1. 产品定位与六大已锁定核心决策

1. **阶段定位与算力策略（先彻底打透本地）**
   - 定位为**个人自用优先、兼顾开源共享的高音质 AI 翻唱与改词桌面生产力工作台**，核心追求 **「最高成品音质 + 免乐理高效交互」**，**彻底不做实时变声**。
   - **开发阶段算力唯一重心锁定本机 Windows `RTX 2060S (8GB)`**；云端节点（Google Colab / AutoDL）降级为远期实验性预留（冻结改造，不在当前阶段分散精力）。
2. **存储与目录策略（统一收口至 D 盘外置目录）**
   - 彻底取消在 C 盘 `%APPDATA%` 默认堆积数 GB 音频分轨与模型的做法。
   - Windows 下运行数据与模型权重统一收口至 **`D:\VCA_External\`**：
     - `D:\VCA_External\vca_data\`：存放 SQLite 数据库、翻唱工程分轨（`projects/`）、干声数据集（`datasets/`）、歌手模型库（`models/`）与临时任务目录（`jobs/`）；
     - `D:\VCA_External\models_cache\`：统一存放 Roformer 分离权重、RMVPE、ContentVec、RVC 底模、Whisper、SoulX-Singer、SOME、SOFA 等全部预训练权重。
3. **删除与磁盘瘦身策略（物理真删 + 二次确认）**
   - 在界面删除工程、数据集、歌手模型时，**后端同步物理删除对应磁盘目录**（外部导入模型仅删除拷入库内的副本），前端必须提供清晰的**二次确认弹窗**（标明将永久删除磁盘文件，并为重要模型预留输入名称确认扩展点）。
   - RVC 模型训练完成后，自动清理 `models/<id>/` 下的预处理中间缓存（`0_gt_wavs/`、`2a_f0/`、`3_feature768/`），仅保留推理所需的 `.pth`、`.index` 与 `model_profile.json`。
4. **错误处理策略（宁缺毋滥，严禁静默降级）**
   - **生产环境全面禁止裸 `except` 静默回退低质替身算法**：
     - 禁止 RVC 推理失败时静默退回 `pitch_shift_audio`（原唱纯变调冒充换声）；
     - 禁止缺失 ContentVec 时静默退回 STFT 频谱差分特征；
     - 禁止缺失 RMVPE 时无提示退回 CPU YIN；
     - 禁止 `SoulX-Singer` 未部署或推理报错时吞掉错误静默退回 Windows 机械 TTS 或纯正弦波合成器。
   - 核心权重缺失、模型格式不合规或子进程非零退出时，**必须立即使任务进入 `failed` 状态，并将完整真实的异常堆栈 / stderr 输出到前端日志面板**（轻量桩回退仅允许在单元测试中通过显式环境变量 `VCA_ALLOW_TEST_FALLBACK=1` 开启）。
5. **扒谱对齐与改词合成规格（全部拉满上限）**
   - **顶配扒谱与字音对齐**：外置接入 **`openvpi/SOME`**（歌声离散 MIDI 音符提取）+ **`RMVPE`**（10ms 连续参考曲线）+ **`faster-whisper large-v3-turbo`**（无 LRC 时带时间轴高精度中文识词）+ **`openvpi/SOFA`**（中文歌声强制音节级时间对齐），打通真实的 `SOFA word_spans -> SOME MIDI notes` 映射（有官方 `[mm:ss.xx]` LRC 时支持 LRC 句界约束 + 句内精准对齐）。
   - **局部改词「原唱混合保真」渲染**：全曲渲染时，对**未改词且未改音高**的乐句，直接从原唱干声（`lead_dry`）切取对应片段过 `RVC v2 (48k)`，100% 保留真人呼吸、颤音与情感动态；**仅对真正改词或改旋律的乐句**调用 `SoulX-Singer` 合成导唱再过 `RVC v2 (48k)`，并在时间轴上做电平匹配与余弦交叉淡化拼接。
6. **开源与架构解耦边界**
   - 仓库代码基于 `MIT License` 开源，严格保持 **`app/`（轻量控制面）与 `worker/`（重算力执行面）进程级物理隔离**（`app/` 内严禁 `import worker`）；在 `README.md` 透明声明第三方依赖与模型权重的上游协议（如 `pedalboard` 为 GPLv3、`SoulX-Singer` 为 Apache-2.0）。

---

## 2. 系统架构、目录布局与数据契约

### 2.1 仓库目录结构
```text
VCA-Studio/
├─ app/                           # 本地轻量控制面 (FastAPI + SQLite WAL + Range 流 + 任务队列)
│  ├─ server.py                   # REST API + WebSocket 实时任务流 + HTTP 206 音频流
│  ├─ main.py                     # 启动器 (--desktop 独立窗口轮询健康检查后启动 / --browser 浏览器)
│  ├─ config.py                   # 跨平台路径配置 (Windows 默认指向 D:\VCA_External\)
│  ├─ db/
│  │  ├─ schema.sql               # SQLite 表结构 (compute_nodes, datasets, models, projects, jobs, settings)
│  │  └─ repo.py                  # 线程安全 SQLite WAL 仓储封装
│  ├─ services/
│  │  ├─ lyric_lookup.py          # 在线搜歌与 [mm:ss.xx] LRC 拉取、署名行过滤、QPS 节流
│  │  ├─ score_reflow.py          # 免乐理任意增减字排音、歌唱多音字词典、Scale Lock、倒字检测
│  │  ├─ midi_io.py               # ACE Studio 兼容 UTF-8 中文歌词 .mid 双向导入导出
│  │  └─ pitch_advisor.py         # 基于歌手音域分位数与原曲音高的智能最佳升降调计算
│  └─ dispatchers/
│     ├─ base.py                  # ComputeDispatcher 抽象接口与原子 JSON 写入
│     ├─ local_runner.py          # 本地子进程调度器 (主力生产路径，支持进程树级取消)
│     ├─ autodl_ssh.py            # [远期实验性预留] AutoDL SSH 隧道调度器
│     └─ colab_drive.py           # [远期实验性预留] Google Drive 投递箱调度器
├─ worker/                        # 重算力执行包 (python -m worker.cli run --job job.json)
│  ├─ cli.py                      # 统一 CLI 入口 (run / health / download-models / serve)
│  ├─ protocol.py                 # JobSpec 与进度事件 JSON 协议
│  ├─ vram_guard.py               # 显存守卫上下文管理器 (单模型驻留，退出强制 gc + empty_cache)
│  ├─ http_server.py              # [远期实验性预留] 远端常驻轻量 HTTP 服务
│  └─ pipelines/
│     ├─ separate.py              # 三段串行分离 (BS-Roformer → Karaoke → DeReverb)
│     ├─ dataset_qc.py            # 低中高歌+朗读 80/20 清洗、湿声抢救、Silero-VAD 切片、音域建档
│     ├─ rvc_core/                # 自包含 RVC v2 (48k/40k) 训练、RMVPE、ContentVec 768维、FAISS 检索、推理
│     ├─ transcribe_score.py      # SOME + RMVPE + Whisper Turbo + SOFA / LRC 扒谱对齐与 Krumhansl 调式识别
│     ├─ soulx_bridge.py          # SoulX-Singer 旁路子进程隔离推理与音素安全映射
│     ├─ svs_render.py            # 原唱混合保真 + SoulX 句级增量渲染 + RVC 48k 串联 + SHA1 缓存拼接
│     └─ auto_mix.py              # Rubberband 无损移调 + Pedalboard 棚级人声链 + Pyloudnorm 母带限制
├─ web/                           # React 19 + TypeScript + Ant Design 6 深色 DAW 工作台
├─ scripts/                       # Windows (RTX 2060S) / macOS 环境初始化、外置引擎部署与启动脚本
├─ tests/                         # 端到端自动化测试套件
└─ docs/                          # 项目文档
   ├─ VCA_V2_PLAN.md              # 本文档（唯一权威规划与架构台账）
   └─ SOULX_SINGER_INTEGRATION.md # SoulX-Singer 外置部署与排障手册
```

### 2.2 本机外置存储标准布局（`D:\VCA_External\`）
```text
D:\VCA_External\
├─ vca_data\                      # VCA_DATA_DIR 默认根目录
│  ├─ vca_v2.sqlite3              # SQLite WAL 主数据库
│  ├─ projects\                   # 翻唱工程目录 (删除工程时同步物理清理)
│  ├─ datasets\                   # 干声训练集与清洗切片 (删除数据集时同步物理清理)
│  ├─ models\                     # 歌手声学模型 (.pth + .index + model_profile.json)
│  └─ jobs\                       # 任务运行日志与临时文件 (定期自动清理)
├─ models_cache\                  # VCA_MODELS_CACHE 统一预训练底模缓存
│  ├─ audio_separator\            # BS-Roformer / Karaoke / DeReverb 权重
│  ├─ rvc_pretrained\             # f0G48k.pth, f0D48k.pth
│  ├─ rmvpe\                      # rmvpe.pt
│  ├─ hubert\contentvec\          # config.json, pytorch_model.bin (12层 768维)
│  ├─ whisper\                    # faster-whisper large-v3-turbo 权重
│  ├─ soulx_singer\               # SoulX-Singer config.yaml + model.pt (~2.68GB)
│  ├─ some\                       # openvpi/SOME 预训练权重 (*.ckpt)
│  └─ sofa\                       # openvpi/SOFA 中文强制对齐权重 (*.ckpt)
├─ SoulX-Singer\ & soulx_pkgs\    # SoulX 上游代码仓与旁路隔离包 (transformers==4.41.2)
└─ SOME\ & SOFA\ (& vpi_pkgs\)    # openvpi 扒谱与强制对齐代码仓及旁路隔离依赖
```

> **存量 C 盘数据迁移状态（已完成）**：原 `C:\Users\Administrator\AppData\Roaming\VCA-Studio\.vca_studio` 中的已下载底模（RMVPE / ContentVec / RVC 底模 / Whisper）、已训歌手模型（`1_48k` / `you300`，不含训练中间切片）及 `yaohud_api_key` 配置已合并迁入 `D:\VCA_External\`，C 盘旧目录已物理清理完毕。

### 2.3 核心乐谱与改词数据结构（`score.json`）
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
      "lyric_modified": true,
      "pitch_modified": false,
      "dirty": false,
      "rendered_wav": "D:/VCA_External/vca_data/projects/prj_xxx/phrase_caches/phr_001_a8f3c1.wav",
      "notes": [
        { "id": "phr_001_n001", "start": 12.40, "end": 12.75, "midi": 64, "char": "原", "pinyin": "yuan", "tone": 2, "type": "lyric" },
        { "id": "phr_001_n002", "start": 12.75, "end": 13.10, "midi": 66, "char": "来", "pinyin": "lai", "tone": 2, "type": "lyric" },
        { "id": "phr_001_n003", "start": 13.10, "end": 13.35, "midi": 67, "char": "-", "pinyin": "-", "tone": 0, "type": "slur" }
      ]
    }
  ]
}
```
- `type` 枚举：`"lyric"`（实字发音）、`"slur"`（一字多音连音拖腔 `"-"`）、`"rest"`（休止静音）。

---

## 3. 六大核心管线技术规范

1. **三段式高保真分离（`worker/pipelines/separate.py`）**
   - 基于 `audio-separator`（CUDA 自动启用 `use_autocast=True`）严格串行加载三个模型，每步退出强制清空显存，确保 `RTX 2060S 8GB` 峰值显存 `< 5.5 GB`：
     1. 主伴奏分离：`model_bs_roformer_ep_317_sdr_12.9755.ckpt` → `vocals_all.wav` + `instrumental.wav`；
     2. 去和声：`mel_band_roformer_karaoke_aufr33_viperx.ckpt` → `lead_raw.wav` + `backing_harmonies.wav`；
     3. 去混响：`dereverb_mel_band_roformer_anvuew.ckpt` → `lead_dry.wav`。
2. **干声 80/20 清洗与音域建档（`worker/pipelines/dataset_qc.py`）**
   - 支持 `song_low / song_mid / song_high / speech` 四类分档上传；自动检测混响与伴奏串音并按需调用 Karaoke + DeReverb 洗干；
   - 统一转为 `48000Hz` 单声道 `float32`、`-18 LUFS` 响度归一，使用真实 **`Silero-VAD`** 结合短时能量谷值切分为 `3.5s ~ 10.0s` 片段（两端保留 `80ms` 自然呼吸缓冲）；
   - 默认按信噪比（SNR）从高到低将朗读总时长锁定在总训练时长的 **`<= 20%`**（防训成缺乏颤音的白嗓模型）；对全部歌唱切片批量运行 `RMVPE` 产出 `p05 / p15 / p50 / p85 / p95` 音域档案 `model_profile.json`。
3. **RVC v2 (48k) 训练、模型预检与推理（`worker/pipelines/rvc_core/`）**
   - 默认 `48k` + `v2 (768维 ContentVec 12层)` + `RMVPE` + `f0G48k / f0D48k`；`2060S 8GB` 自适应 `batch_size = 4, fp16 = True`，监控验证集 Mel Loss 标记最佳检查点，训练结束后自动删除中间缓存目录；
   - 外部导入 `.pth` 时强制解析权重字典：拒绝 RVC v1（256 维）或损坏权重，自动识别并绑定真实采样率（`32k / 40k / 48k`）与对应 `hop_length`；
   - 自动用 `faiss-cpu` 训练索引（字节流序列化支持中文路径），推理启用 C++ `reconstruct_batch` 批量检索、平方反比加权、`protect=0.33` 清辅音保护与 5 阶 48Hz 高通滤波。
4. **顶配扒谱对齐、任意增减字排音与 ACE Studio 双向桥**
   - **扒谱与字音对齐（`transcribe_score.py`）**：`openvpi/SOME` 提取平滑离散音符 + `RMVPE` 提取 10ms 参考曲线；有 LRC 时按时间戳约束分句，无 LRC 时调用 `faster-whisper large-v3-turbo` 保留时间轴识词；通过 `openvpi/SOFA` 获取汉字音节精确时间边界 `word_spans` 并按时间重叠度映射到 `SOME` 音符（一字跨多音符自动标 `slur`）；Krumhansl-Schmuckler 算法识别全曲调式供前端默认开启 Scale Lock。
   - **任意增减字重排（`score_reflow.py`）**：等字数保留原 `slur` 位置；增字先将最长 `slur` 转为 `lyric` 再二分长音符（单音符下限 `>= 0.12s`）；减字合并相邻同音短音符或转为 `slur`；内置歌唱常用多音字词典并同步写入带调拼音，自动检测相邻字声调与旋律大跳冲突（倒字提示）。
   - **ACE Studio 双向桥（`midi_io.py`）**：导出含 UTF-8 汉字 Meta 事件的 `.mid` 时，同步在 `ace_bridge/` 目录输出按 `transpose_inst_semitones` 变调后的伴奏 WAV（支持一键打包下载）；从 ACE 导回 `.mid` 时自动反扣或归零已写入音符的 `transpose_vocal_semitones`，杜绝二次叠加移调。
5. **原唱混合保真 + `SoulX-Singer` 增量渲染（`svs_render.py`、`soulx_bridge.py`）**
   - 独立子进程加载外置 `SoulX-Singer`（`FP16` 实测峰值显存 `2.82 GB`），复用 `score_reflow` 多音字注音结果，合成完毕退出子进程 100% 释放显存后再批量加载 `RVC v2 (48k)`；
   - **混合保真策略**：全曲渲染时，未改词且未改音高的乐句直接切取 `lead_dry` 原唱片段送入 RVC 48k，仅对改词/改音高乐句走 `SoulX-Singer` 合成；
   - **缓存与轨道隔离**：单句试听（`phrase_ids` 非空）仅更新 `phrase_caches/` 下的 SHA1 缓存文件，绝不覆盖整首 `rendered_lead_vocal.wav`。
6. **棚级自动化混音与母带（`worker/pipelines/auto_mix.py`）**
   - 伴奏与和声轨通过 `pyrubberband` / `ffmpeg librubberband` 同步保共振峰无损移调；
   - 人声经过 `pedalboard` 效果链（90Hz 高通、齿音段衰减、260Hz 去浑浊、10kHz 空气感提亮、双级压缩、25ms 预延迟高切板式混响或自定义 IR 卷积混响）；
   - 同性别翻唱默认 `-5dB` 混回和声，跨性别（`abs(vocal_shift - inst_shift) >= 6`）默认静音原和声；母带总线经 `pyloudnorm` 标准化至 `-10.5 LUFS`（热歌）或 `-14.0 LUFS`（流媒体）并经 `-1.0 dBFS` 限制器防削波。

---

## 4. 十条工程防踩坑红线（最终执行准则）

1. **【显存与单卡队列红线】** `RTX 2060S (8GB)` 上任何时刻严禁两个深度学习模型同时驻留显存：不仅单个 Worker 内部每个阶段必须在 `finally` 中 `del + gc.collect() + torch.cuda.empty_cache()`，控制面 `app/server.py` 也必须实施**本地节点单并发 FIFO 任务队列**，严禁并发拉起两个 Worker 进程抢占显卡。
2. **【宁缺毋滥红线】** 生产环境严禁裸 `except` 静默吞错降级！核心模型未就绪、权重不匹配或子进程报错必须直接返回 `failed` 并透出真实 stderr 堆栈，严禁拿原声纯变调、STFT 假特征或机械 TTS 冒充成功结果。
3. **【音频流红线】** 前端一切音频试听严禁走 Base64 过桥，统一走本地 FastAPI 的 HTTP `Range` 文件流接口（严格支持 `206 Partial Content`，音频流接口须限制在合法数据目录内）。
4. **【MIDI 中文与移调闭环红线】** `.mid` 导出必须使用 UTF-8 字节透传杜绝 `mido` `latin-1` 报错，同步提供变调伴奏，且导回 `.mid` 时严禁产生 `transpose_vocal_semitones` 二次叠加移调。
5. **【RVC 预检与索引实效红线】** 导入外部 `.pth` 必须预检确认系 RVC v2（768 维）且绑定真实采样率；推理时必须校验并打印 FAISS 索引 `dim=768` 真实生效日志。
6. **【跨平台路径与进程树清理红线】** 路径一律使用 `pathlib.Path` + `PYTHONUTF8=1` 支持中文与空格路径；取消任务时必须按进程树终止（清理 `SoulX / SOME / SOFA` 孙进程），且已取消状态严禁被工作线程竞态回写为 `failed`。
7. **【朗读占比红线】** 训练歌唱模型时，`dataset_qc.py` 默认将朗读切片时长上限锁定在总训练时长的 `<= 20%`（仅允许手动开启开关解锁）。
8. **【防跑调默认态与状态同步红线】** 前端音高编辑器默认开启 Scale Lock 调内吸附（按住 `Alt` 临时微调半音）；智能定调与伴奏移调参数必须在 Step 2 / Step 3 / Step 4 全程保持单一数据源同步，严禁局部默认状态覆盖导致人声与伴奏移调不一致。
9. **【局部缓存与主唱轨隔离红线】** 单句重渲染必须基于 `(guide_ver, notes, model_id, transpose, params)` SHA1 命中缓存，且单句试听严禁覆盖整曲 `rendered_lead_vocal.wav`。
10. **【进程解耦与磁盘洁净红线】** `app/` 严禁直接 `import worker`，各自在 `pyproject.toml` 完整声明自身依赖；删除工程/数据集/模型在二次确认后同步物理清理磁盘目录，训练结束后自动清理中间特征切片。

---

## 5. 当前代码现状基线与缺陷清零台账

### 5.1 已验证通过的现状基线（实测事实）
- **本地闭环全链路已落地**：`FastAPI + SQLite WAL + 单卡 FIFO 队列 + WebSocket 自动重连 + HTTP 206`、React 四步工作台、LRC 搜词对轴、`SOME + SOFA + faster-whisper large-v3-turbo` 扒谱对齐、任意增减字排音、UTF-8 `.mid` + 变调伴奏打包桥、局部改词「原唱混合保真 + `SoulX-Singer` FP16（峰值 **`2.82 GB`**）」渲染、物理删盘与训练缓存自动清理均已落地，现有 **35 项自动化测试全部通过**（含 `test_phase1_fixes.py`、`test_phase2_features.py`、`test_phase3_ops.py` 回归套件）。
- **RVC v2 核心权重 100% 匹配**：经本地实测核对，`SynthesizerTrnMs768NSFsid` 与官方 `f0G48k.pth`（`560/560` 键）、`MultiPeriodDiscriminatorV2` 与 `f0D48k.pth`（`165/165` 键）、`RMVPEInference` 与 `rmvpe.pt`、`HubertModel` 与 12 层 `contentvec`（`0` 缺失键）全部精确匹配，并已补齐 `32k / 40k / 48k` 外部 `.pth` 强校验与真实 `hop_length` 推导。

### 5.2 代码缺陷台账（已全部清零）

| 编号 | 级别 | 状态 | 缺陷位置 | 定稿修复落地情况 |
| :--- | :---: | :---: | :--- | :--- |
| **B-01** | **P0** | ✅ 已修复 | `web/src/pages/Workbench.tsx` | Step 4 伴奏移调与 `score.transpose_inst_semitones` / `project.mix_params` 全程双向同步，移除孤立默认值覆盖。 |
| **B-02** | **P0** | ✅ 已修复 | `worker/pipelines/svs_render.py`；`app/server.py` | 局部 `phrase_ids` 试听且未齐备全曲缓存时仅更新 `phrase_caches/` 与 `score`，不再覆盖 `rendered_lead_vocal.wav`。 |
| **B-03** | **P0** | ✅ 已修复 | `app/server.py`；`app/services/midi_io.py` | 导出 `.mid` 写入 `VCA_BAKED_TRANSPOSE` 标记并支持 `.mid + 变调伴奏` `.zip` 打包；导回保证零二次移调。 |
| **B-04** | **P0** | ✅ 已修复 | `rvc_core/{infer,features,f0_rmvpe}.py`；`soulx_bridge.py`；`svs_render.py` | 移除全部生产环境静默回退（仅 `VCA_ALLOW_TEST_FALLBACK=1` 允许单测桩），透传子进程 stderr 并立即判 `failed`。 |
| **B-05** | **P0** | ✅ 已修复 | `app/server.py`；`app/dispatchers/local_runner.py` | 实装本地单并发 FIFO 任务队列、取消状态竞态守卫，并在 Windows 下通过 `taskkill /T /F` 终止整棵进程树。 |
| **B-06** | **P1** | ✅ 已修复 | `worker/pipelines/svs_render.py`；`score_reflow.py`；`Workbench.tsx` | 未改词且未改音高乐句直接切取原唱 `lead_dry`（15ms 余弦淡化）送入 RVC 48k 移调；仅改词/改音高句走 `SoulX-Singer`。 |
| **B-07** | **P1** | ✅ 已修复 | `worker/pipelines/transcribe_score.py`；`scripts/setup_some_sofa.ps1` | 新增 `setup_some_sofa.ps1` 外置部署至 `D:\VCA_External\`；实现真实 `align_word_spans_to_notes` 映射；ASR 升级为带时间轴的 `faster-whisper large-v3-turbo`。 |
| **B-08** | **P1** | ✅ 已修复 | `app/services/score_reflow.py`；`worker/pipelines/soulx_bridge.py` | 同步歌唱多音字词典并写入音符级 `pinyin` / `tone`，由 `soulx_bridge` 优先消费保证界面与演唱读音一致。 |
| **B-09** | **P1** | ✅ 已修复 | `app/server.py`；`rvc_core/{infer,synthesizer}.py` | `/api/models/import_files` 强校验 RVC v2 (768 维) 与 `f0=1` 并自动提取真实 `sr`；支持 `32k/40k/48k` 真实 `hop_length`。 |
| **B-10** | **P1** | ✅ 已修复 | `app/config.py`；`app/server.py`；`rvc_core/trainer.py`；前端删除确认 | Windows 默认收口至 `D:\VCA_External\`；删除工程/数据集/模型配二次确认并物理清理目录；训练完自动删中间目录并精简 `jobs.result_json`。 |
| **B-11** | **P2** | ✅ 已修复 | `setup_win_2060s.ps1`；`app/pyproject.toml`；`app/main.py`；`trainer.py` | 补齐 `pywebview`、`soundfile`、`silero-vad`；`--desktop` 改为轮询 `/api/health` 启动；修复 AMP `scaler.step`/`scheduler.step` 顺序。 |
| **B-12** | **P2** | ✅ 已修复 | `Workbench.tsx`；`v2.ts`；`App.tsx`；`app/server.py` | 补齐音高编辑 600ms 防抖保存、WS 指数退避自动重连、抽屉历史任务日志切换、`/api/audio/stream` 白名单根目录校验与 `phrase_orig` 真 `206 Range`。 |

---

## 6. 分阶段落地执行清单（Roadmap Checklist）

### Phase 1：存储迁 D 盘 + 宁缺毋滥报错 + 核心必现 Bug 清零
- [x] **1.1** 修改 `app/config.py` 将 Windows 默认数据与底模缓存目录统一收口至 `D:\VCA_External\{vca_data,models_cache}`；完成存量底模合并迁移与 C 盘残留清理。
- [x] **1.2** 清除 `infer.py`、`features.py`、`f0_rmvpe.py`、`soulx_bridge.py`、`svs_render.py` 中的生产静默回退，补齐子进程 stderr 透传与外部 `.pth` 导入结构/采样率强校验（覆盖 **B-04, B-09**）。
- [x] **1.3** 修复 Step 3/4 伴奏移调同步、单句试听覆盖全曲主唱轨、ACE `.mid` 变调伴奏同步导出与导回二次移调问题（覆盖 **B-01, B-02, B-03**），补充对应回归单测。

### Phase 2：顶配扒谱对齐（`SOME + SOFA + Whisper Turbo`）+ 局部改词混合保真
- [x] **2.1** 编写 `scripts/setup_some_sofa.ps1` 将 `openvpi/SOME`、`openvpi/SOFA` 及权重外置部署至 `D:\VCA_External\`，重写 `transcribe_score.py` 打通真实 `SOFA word_spans -> SOME notes` 对齐映射，并将中文无词 ASR 升级至保留时间轴的 `faster-whisper large-v3-turbo`（覆盖 **B-07**）。
- [x] **2.2** 在 `svs_render.py` 中实现「未改句切 `lead_dry` 原唱干声过 RVC 48k + 改词句走 `SoulX-Singer`」混合高保真渲染，打通 `score_reflow` 与 `soulx_bridge` 多音字词典，并在 `.venv` 补齐真实 `silero-vad`（覆盖 **B-06, B-08, B-11**）。

### Phase 3：单卡任务队列、真删磁盘二次确认与体验收尾
- [x] **3.1** 在 `app/server.py` 实装本地节点单并发 FIFO 任务队列，修复取消任务状态竞态并在 Windows 下实现进程树级终止（覆盖 **B-05**）。
- [x] **3.2** 实现删除工程 / 数据集 / 模型物理清理磁盘目录 + 前端二次确认弹窗（预留名称输入确认），训练完成后自动清理 `0_gt_wavs / 2a_f0 / 3_feature768` 中间切片并精简 `jobs.result_json`（覆盖 **B-10**）。
- [x] **3.3** 补齐 `setup_win_2060s.ps1`（`pywebview` / `silero-vad`）、`app/pyproject.toml`（`soundfile`）、`app/main.py` 健康轮询启动、前端音高防抖保存、WS 自动重连、历史任务日志点选查看、音频流目录边界校验及 `README.md` 第三方协议透明说明（覆盖 **B-11, B-12**）。

### Phase 4（远期冻结预留，当前开发阶段不做）
- [ ] 云端节点（AutoDL SSH / Google Colab Drive）目录级打包传输协议重构与真机联调（目前在前端与文档标注为实验性预留）。
