# VCA-Studio V3 / V3.1 架构规格、接口契约与 8 GB 实机验收手册

> **适用版本**：VCA-Studio V3.1（`main` 分支，已通过 PR #1 合并 V3 + V3.1 音质专项与一键启动入口）  
> **硬件基准**：Windows 单卡 `8 GB` VRAM（`NVIDIA GeForce RTX 2060 SUPER`）本地离线闭环；向下 100% 兼容 V2 工程、模型库与改词工作台。  
> **配套文档**：[README.md](../README.md) · [SOULX_SINGER_INTEGRATION.md](./SOULX_SINGER_INTEGRATION.md) · [VCA_V2_PLAN.md](./VCA_V2_PLAN.md)

---

## 1. 核心架构红线与进程边界

1. **控制面 / 执行面严格隔离（Red Line #10）**：
   - `app/` 内**严禁**出现 `import worker` 或 `from worker`（由 `tests/test_p0_control_plane.py` 自动化门禁守卫）。
   - 所有重算力阶段统一经 `ComputeDispatcher.submit(job_spec, progress_cb=...)` 投递至独立子进程 `python -m worker.cli run --job job.json`，子进程退出后由操作系统 100% 回收 VRAM。
2. **全进程统一单卡显存互斥锁**：
   - `app/dispatchers/local_runner.py` 通过进程级条件变量 `_LOCAL_EXEC_COND` 串行化所有本机 Worker 子进程。
   - 无论任务来自 **V2 工作台/训练（`_run_job_async`）**、**V3 自动翻唱队列（`V3CoverOrchestrator`）** 还是 **V3 精修台手动单句重唱（`POST /api/v3/covers/{cover_id}/resing_phrase`）**，本机单卡同一时刻最多仅运行 **1 个**重算力进程；排队等待期间支持即时取消且不抢占显存。
3. **只读母带 A 保护与纯增量兼容**：
   - 直接换声产物 `direct_vocal_a.wav` 作为 `v1` 永久只读保留；局部精修只产出候选片段 `B`（V3.1 按 `take_id` 独立留档并绑定内容摘要），最终导出永远写入新的版本化 WAV（`export_v2.wav`、`export_v3.wav`…），随时可回退至 `v1`。
   - V3 在原有 V2 SQLite 数据库中增量新增 3 张核心表（`v3_covers`、`v3_model_presets`、`v3_stem_mappings`），V3.1 Q10 再增量新增 3 张本地精修曲库表（`v3_song_library`、`v3_song_library_versions`、`v3_song_voice_runs`）；所有 V3/V3.1 音频产物写入 `projects/<id>/v3/`，绝不篡改旧 V2 工程的 `stems/` 或 `score.json`。

---

## 2. V3 五阶段持久化队列与状态机

每首翻唱任务仅占一条 `v3_covers` 记录，由 `V3CoverOrchestrator` 按持久化 FIFO 顺序串行推进：

| 阶段 | 内部标识 | 执行内容 | 失败 / 异常策略 |
| :--- | :--- | :--- | :--- |
| **1. 素材准备** | `prepare` | 自动判定干声或整曲；干声跳过分离，整曲执行三段串行分离（BS-Roformer → Karaoke → DeReverb） | 音轨标签歧义时抛出可恢复 `StemSelectionError`，状态置为 `needs_track_selection`，手工选轨后从中断处恢复 |
| **2. 基础换声** | `base_convert` | 调用 `RVC v2 (48k)` 对 `lead_dry` 全曲直换，产出只读 `direct_vocal_a.wav` | 写盘完成即置 `ready_a` 允许抢先试听；后续精修失败不影响 A 版交付 |
| **3. 逐句检查** | `phrase_check` | 提取 RMVPE 10ms F0 与乐句切分，运行 `v3_diagnose` 定位问题乐句 | 若关闭 `auto_refine` 则跳过阶段 3/4 直达阶段 5 |
| **4. 局部修复** | `local_refine` | 仅对标红乐句执行 `v3_local_refine`（单句至多 1 个候选 B + 质检门控） | 缺失 `SoulX-Singer` 时平滑降级为 `completed_direct_only` 并保留 A 版 |
| **5. 结果整理** | `finalize` | 写入 `v1` 导出版本与波形峰值缓存；有待审候选时置为 `needs_review` | 导出与历史回退均不触发重新推理 |

### 关键可靠性机制
- **幂等提交**：支持客户端传 `client_request_id` 防止双击或大文件导入期间重复入队。
- **独立结果文件与退出码校验**：`LocalSubprocessDispatcher` 每次执行生成唯一 `job_<tag>.json` / `result_<tag>.json`，严格校验 `job_id` 与子进程退出码 `rc == 0`，杜绝重试复用工作目录时误读旧成功结果。
- **取消护栏与进程终止**：`cancel_cover()` 立即标记取消、终止在途子进程并拒绝一切迟到状态回写。
- **重启续跑**：服务启动时扫描未终态记录，按磁盘产物的存在性与非空校验跳过已完成阶段，从中断阶段续跑。

---

## 3. 乐句诊断与 SoulX F0 局部精修

### 3.1 五类可解释诊断标签与误报护栏（`worker/pipelines/phrase_diagnostics.py`）
- **`harmony_bleed`（和声串音残留）**：基于**主唱轨 `lead_dry` 内部实测串音**判定，综合 40ms 滑窗 `±8ms` 滞后容忍互相关（`bleed_corr >= 0.22`）与非主唱谐波频段异频泄漏比（`spec_bleed_ratio >= 0.14`）。**完全分离的干净主唱即使伴唱轨响度很高也不会误报。**
- **`octave_jump`（跳八度 / 音高断裂）**：相邻浊音帧跳变 `>= 10.5` 半音且排除自然颤音（3.5–9.5 Hz 周期波动）与快唱误报。
- **`rvc_mumble`（换声后吞字/发糊）**：原声清晰但直出 A 高频辅音比或有效发声占比显著衰减，优先建议仅调参重跑该句 RVC（`rvc_retry`）。
- **`source_mumble`（原干声含糊）**：原干声低频浑浊且辅音清晰度低、但 F0 旋律可信，建议 `resing_f0`。
- **`inter_phrase_noise`（句缘残响/底噪）**：仅在非气声起音（`soft_onset`）保护下建议温和局部清理（`clean_local`）。
- **零伪相似度打分**：未提供目标歌手真实参考清唱样本时，绝不输出任何无根据的音色相似度评分。

### 3.2 SoulX-Singer F0 旋律控制与单次转调记账（`worker/pipelines/soulx_bridge.py`）
- 读取 SoulX 模型 `config.yaml` 的采样率与帧移，通过 `resample_f0_to_timeline` 仅在浊音区间内按对数 Hz 线性插值并严格对齐帧数，清音置 `0.0`。
- 支持原词原音高强制局部重唱（`phrase_actions` 与 `dirty` 解耦）；缓存键绑定源音频、`.pth`、`.index`、音区、预设、歌词与 F0 摘要。
- **单次转调记账**：将音区偏置 `o` 与目标移调 `k` 合并，SoulX 侧执行 `k + o`、RVC 侧反向补偿 `-o`，避免两次移调叠损。

---

## 4. V3 REST & WebSocket API 契约（`app/v3_routes.py`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `POST /api/v3/covers/upload` | 上传本地音频并自动识别干声/整曲类型 |
| `POST /api/v3/covers/detect_input` | 对给定本地路径执行干声/整曲快速判定 |
| `POST /api/v3/covers` | 创建并入队翻唱任务（支持 `client_request_id` 幂等、自动/指定干声或整曲、`auto_refine`、高级预设） |
| `GET /api/v3/covers` / `GET /api/v3/covers/{cover_id}` | 查询翻唱任务列表与单任务完整状态、阶段进度、诊断列表、候选与导出版本 |
| `POST /api/v3/covers/{cover_id}/cancel` | 取消指定任务（停止在途子进程，不影响队列其他歌曲） |
| `POST /api/v3/covers/{cover_id}/retry` | 从中断阶段重试任务 |
| `POST /api/v3/covers/{cover_id}/select_tracks` | 提交手工分轨映射（可选保存为该模型默认映射）并自动恢复排队 |
| `POST /api/v3/covers/{cover_id}/decisions` | 采纳某乐句版本 `A` 或 `B`（纯配置更新，不触发重新推理） |
| `POST /api/v3/covers/{cover_id}/undo` | 撤销最近一次 A/B 乐句选择 |
| `POST /api/v3/covers/{cover_id}/resing_phrase` | 精修台对任意乐句按指定动作（`resing_f0` / `resing_midi` / `rvc_retry` / `clean_local`）手动生成候选 B |
| `POST /api/v3/covers/{cover_id}/export` | 按当前 A/B 决策无损交叉淡化拼接导出新版本 WAV，或传入 `rollback_version` 回退历史版本 |
| `GET /api/v3/covers/{cover_id}/download` | 下载当前或指定版本的导出 WAV 文件 |
| `GET /api/v3/covers/{cover_id}/audio/{slot}` | HTTP Range 流式播放指定槽位音频（`direct_a` / `active_export` / `lead_dry` / 候选句） |
| `GET /api/v3/covers/{cover_id}/peaks` | 获取主唱轨峰值波形数组供 WaveSurfer 快速渲染 |
| `GET / PUT /api/v3/models/{model_id}/preset` | 读取或保存按歌手模型记忆的推理参数预设 |
| `POST /api/v3/separation_models?model_id=all` | 资源面板显式安装。带请求头 `X-VCA-Install: 1`，支持 `all` 或单项资源 ID。可选 `source=auto / cn / direct` 和 `threads=1..8`（默认 4）。严格离线或已有下载时返回 409 |
| `GET /api/v3/separation_models` | 查询当前下载状态、文件序号、总数、文件名、已下载和总字节、实际来源、分片并发数、复用字节数、速度与当前文件预计剩余秒数。任务状态为 `idle`、`running`、`paused`、`done` 或 `failed` |
| `POST /api/v3/separation_models/pause` | 同样要求本机请求与安装确认头。异步停止，等状态为 `paused` 后重新发起安装即可继续 |
| `GET /api/v3/offline_status` | 零联网检查三层离线资源就绪度、缺失文件明细与开源许可声明 |
| `PUT /api/v3/offline_mode?enabled=true\|false` | 切换全局离线模式（与 `/api/settings` 同步） |
| `WS /ws/v3/covers` | 实时推送所有 V3 翻唱任务的阶段进度与状态变更 |

---

## 5. 三层离线能力矩阵与离线包导入

离线体检根据 Worker 所需的文件和依赖配置判断资源是否就绪。实际推理效果需用本机权重验证。

| 层级 | 必需文件（相对 `models_cache`） | 备选 / 说明 |
| :--- | :--- | :--- |
| **`direct_rvc`（干声直换）** | `rmvpe/rmvpe.pt`<br/>`hubert/contentvec/config.json`<br/>`hubert/contentvec/pytorch_model.bin` | 权重也支持 `hubert/contentvec/model.safetensors` |
| **`full_song_separation`（整曲分离）** | `audio_separator/model_bs_roformer_ep_317_sdr_12.9755.ckpt`<br/>`audio_separator/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`<br/>`audio_separator/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | 阶段 1 备选 `mel_band_roformer_kim_ft_unwa.ckpt`；阶段 3 备选 `UVR-DeEcho-DeReverb.pth`（与 `separate.py` 完全一致） |
| **`auto_refine`（自动精修）** | `SoulX-Singer/cli/inference.py` + `phone_set.json` + `example/audio/zh_prompt.{mp3,wav}` + `zh_prompt.json`<br/>`soulx_singer/model.pt` + `config.yaml` | 可选：`whisper/`（`model.bin` + `config.json`）、`some/*.ckpt`（**CC BY-NC-SA 4.0 非商业**）、`sofa/*.ckpt` |

整曲分离安装器使用固定的下载地址和 [audio-separator 发布的 SHA-256 清单](https://github.com/nomadkaraoke/python-audio-separator/blob/main/audio_separator/model-checksums.json)。只写入通过校验的文件，保留已有资源。下载失败可重试，已完成的文件会复用。切至严格离线后，安装器在下一次读取检查时停止，不继续请求后续文件。

- `auto` 与 `cn` 包含第三方 HF-Mirror 和 GH-Proxy，`direct` 只请求 GitHub 源站及其重定向。目录与配置体积小，按顺序下载。大模型在 `auto` 且线程数大于 1 时并发试读 64 KiB，优先选择最先返回完整有效分片的源。`cn` 先试国内镜像，失败再试源站。
- 大模型用 4 MiB 分片，校验 HTTP 206 范围与总长度。网络中断时按分片已有字节重试一次，失败换源。忽略 Range 并返回 200 的服务器使用完整单流下载，不拼接旧分片。
- 可续传数据保存在 `audio_separator/.vca-parts-<SHA256>-<文件大小>-<分片大小>/`，独立于线程数和下载源。重新点击安装时读回断点，合并阶段需额外预留一个模型文件的磁盘空间。校验失败会丢弃损坏分片，成功后原子发布并清理该文件的断点。

本地包还需要 `audio_separator/download_checks.json` 和与权重对应的配置文件。默认三组配置如下。

| 资源 ID | 配置文件 |
| --- | --- |
| `bs_roformer_main` | `model_bs_roformer_ep_317_sdr_12.9755.yaml` |
| `mel_roformer_karaoke` | `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml` |
| `mel_roformer_dereverb` | `dereverb_mel_band_roformer_anvuew.yaml` |

备用 Kim 模型需要 `config_mel_band_roformer_kim_ft_unwa.yaml`。备用 UVR 去混响模型需要 `vr_model_data.json` 和 `mdx_model_data.json`。

```bash
# 零联网体检
python scripts/import_offline_bundle.py --check --cache-dir D:\VCA_External\models_cache

# 安全导入本地 ZIP 或目录离线包（内置防 zip-slip 路径穿越检查）
python scripts/import_offline_bundle.py --bundle vca_offline_pack.zip --cache-dir D:\VCA_External\models_cache
```

---

## 6. Windows 8 GB 实机与听测验收清单（M1-03 / M4-02）

> **边界声明**：以下自动化测试均在无 GPU 环境完成模拟/集成回归，**不能替代** Windows `RTX 2060 SUPER 8 GB` 真实模型实机验收。

1. **自动化回归基线（已通过）**：
   - `pytest -q tests/`：**143 passed, 0 failed, 1 skipped**（含真实 `LocalSubprocessDispatcher` 端到端集成测试、V2 旧库迁移测试、并发显存互斥测试、离线护栏测试、干净主唱零误报测试及 V3.1 Q01–Q12 回归与离线门禁）
   - `npm --prefix web run build`（TypeScript + Vite 生产构建 0 error）与 `1183×820` 桌面端视口浏览器烟雾校验
   - **一键启动入口**：Windows 可直接双击根目录 `start_vca_studio.bat`（macOS/Linux 运行 `./start_vca_studio.sh`），自动校验 `.venv`、防重复拉起、构建缺失或过期的 `web/dist` 并在 `/api/health` 就绪后打开界面
2. **M1-03 三路 / 四路等响盲听（待 Windows 实机执行）**：
   - 准备 3 类真实样本（清晰慢歌 / 和声混响较重 / 快嘴或粤语难句，各 20～30s），可选附加 `--ace-ref`（ACE 精修 + RVC 成品参考，启用严格四路完整性与时长校验），运行：
     ```powershell
     .\.venv\Scripts\python.exe scripts\eval_m1_three_way.py `
       --vocal path\to\lead_dry_25s.wav `
       --rvc-ckpt D:\VCA_External\vca_data\models\<id>\model.pth `
       --rvc-index D:\VCA_External\vca_data\models\<id>\added.index `
       --lyrics path\to\lyrics.txt `
       --ace-ref path\to\ace_rvc_ref_25s.wav `
       --out-dir D:\VCA_External\eval_m1\clip_01 `
       --label clip_01
     ```
   - 正式模式默认严格校验四路链路（A 原干声→RVC、B SoulX Melody→RVC、C SoulX Score→RVC、D ACE 参考），禁止测试降级后端冒充正式推理；默认随机打乱盲听顺序（传 `--seed <int>` 可复现）；写盘回读必须同时满足 **`-16.0 ± 0.5 LUFS`** 与 **峰值 `≤ -1.0 dBFS`**，并在 `eval_summary.json` / `listening_report.md` 真实记录推理后端、设备精度与峰值显存（任一项失败即返回非零退出码）。
3. **M4-02 8 GB 整曲与断网实机验收（待 Windows 实机执行）**：
   - 使用旧 V2 工程**副本**在物理断网下启动，确认旧工程/歌手模型可正常读取且零隐式外网请求。
   - 连续排队 3 首歌曲（取消第 2 首），记录三段分离、RVC 48k、SoulX F0 局部精修的**峰值显存（目标 `<= 7.5 GB`）**、**单位分钟耗时**、**磁盘增量**、**人工听审耗时**与**误报/漏报统计**。

---

## 7. V3.1 音质专项增量架构（Q01–Q11）与 Q12 实机放行手册

> **合入与验收状态**：V3.1 增量代码（Q01–Q11 与 Q12 离线门禁/评测工具）及一键启动脚本已由仓库负责人通过 PR #1 合并至 `main`；Windows `RTX 2060 SUPER 8 GB` 实机显存双口径与 24 组留出盲听（Q12）仍待实机执行，期间 Q10 曲库、Q11 限定区间改词与自动精修均可独立开关降级。

### 7.1 Q01–Q11 增量能力与接口一览

| 任务 | 核心增量与落盘位置 | 关键接口 / 开关 |
| :--- | :--- | :--- |
| **Q01 逐句诊断追踪** | `vca_trace.py` 默认关闭的检查点追踪（`lead_raw` / `lead_dry` / `direct_a` / `guide_pre_rvc` / `post_rvc_b` / `export_readback`）与首错阶段定位 `localize_first_fault` | `GET / PUT /api/v3/diagnostics_trace`、`POST /api/v3/covers/{cover_id}/trace/playback` |
| **Q02 take_id 版本绑定** | 候选内容摘要、区间、歌词/乐谱快照按 `take_id` 独立留档；`decisions` / `undo` 与 `projects.score_json` 同 SQLite 事务提交，409 冲突零副作用 | `GET /api/v3/covers/{cover_id}/audio/{slot}`（`slot=candidate` + `phrase_id` & `take_id`） |
| **Q03 统一候选质检** | `vca_candidate.py` `evaluate_candidate` 统一自动/手动/试听/采用/导出门禁，导唱预检提前终止、单句失败隔离，冻结 50ms / 连续 6 帧或 60% 失声基线 | 复用 `resing_phrase` / `decisions` / `export`（统一返回结构化错误码与中文恢复动作） |
| **Q04 歌词音素安全** | `score_reflow.py` 改词容量预检（防截字/越句）、未知语种/音素护栏、非确认歌词降级保护 | `POST /api/v3/covers/{cover_id}/lyrics_preflight` |
| **Q05 音高复核与唱腔保护** | 统一绝对时间与单次移调记录，独立可离线 F0 复核器，保护颤音/滑音/换气/有意八度跳进，零检索保持零，RVC 重试需改善证据 | `worker/pipelines/phrase_diagnostics.py` / `rvc_core/` |
| **Q06 去混响损伤与按句换源** | `separate.py` / `phrase_diagnostics.py` 延迟与电平对齐后比较 `lead_raw` 与 `lead_dry`，仅问题句备选换源且绝不用全曲混音替代，换源缓存键独立 | `worker/pipelines/separate.py` / `auto_refine.py` |
| **Q07 决策表串行路由** | `plan_phrase_repair_route` 串行回退、跨重启自动尝试上限（单句 ≤2 / 全曲 ≤6）、结构化 `attempt_history`、`.cancelled` 短路与 OOM `release_vram()` | `worker/pipelines/auto_refine.py` / `v3_cover_orchestrator.py` |
| **Q08 异音检测与真峰值回读** | `detect_audio_artifacts` 拆分源削波/模型尖刺/接缝爆音/持续窄带啸叫（仅标注不自动陷波）/监听回授；`measure_true_peak_dbtp` 优先 `ffmpeg ebur128` 次选 4× SciPy ITU-R BS.1770（无表计标 `未验证`） | `POST /api/v3/covers/{cover_id}/export`（`export_mode`: `vocal_pcm` \| `master_mix`） |
| **Q09 精修台四分类与回退** | `classify_cover_phrases` 按 `待补词 / 待试听 / 保留 A / 已采用` 归类；精修台默认仅显示需判断句、展示拒收原因、仅试听等响开关、B→A 全场景回退与 409 自动刷新 | `GET /api/v3/covers/{cover_id}`（含 `review_buckets`、`phrase_review_meta`、`active_export_version`） |
| **Q10 本地精修曲库（独立开关）** | 增量 SQLite 表 `v3_song_library` / `v3_song_library_versions` / `v3_song_voice_runs`；换音色复用干轨与人工校对跳过分离与识词，独立存储目标音色输出，支持文件变更/缺失检测、重定位与回退 | `GET / PUT /api/v3/library/enabled`、`GET / POST /api/v3/library`、`POST /api/v3/library/from_cover/{cover_id}`、`GET / PUT / DELETE /api/v3/library/{song_id}`、`POST /api/v3/library/{song_id}/relocate`、`POST /api/v3/library/{song_id}/rollback`、`POST /api/v3/library/{song_id}/create_cover` |
| **Q11 限定区间改词（独立开关）** | `plan_bounded_lyric_edit` 与 `reflow_bounded_phrase_selection` 支持单句内选区与显式含淡化边界；`v3_audio_splice.py` 保留原 PCM 位深（16/24/32/float）与双声道并校验区间外逐采样一致 | `GET / PUT /api/v3/bounded_edit/enabled`、`lyrics_preflight` / `resing_phrase`（`edit_start` / `edit_end`） |

### 7.2 Q12 Windows RTX 2060 SUPER 8 GB 实机验收与放行步骤

1. **前置核验（Windows 根目录 PowerShell）**：
   ```powershell
   git status --short --branch
   git merge-base --is-ancestor 3f7f2123a6c33db14e1b2b88e670f964a5a13e39 HEAD
   .\.venv\Scripts\python.exe -m pytest -q tests/
   npm --prefix web run build
   ```
2. **第一轮故障复现（3 段 20–30s 本地已授权素材）**：覆盖清晰慢歌、和声混响、快嘴滑音（含原发「A 正常、B 异常」片段），开启 `--trace-diagnostics` 运行 `scripts/eval_m1_three_way.py`，同时在桌面端分别执行「关闭精修」与「开启精修」。
3. **第二轮 24 组留出盲听（6 类 × 2 段 × 2 音色）**：
   - 将 `out_dir/blind/` 目录（仅含匿名 WAV 与 `*_blind_sheet.csv` / `*_blind_sheet.md`，已自动隐藏方法、模型、后端与绝对路径）交给盲听者，先听写再核对确认文本。
   - 核对显存双口径：**进程分配峰值**与**整卡已用峰值**（目标整卡 ≤ `7680 MiB`）、冷/热启动耗时、每分钟音频耗时与磁盘开销。
   - 使用 `aggregate_q12_release_gate(...)` 汇总匿名原始记录、有效分母、失败清单与场景放行矩阵：安全项（改写 A / 采用坏 B / 导出错版本 / 未确认歌词自动重唱）必须全为 `0`；某场景仅在留出组有有效对照且改善多于退化、无新增严重失声或错词、复核耗时未升时才允许放开推荐。
4. **独立回滚方案**：
   - **运行时秒级降级**：通过 `PUT /api/v3/library/enabled?enabled=false` 与 `PUT /api/v3/bounded_edit/enabled?enabled=false` 关闭 Q10/Q11，或界面关闭「自动精修」仅交付只读直出 A。
   - **代码级按任务回退**：V3.1 在 `feat/v3.1-quality` 上按 Q01–Q11 单任务独立提交（合并至 `main` 后仍保留完整单任务提交历史），可用 `git revert <commit>` 精确回退任一任务而保留其余改动。

