# SoulX-Singer 外置部署与对接指南

> **适用范围**：VCA-Studio V3 / V3.1 原词局部精修（`control="melody"` F0 旋律模式）、限定区间改词（Q11） & V2 改词歌声合成（`control="score"` MIDI 乐谱模式）  
> **实现模块**：[worker/pipelines/soulx_bridge.py](../worker/pipelines/soulx_bridge.py)、[worker/pipelines/svs_render.py](../worker/pipelines/svs_render.py)、[worker/pipelines/auto_refine.py](../worker/pipelines/auto_refine.py)  
> **一键部署脚本（Windows）**：[scripts/setup_soulx_singer.ps1](../scripts/setup_soulx_singer.ps1)

---

## 1. 为什么采用「外置目录 + 旁路隔离依赖」架构

1. **避免污染 Git 仓库与 C 盘空间**：`Soul-AILab/SoulX-Singer` 上游仓库及权重（`model.pt` 约 `2.68 GB`）统一外置存放（Windows 默认 `D:\VCA_External\`），既不塞进 Git，也不占用通常紧张的 C 盘系统分区。
2. **隔离老版本 `transformers` 冲突**：`SoulX-Singer` 的 `LlamaNARDecoderLayer` 依赖 `transformers==4.41.2`（`LlamaAttention.forward` 三元组返回值与参数签名），而 VCA-Studio 主环境（RVC ContentVec / faster-whisper 等）需要 `transformers>=4.44,<5.0`。通过独立的旁路包目录 `soulx_pkgs`（推理子进程置顶 `PYTHONPATH`），与主 `.venv` 零冲突共存，且**无需重复安装 2.5GB+ 的 PyTorch CUDA**。
3. **环境变量灵活重定向与分级失败契约**：换机或自定义外置盘符时，通过环境变量 `VCA_SOULX_REPO`、`VCA_SOULX_MODEL_DIR`、`VCA_SOULX_PKGS` 指向任意持久化磁盘目录即可；遵循「宁缺毋滥、绝不静默降级低质 TTS」原则：
   - **V3 自动翻唱队列**：当本地缺失 SoulX 时，基础直接换声 **A** 正常完成，精修阶段清晰标记 `completed_direct_only` 并向用户说明缺失项（可通过 `scripts/import_offline_bundle.py --check` 逐项核对 `inference.py / phone_set.json / zh_prompt / model.pt / config.yaml`）。
   - **V2 改词合成 / V3 手动重唱**：直接返回明确错误信息与堆栈，绝不回退机械合成器。
4. **子进程显存彻底隔离（红线 #1）**：每次渲染任务仅启动一次隔离推理子进程加载 `model.pt`（FP16 实测峰值显存 **`2.82 GB`**），全部目标句合成完毕退出子进程，由操作系统 100% 回收 VRAM 后再加载 `RVC v2 (48k)`；同时受 `LocalSubprocessDispatcher` 全局本机单卡互斥锁保护。

---

## 2. 目录结构与环境变量契约

### 2.1 自动探测路径（Windows 默认外置结构）
```text
D:\VCA_External\
├─ SoulX-Singer\                       # 上游官方代码仓 (git clone --depth 1)
│  ├─ cli\inference.py
│  ├─ soulxsinger\utils\phoneme\phone_set.json
│  └─ example\audio\zh_prompt.mp3 & zh_prompt.json
├─ models_cache\soulx_singer\          # 官方推理权重与配置
│  ├─ config.yaml
│  └─ model.pt                         # ~2.68 GB (SVS 主权重)
└─ soulx_pkgs\                         # 旁路隔离 Python 包目录
   ├─ transformers\                    # 4.41.2
   ├─ tokenizers\                      # 0.19.1
   ├─ omegaconf\                       # 2.4.0 (+ antlr4-python3-runtime==4.9.3)
   ├─ accelerate\
   ├─ einops\
   ├─ rotary_embedding_torch\
   └─ beartype\
```

### 2.2 环境变量优先级（`resolve_soulx_paths`）

| 环境变量 | 作用 | 自动探测顺序（未设置环境变量时） |
| :--- | :--- | :--- |
| `VCA_SOULX_REPO` | 上游仓库目录 | `VCA_SOULX_REPO` → `<models_cache_dir>/SoulX-Singer` → `D:\VCA_External\SoulX-Singer` |
| `VCA_SOULX_MODEL_DIR` | `model.pt` 与 `config.yaml` 目录 | `VCA_SOULX_MODEL_DIR` → `<models_cache_dir>/soulx_singer` → `D:\VCA_External\models_cache\soulx_singer` → `<repo_dir>/pretrained_models/SoulX-Singer` |
| `VCA_SOULX_PKGS` | 旁路隔离依赖目录（可选） | `VCA_SOULX_PKGS` → `D:\VCA_External\soulx_pkgs` → `<models_cache_dir>/soulx_pkgs` |
| `VCA_DISABLE_SOULX` | 设为 `1` 时强制禁用 SoulX | 单元测试隔离使用，生产环境请勿设置 |

---

## 3. 完整依赖清单（防漏装核对）

`SoulX-Singer` 推理子进程复用主环境 `.venv` 的基础 CUDA/音频库，同时依赖 `soulx_pkgs` 中的旁路隔离包：

- **由主 `.venv` 提供**（已随 `setup_win_2060s.ps1` / `worker/pyproject.toml` 安装）：
  - `torch`（CUDA 12.1 `2.5.1+cu121`）、`torchaudio`
  - `numpy`、`scipy`、`soundfile`、`librosa`、`pypinyin`、`tqdm`
- **放入旁路 `soulx_pkgs`（使用 `--no-deps` 安装，避免覆盖主 `.venv`）**：
  - `transformers==4.41.2`
  - `tokenizers==0.19.1`（`transformers 4.41.2` 硬性检查 `>=0.19,<0.20`）
  - `omegaconf` + `antlr4-python3-runtime==4.9.3`
  - `accelerate`
  - `einops` + `rotary-embedding-torch` + `beartype`（显式补齐，避免主环境缺失导致新机报错）

> 注意：**不需要**安装 `SoulX-Singer/requirements.txt` 中的 `nemo_toolkit`、`funasr`、`sageattention`、`gradio`、`g2pM`、`ToJyutping`、`torch==2.2.0` 等重型/冲突包；音素转换由 `soulx_bridge.py` 基于主环境的 `pypinyin` + `phone_set.json` 完成。

---

## 4. 部署方式

### 方式 A：Windows 一键自动部署（推荐）
在项目根目录 PowerShell 中运行：
```powershell
.\scripts\setup_soulx_singer.ps1
# 如需自定义目录：
# .\scripts\setup_soulx_singer.ps1 -ExternalRoot "E:\AI_Models\VCA_External"
```
脚本将自动完成：浅克隆仓库 → 安装全部旁路隔离包 → 通过 `hf-mirror.com` 断点续传下载 `config.yaml` 与 `model.pt` → 运行 `SoulXSinger` 初始化冒烟验证。

### 方式 B：Linux / Google Colab / AutoDL 云端部署
```bash
export EXT_ROOT="/root/autodl-tmp/vca_external"   # Colab 可设为 /content/drive/MyDrive/VCA-Studio/soulx_ext
mkdir -p "$EXT_ROOT/models_cache/soulx_singer" "$EXT_ROOT/soulx_pkgs"

# 1. 浅克隆上游仓库
git clone --depth 1 https://github.com/Soul-AILab/SoulX-Singer.git "$EXT_ROOT/SoulX-Singer"

# 2. 安装旁路隔离依赖（不覆盖主环境）
python -m pip install --upgrade --target "$EXT_ROOT/soulx_pkgs" --no-deps \
  "transformers==4.41.2" "tokenizers==0.19.1" omegaconf "antlr4-python3-runtime==4.9.3" \
  accelerate einops rotary-embedding-torch beartype

# 3. 通过国内镜像断点续传权重（仅需 config.yaml 与 model.pt，无需 model-svc.pt）
python -c "
from pathlib import Path
from worker.pipelines.rvc_core.model_downloader import _download_with_resume
d = Path('$EXT_ROOT/models_cache/soulx_singer')
_download_with_resume('https://hf-mirror.com/Soul-AILab/SoulX-Singer/resolve/main/config.yaml', d/'config.yaml', print)
_download_with_resume('https://hf-mirror.com/Soul-AILab/SoulX-Singer/resolve/main/model.pt', d/'model.pt', print)
"

# 4. 启动 Worker 前导出环境变量（写入 ~/.bashrc 或启动脚本）
export VCA_SOULX_REPO="$EXT_ROOT/SoulX-Singer"
export VCA_SOULX_MODEL_DIR="$EXT_ROOT/models_cache/soulx_singer"
export VCA_SOULX_PKGS="$EXT_ROOT/soulx_pkgs"
```

---

## 5. 数据映射契约与常见问题排查

### 5.1 乐谱到音素映射与混合保真规则
- **实字 (`lyric`)**：内置与 `score_reflow.py` 同步的歌唱多音字词典（如 `长大/长夜`、`音乐/快乐`、`倔强/坚强`），优先消费音符上已写入的 `pinyin` 与 `tone`，再结合 `pypinyin(..., Style.TONE3, neutral_tone_with_five=True)` 规范化 `ü/v` → `u:`（如 `绿` → `zh_lu:4`，`女` → `zh_nu:3`），校验 `phone_set.json`（1,201 个中文带调音素）；若特定声调缺失则按同拼音其它声调或 `<UNK>` 安全回退。
- **连音拖腔 (`slur`, `-`)**：遵循 `SoulX-Singer` 约定，重复上一实字汉字与音素并将 `note_type` 设为 `3`。
- **休止与间隙 (`rest` / gap)**：间隔超过 `25ms` 自动插入 `<SP>`（`note_pitch=0, note_type=1`），并在句尾追加 `0.25s` `<SP>` 缓冲避免尾音截断，输出时再精准裁回目标时长并升采样至 `48000Hz PCM_16`。
- **局部改词混合保真**：全曲渲染时，仅 `lyric_modified` 或 `pitch_modified` 为真的改词/改音高乐句会送入 `SoulX-Singer`；未改动乐句直接从原唱干声 `lead_dry` 切取送入 `RVC v2 (48k)`。

### 5.2 V3 / V3.1 `control="melody"` F0 旋律局部精修、单次转调与质检护栏
- **配置驱动帧数对齐（`load_soulx_audio_config` + `resample_f0_to_timeline`）**：直接读取 SoulX 的 `config.yaml` 音频采样率与帧移，将 RMVPE 10ms 连续 F0 仅在浊音区间内按对数 Hz 插值重采样至目标帧数（清音帧严格保持 `0.0`），确保 prompt/target F0 长度精确匹配不越界。
- **显式动作门控与缓存隔离**：通过 `phrase_actions`（`resing_f0` / `resing_midi` / `rvc_retry` / `clean_local` / `keep_direct` / `auto`）与 `dirty` 解耦，唱词与音高不变时仍可为指定乐句生成候选 B；缓存键绑定源音频、`.pth`、`.index` 内容摘要、时间区间、模式、预设、歌词与 F0，且开启 `candidate_only=True` 时绝不覆写母带 `direct_vocal_a.wav`。
- **单次转调记账**：将原曲到模型舒适音区的偏置 `o` 与目标升降调 `k` 合并记账——SoulX 侧应用 `k + o`，RVC 侧应用反向 `-o`，避免两次移调叠加产生失真。
- **V3.1 导唱预检与语言/容量护栏（Q03 / Q04）**：SoulX 产出导唱后、送入下游 RVC 前先做 `guide_pre_rvc` 质量预检，静音/截断/异常样本直接提前终止并隔离到单句，避免浪费 RVC 显存与时间；对未确认歌词或超出普通话音素覆盖的方言/未知语种乐句阻止自动普通话重唱；改词前执行容量预检防截字或越句。
- **V3.1 限定区间局部改词（Q11，独立开关）**：开启 `bounded_edit` 后，允许在单句内指定 `edit_start` / `edit_end` 子区间及显式含淡化边界，仅重排与重唱选中区间内音符，区间外保持原 16/24/32-bit 或 float 立体声 PCM 逐采样一致。

### 5.3 常见报错排查

| 现象 / 报错 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `ImportError: tokenizers>=0.19,<0.20 is required` | `soulx_pkgs` 中未安装匹配 `transformers 4.41.2` 的 `tokenizers` | 运行 `.\scripts\setup_soulx_singer.ps1` 或 `--target` 补装 `tokenizers==0.19.1` |
| `FileMetadataError / LocalEntryNotFoundError` | `huggingface_hub` 在部分代理环境下元数据校验失败 | 使用本指南第 4 节内置 `_download_with_resume`（标准库直连 `hf-mirror.com`） |
| `ModuleNotFoundError: No module named 'omegaconf'` / `'einops'` / `'rotary_embedding_torch'` | 旁路包未安装齐全或 `VCA_SOULX_PKGS` 未指向目录 | 检查环境变量或重新运行 `setup_soulx_singer.ps1` |
| 离线体检提示 `auto_refine` 未就绪 | 缺少 `config.yaml`、`phone_set.json` 或 `example/audio/zh_prompt.*` 之一 | 运行 `python scripts/import_offline_bundle.py --check` 查看 `missing_files` 精准补齐 |
| 修改歌词点试听仍命中旧音轨 | 使用了旧版缓存文件 | `svs_render.py` 已将缓存键绑定内容摘要与显式动作；在界面点「重新渲染本句」或 V3 精修台「重新生成 B」即可刷新 |
