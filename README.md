# VCA-Studio V2

面向个人高质量翻唱、改词、改音高与自定义声学模型训练的生产力工作台。
采用 **「`app/` 本地轻量控制面 + `worker/` 三端统一重算力执行面」** 进程级解耦架构，原生适配：

- **macOS 开发机**：本地控制面 + 轻量单句调试 + 前端工作台
- **Windows 台式机 (`RTX 2060 SUPER 8GB`)**：严格串行模型加载与 `VRAMGuard` 显存守卫，峰值显存 `<5.5GB`
- **Google Colab (`NVIDIA L4 24GB`)**：通过官方 Google Drive 投递箱（`jobs_inbox / jobs_outbox`）+ `models_cache` 持久化缓存运行（**无任何内网穿透**）
- **AutoDL (`RTX 4090 24GB`)**：SSH 端口转发 + SFTP 自动同步 + 队列清空自动关机省费

---

## 核心特性

1. **三段式高保真分离 (`worker/pipelines/separate.py`)**
   - 串行执行：BS-Roformer / Mel-Band 主伴奏分离 → Karaoke 去和声（主唱/和声拆离）→ Mel-Band DeReverb 主唱去混响，每步 `finally` 释放显存。
2. **干声 80/20 黄金配比体检与建档 (`worker/pipelines/dataset_qc.py`)**
   - 支持「低音/中音/高音歌曲 + 普通话朗读」分档上传，湿声/串音自动检测抢救、48kHz `-18 LUFS` 归一化、80ms 呼吸缓冲切片（3.5s~10s）、朗读时长默认上限锁定 `20%`（按 SNR 择优），并生成歌手 RMVPE 音域分位数档案 `model_profile.json`。
3. **自包含 RVC v2 (`48k`) 训练与 FAISS 索引推理 (`worker/pipelines/rvc_core/`)**
   - 彻底废弃仅支持推理的 `rvc-python`；支持 48k/40k 数据预处理、RMVPE 提 F0、768 维特征、FAISS `.index` 自动构建与校验检索、8G/24G 自适应 Batch 训练及验证集过拟合监控。
4. **免乐理改高改词与 ACE Studio 双向互通 (`score_reflow.py`, `midi_io.py`, `svs_render.py`)**
   - 一键智能定调（同性别同步移调 / 跨性别八度贴合）
   - 分句任意增减字自动排音（连音 `-` 转实字 + 长音符对半切分 + `pypinyin` 歌唱多音字 + 倒字检测）
   - 默认开启 **Scale Lock（调内防跑调吸附）** 的 Canvas 汉字音高条（按住 `Alt` 临时允许调外半音）
   - 完整 UTF-8 中文歌词 `.mid` 导出/导入，无缝对接 **ACE Studio**；支持拖回 ACE 导唱干声直接走 48k RVC + 自动混音
   - 句级 SHA1 增量缓存渲染与交叉淡化拼接
5. **棚级自动混音与母带 (`worker/pipelines/auto_mix.py`)**
   - `pyrubberband` 无损伴奏移调 + `pedalboard` 效果器链（90Hz 高通、去齿音、260Hz 减浑浊、10kHz 空气感、双级压缩、25ms 预延迟板式混响）+ 和声轨同/跨性别智能混回 + `pyloudnorm`（`-10.5 LUFS` 热歌 / `-14.0 LUFS` 流媒体）+ `-1.0 dBFS` 真峰值限制器。

---

## 快速开始

### 1. macOS 一键初始化与启动
```bash
chmod +x scripts/setup_macos.sh scripts/run_macos.sh
./scripts/setup_macos.sh
./scripts/run_macos.sh
```
启动后自动打开 `http://127.0.0.1:17860`。

### 2. Windows (`RTX 2060S 8GB`) 一键初始化与启动
在 PowerShell 中运行：
```powershell
.\scripts\setup_win_2060s.ps1
.\scripts\run_win_2060s.ps1
```

### 3. Google Colab (`L4 24GB`) 云端算力接入
1. 在 Google Colab 中上传并打开 `notebooks/VCA_Colab_Worker.ipynb`（运行时选择 `L4 GPU`）。
2. 依次运行 3 个单元格，挂载 Google Drive 并启动 `/content/drive/MyDrive/VCA-Studio/jobs_inbox` 监听。
3. 在本地 Web UI 的「算力节点配置」页面新增 **Colab Drive 投递箱** 节点，指向本机同步的 Google Drive `VCA-Studio` 目录并设为当前节点。

### 4. AutoDL (`RTX 4090`) 云端算力接入
1. 在 AutoDL 实例启动远端 Worker 服务：
   ```bash
   python -m worker.cli serve --host 127.0.0.1 --port 18860
   ```
2. 在本地 Web UI「算力节点配置」中新增 **AutoDL SSH 隧道** 节点，填写 SSH 主机/端口/凭据，可勾选「队列清空后自动关机」。

---

## 自动化测试
```bash
.venv/bin/python -m pytest -q tests/
cd web && npm run build
```
