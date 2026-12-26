# V3.1.2｜Windows 本地 RVC 长音频验收

只使用自己有权使用的音频和本机可信权重。工具不下载模型、不训练、不使用测试降级、不更新项目或已采用版本；输出目录必须尚不存在。控制样本必须来自同一工程、同一干声，不能拿网上的录音或不同版伴奏作基线。

## 为什么先测时间轴

当前下载器所指 [ContentVec 配置](https://huggingface.co/lengyue233/content-vec-best/blob/main/config.json) 的卷积总步长为 320、感受野为 400 个 16 kHz 采样。对该配置，旧算法把每 30 秒视作独立文件。每一个内部拼接点都可能缺少一个跨边界特征；这是有方向的累计误差，不是固定的音频设备延迟。

| 输入时长 | 旧 30s 独立分块 (50 Hz 帧) | 连续有效卷积帧 | 内部缺帧对应时间 |
|---:|---:|---:|---:|
| 30 s | 1499 | 1499 | 0 ms |
| 60 s | 2998 | 2999 | 20 ms |
| 180 s | 8994 | 8999 | 100 ms |
| 235.205375 s | 11753 | 11760 | 140 ms |
| 600 s | 29980 | 29999 | 380 ms |

表为指定配置和时长的几何计算，不是 GPU 听测结果。235.205375 s 减去旧特征覆盖的 235.06 s 是 145.375 ms，其中 140 ms 是七处内部缺帧，余下是首尾取整。本例在 40 kHz 下对应 5815 帧，和用户旧文件的观测吻合，但自然静音也可能产生零样本，并非每一次哑音都是此原因。上下文、分离和模型也会影响听感。

**与计算独立的工程证据：** 在 235.205375 s 的合成输入上，通过具有相同配置的七层实际 Conv1d forward，旧提取器只得到 11753 帧，连续轴是 11760 帧。另用项目 NSF 谐波源与原拼接窗口隔离测试，220.5 Hz 在 11.5 s 接缝处的 20 ms RMS 由约 0.707 降到 0.004245（约 −44.4 dB）；220 Hz 对照未出现相同下降。这说明拼接存在相消条件，不表示每段真实歌声都有此衰减。两项均非真实权重听测。

## 同参生成整曲和短段

在测试分支的项目根目录打开 PowerShell。保留旧版任务的换声音频不动，先确认它与干声属于同一工程。下面路径和 40 kHz 等参数仅对应本次报告的工程，其他工程按实际记录替换。第一次运行需已按项目说明备齐依赖和模型。不要运行来源不明的 PyTorch 检查点。

```powershell
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$cli = ".\scripts\eval_rvc_timeline.py"
$project = Read-Host "输入原工程目录"
$dry = Join-Path $project "stems\lead_dry.wav"
$old = Join-Path $project "v3\direct_vocal_a.wav"
$model = Read-Host "输入该任务实际使用的可信 .pth 完整路径"
$index = Read-Host "输入同一任务的 .index 完整路径"
$cache = "D:\VCA_External\models_cache"
$out = Join-Path $env:LOCALAPPDATA ("VCA-timeline-" + [guid]::NewGuid().ToString("N"))
$env:VCA_ALLOW_TEST_FALLBACK = "0"
$common = @("render","--dry",$dry,"--model",$model,"--index",$index,"--cache",$cache,
  "--device","cuda","--sample-rate","40000","--index-rate","0.7","--transpose","0",
  "--filter-radius","3","--protect","0.33","--rms-mix","0.8")
& $py $cli @common --out-dir "$out\full"
if ($LASTEXITCODE -ne 0) { throw "整曲真实推理失败，停止验收" }
& $py $cli @common --start 180 --duration 12 --out-dir "$out\short"
if ($LASTEXITCODE -ne 0) { throw "短段真实推理失败，停止验收" }
& $py $cli compare --dry $dry --before $old --after "$out\full\output.wav" --short "$out\short\output.wav" --short-start 180 --require-runs --clip "150:156" --clip "183:189" --out-dir "$out\comparison"
if ($LASTEXITCODE -ne 0) { throw "报告生成失败，不得计为通过" }
Invoke-Item "$out\comparison\report.md"
```

如原任务明确未使用索引，去掉 `--index` 路径，同时改为 `--index-rate 0`。可附加 `--replay <同一时间原点的本地全长参考人声.wav>`；不提供则不参与。没有新权重/显卡时，可只运行 `compare` 对现有 WAV 做**文件级诊断**，省略 `--require-runs` 和不可用的短段参数；不能据此认证其推理后端。短段必须提供相对于干声起点的准确偏移。

## 如何读结果

- `report.json` 是完整记录，`report.md` 给出每 30 秒摘要；`short` 同时列出对应时间范围的整曲前/后结果。10 ms 帧、在 ±250 ms 内寻找包络相关峰，正号表示输出晚，负号表示输出早。恒定/重复包络、有效信号太少、最优解在搜索边界等情况显示 NA；**NA 不是对齐通过**。
- 异常衰减使用有效干声 RMS 大于 −25 dBFS、相对该段有效帧增益中位数额外损失超过 12 dB 的默认值。每段同时给出原始和对齐统计、有效帧数及各异常区间。10 ms 分辨率、单一局部延迟和阈值都是近似；整体增益消失、低能量语音、音色变化等应结合试听和独立的乐句完整性检测，不能视为错词率。
- `trailing_zero_frames` 为原生采样率下所有声道同时精确为零的连续末尾**采样帧**数；另列毫秒数。不会拉伸、补零或更改待测文件。提交前/后时长不符会记录差值或在严重不符时拒绝比较。
- `render` 记录真实特征/F0/合成后端、模型/索引及输入输出 SHA-256、参数、整次调用耗时；新引擎返回的真实帧数保留在 `timeline`。旧 WAV 缺运行收据时信息未知，不推测旧版速度/显存；需要性能对照时应在独立旧工作副本用同参数重新采集。收据是本地测量记录而非数字签名。文件变更、已知失败、测试降级、来源不匹配不产生正式报告。
- `peak_vram_gb` 是后端返回的合成阶段 PyTorch 分配峰值（GiB），**不是整机峰值**；`sampled_peak_device_used_gib` 是约每 100 ms 抽样的整张 GPU 已用显存（含其他进程，可能漏掉瞬时峰值）。留存两者；缺数据或采样已逼近上限不能声称通过。
- 切片仅在指定 `--clip` 时写到新目录。每组用 EBU R128 匹配一个可达的共同响度，仅施加常数增益（不压缩、不削波、不混入原唱）。统计取自原 WAV；切片不参与指标计算。若片段本身静音无法匹配，会明确失败；去掉 `--clip` 仍可检查原文件。

**实机签收**：优先听 02:30–02:36 与 03:03–03:09，检查断字、哑音、重复、爆音；比较 03:00–03:12 的整曲与独立短段；关注有效段包络偏移是否保持在 ±20 ms、后半段是否累增、两种衰减统计及原尾零问题是否改善，记录速度及 7.5 GiB 显存目标。另抽慢歌、快歌、高音、气声和弱声；不可判定的段落、真实听感和硬件指标须人工登记，不自动判为成功。报告、音频、切片、模型文件不进 Git。
