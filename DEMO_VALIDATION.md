# VeCare CPD Demo 样机实车验证指南

本文档给出基于 `vecare_cpd_system`（含全双工实时声卡引擎 `live_audio.py`、3 s 快速 `ḡ` 启动、全带 50 Hz `mod_motion` 融合与呼吸率恢复）的端到端 Demo 样机验证步骤，覆盖硬件搭建、软件闭环自检、声学质检过闸、标准实车采集与标定、离线定量验收及 Web UI 实时声卡在线演示 6 个阶段。

---

## 阶段 0：硬件搭建与系统音频设置

### 1. 硬件连接清单
- **主机**：笔记本电脑或树莓派 5（Python 3.11+）。
- **声卡（硬性要求）**：**单块全双工 USB 声卡**（同时具备立体声 Line-Out 和 Mic-In）。播放与录音必须共用同一块声卡，保证 DAC/ADC 同晶振时钟，避免周期时钟漂移。
- **扬声器**：立体声功放 + **2 只车规高音/全频扬声器**，采用**同频并发空间分集**（推荐对角布置，如左前门/仪表台左侧 + 右后门，消除后排盲区）。
- **麦克风**：1 只频响 ≥ 20 kHz 的全向 MEMS/车规麦克风，**刚性固定**在仪表台中央或内后视镜附近（严禁手持）。

### 2. 系统音频前处理设置（必做）
- 在操作系统及声卡驱动中**全部关闭**：自动增益（AGC）、环境降噪（NS）、回声消除（AEC）、波束成形、空间音效。
- 统一锁定为 **48 000 Hz / 16-bit PCM**。
- **电平与声压调试**：播放探测音时调节功放与麦克风增益，使实测声压约 **50–55 dB**（论文 §6.5 推荐 ≥ 49 dB），录音波形峰值落在 **`0.10 ~ 0.60`（`-20 ~ -4 dBFS`）**，既不削波，也避免过低电平（如 `0.01`）。

---

## 阶段 1：环境安装与无硬件软件闭环自检（5 分钟）

在接硬件上车前，先确认目标机环境与代码链路完全正常：

```bash
# 1. 安装完整依赖（含实时声卡驱动 sounddevice）
pip install numpy scipy matplotlib pytest sounddevice

# 2. 运行全部单元测试（含 LiveAudioEngine 回环测试）
python -m pytest tests -q

# 3. 运行 7 场景「仿真 -> WAV -> 回放」闭环自检（18 kHz 硬件档位）
python replay_audio.py --selfcheck --hw-f-max 18000
```

**过关标准**：单元测试全部通过；`--selfcheck` 全部 7 个场景直连与 WAV 回放判定一致（`empty` / `stress` 零误报，其余 5 场景 ≤ 10.1 s 告警，BPM 误差 ≤ ±15%）。

---

## 阶段 2：生成探测音与实车声学链路质检（过闸测试）

### 1. 导出配套探测音
```bash
python replay_audio.py --emit-probe probe18k_demo.wav --seconds 300 --hw-f-max 18000
```
- 探测带为 `10.3–16.7 kHz`（24 路载波 `10.5–16.5 kHz`，周期 960 采样 = 20 ms）。
- 若硬件实测高频上限仅到 16 kHz，将全流程中的 `--hw-f-max 18000` 统一改为 `16000` 并重新导出探测音。

### 2. 实车试录 1 段 40 s 空舱音频
树莓派 / Linux 示例（**播放和录音必须指定同一块声卡设备号**，如 `plughw:2,0`）：

```bash
aplay -D plughw:2,0 probe18k_demo.wav &
PLAY_PID=$!
sleep 1
arecord -D plughw:2,0 -t wav -f S16_LE -r 48000 -c 1 -d 40 qc_test.wav
kill $PLAY_PID 2>/dev/null || true
```

### 3. 运行录音质检门（不通过不进入批量采集）
```bash
python replay_audio.py qc_test.wav --qc --hw-f-max 18000
```

| 质检项 | 合格标准 | 失败排查 |
| :--- | :--- | :--- |
| **格式 / 采样率 / 时长** | `PASS`（PCM 16-bit / 48000 Hz / ≥ 20 s） | 禁止 mp3/aac/浮点 WAV 或 <48 kHz |
| **电平** | `PASS`，建议峰值 `0.10–0.60`，连续削波 `0` | 削波调小麦克风增益；峰值 `<0.05` 增大功放/麦增益 |
| **帧同步** | `PASS`（匹配质量 **≥ 12**） | `<9` 说明音量过小、系统降噪未关或扬声器频响不足 |
| **周期** | `PASS` 或 `WARN`（标称 960 偏差 <2 且 ±1 采样占比 ≥ 85%） | `FAIL` 说明播录不同源时钟或发生了重采样，换单块全双工声卡 |
| **连续性** | `PASS`（空洞 `0`，覆盖 ≥ 98%） | 排查 USB 带宽/后台卡顿 |
| **频带** | 实测载波跨度尽量 `≥ -10 dB` | 若高频跌落 >20 dB，降档改用 `--hw-f-max 16000` |

---

## 阶段 3：标准化实车数据采集与多段空车标定

### 1. 采集纪律
1. **音量全程锁死**：播放开启后中途不调功放、不调系统音量、不切换软件。
2. **空调保持稳态**：全程关闭或固定低档运行，**严禁在空调启停瞬间录制空舱标定段**。
3. **静置避开关门**：空舱录制前人员彻底离车关门，**静置 ≥ 10 s** 再启动录音。
4. **时长与命名统一**：每段统一 **40 s**，存入 `data/demo/`，命名遵循 `{场景}_{empty|man}_{位置}{序号}.wav`（如 `demo_empty01.wav`、`demo_man_zuohou_quiet01.wav`）。

### 2. 最小验证采集矩阵（共 45 段，约 35 分钟）
| 组别 | 场景说明 | 建议数量 | 文件名前缀 |
| :--- | :--- | :---: | :--- |
| **S1 空舱标定集** | 门窗紧闭、车内无人、静置 | 10–15 段 | `demo_empty` |
| **S2 空舱抗干扰** | 车外有人走动、轻敲车门、旁车经过 | 5 段 | `demo_empty_noise` |
| **S3 有人静止呼吸** | 主驾 / 副驾 / 左后 / 右后 / 后排地板各 3 段（含安全座椅背向遮挡/外套） | 15 段 | `demo_man_{pos}_quiet` |
| **S4 有人微动/活跃** | 后排轻微抬手、抬头、翻身 | 5 段 | `demo_man_{pos}_active` |
| **S5 弱呼吸极限（可选）** | 婴儿呼吸模拟器或极浅静止呼吸 | 5 段 | `demo_man_infant` |

### 3. 执行平台可测性预检与多段空车标定
```bash
# 1. 平台可测性预检（确认帧栅格与帧级 AUC >= 0.9）
python tools/check_platform.py \
  --empty data/demo/demo_empty0*.wav \
  --people data/demo/demo_man_*.wav \
  --hw-f-max 18000

# 2. 用 5~10 段干净空车录音生成实车基线（写入 data/calibration/empty_cabin.json）
#    自动标定 g_level_threshold、g_fast_threshold(3s)、g_dispersion_threshold、
#    mod_motion_threshold(50Hz 1-5Hz) 与 breath_null
python -m core.calibration \
  --wavs data/demo/demo_empty01.wav data/demo/demo_empty02.wav data/demo/demo_empty03.wav data/demo/demo_empty04.wav data/demo/demo_empty05.wav \
  --probe probe18k_demo.wav --probe-period 960 --hw-f-max 18000

# 3. 查看生成的基线参数
python -m core.calibration --show
```

---

## 阶段 4：离线定量验收与日志回放验证

### 1. 全量留一空车验收
```bash
python -m core.acceptance \
  --probe probe18k_demo.wav --probe-period 960 --hw-f-max 18000 \
  --group demo=data/demo \
  --json data/demo_report.json
```

**样机验收合格标准**：
- **检出率（DR）**：**≥ 90%**（前排与后排静止呼吸均稳定检出，无后排盲区）；
- **误报率（FAR）**：**≤ 5%**（干净空舱 0%，车外干扰基本不误报）；
- **响应延迟**：确认存在中位延迟 **≤ 10 s**（开启 3 s 快速 `g_level_fast` 后目标 3.5–6 s，端到端告警 ≤ 10.2 s）；
- **呼吸监控**：空舱误呼吸帧占比 **≤ 5%**，静止有人样本稳定输出合理 BPM（成人 12–22 BPM / 儿童 20–40 BPM）；
- **数据完整度**：有效录音剔除数 = **0**。

### 2. 单条典型录音回放并写入 Web 会话库
```bash
python replay_audio.py data/demo/demo_empty01.wav --probe probe18k_demo.wav --hw-f-max 18000 --calibration --save data/sessions
python replay_audio.py data/demo/demo_man_zuohou_quiet01.wav --probe probe18k_demo.wav --hw-f-max 18000 --calibration --save data/sessions
python replay_audio.py data/demo/demo_man_zuohou_active01.wav --probe probe18k_demo.wav --hw-f-max 18000 --calibration --save data/sessions
```

---

## 阶段 5：Web UI 实时声卡 Demo 演示（边播、边录、10 s 实时告警）

### 1. 启动服务
```bash
python server.py --port 8090
```
浏览器打开 `http://127.0.0.1:8090`。

### 2. 切换实时声卡模式
1. 在左侧栏 **「监测数据源」** 点击 **「实时声卡」**（顶部徽标变为 `实时声卡前端`，频带自动切至 `18k`）。
2. **麦克风输入设备** 与 **扬声器输出设备** 选择**同一块全双工 USB 声卡**。
3. **扬声器声道** 选 **「双扬声器同频并发」**，**探测音发射增益** 调至阶段 0/2 调试好的挡位（默认 `0.80`）。
4. 确认「空车标定」状态栏已加载阶段 3 生成的实车空车基线。

### 3. 现场实车 4 步演示脚本
1. **空车稳定性验证（30 s）**：人员离开关门，点击 **「开始监测」** → 保持 `监测中 · 无儿童`，无误报；可安排一人在车外走动验证抗干扰。
2. **活跃/微动快速告警验证（15 s）**：测试人员坐入后排轻微抬手/晃动 → 预期 **3.5–6 s** 内进入 `检测到儿童`，**10.0 s** 倒计时归零触发 `儿童存在告警` 横幅与声音提示。
3. **静止呼吸监测验证（30 s）**：测试人员在后排保持完全静止自然呼吸 → 预期 **≤ 10 s** 触发存在告警，同时仪表盘持续输出实时 **呼吸率（BPM）** 与 MRC-ACF 周期峰。
4. **静音与离车自动复位验证（30 s）**：点击 **「确认并静音」**（状态切至 `告警已静音`），人员离车关门 → 连续 25 s 无存在证据后自动恢复 `监测中 · 无儿童`；点击 **「停止」**，本次实车演示全程自动保存为 JSONL 会话，可在「日志回放」页随时复盘。
