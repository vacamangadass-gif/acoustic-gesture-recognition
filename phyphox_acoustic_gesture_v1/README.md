# Acoustic Gesture Capture V1 — 手机声学手势识别实验配置

> **当前状态：配置已完成，手机实机验证待完成。**  
> 本配置已通过 phyphox Web Editor（v1.20）实时加载、逐模块核验并导出，且通过了离线 Python XML 结构与信号数学验证；真机声学采集与实机导出验证需在 Android 手机端完成。

---

## 1. 实验用途与阶段边界

本实验配置（[Acoustic_Gesture_Capture_V1.phyphox](file:///f:/project/智能信息处理/phyphox_acoustic_gesture_v1/Acoustic_Gesture_Capture_V1.phyphox)）用于《手机声学手势识别》课程设计的**第一阶段（数据采集工具构建）**。

- **本阶段实现的功能：**
  - 在普通 Android 手机上通过 phyphox App 利用内置扬声器周期性发射已知 5–10 kHz 线性调频（Chirp）探测信号（10 Hz 重复率）。
  - 通过手机内置麦克风以 48 kHz（优先）同步连续采集原始音频采样值（最长缓存 4 秒）。
  - 提供交互式 `声波发射 / TX Enable` 开关、采样点计数、实际采样率显示、探测帧波形确认图与中文操作指引。
  - 将原始麦克风录音、已知探测帧模板以及实验元数据分集合导出为 CSV ZIP 压缩包，供后续 Python 脚本离线处理。
- **本阶段不包含的内容：**
  - 不开发独立 Android APK 或修改 phyphox 源码。
  - 不在 phyphox 内部实现 STFT 时频分析、完整 CIR 估计或手势分类模型。
  - 不使用云端服务器，不使用外接扬声器或外接/蓝牙麦克风。

---

## 2. 声学参数规格

### 2.1 V1 固定参数（48 kHz 主方案）

| 参数 | 数值 | 说明 |
|---|---:|---|
| 采样率 (`fs`) | 48000 Hz | 优先使用 48 kHz（输入/输出一致） |
| 声道 | Mono（单声道） | phyphox 直接音频源为单声道复制双声道输出 |
| 数据格式 | 原始浮点音频采样值 | 范围 $[-1, +1]$，未做硬件外归一化 |
| Chirp 起始频率 (`f0`) | 5000 Hz | 避开部分低频环境噪声 |
| Chirp 终止频率 (`f1`) | 10000 Hz | 线性上扫频，带宽 5000 Hz |
| Chirp 时长 (`T`) | 30 ms | 1440 个采样点 |
| 前置保护间隔 | 20 ms | 960 个零值采样点 |
| 后置静音 | 50 ms | 2400 个零值采样点 |
| 单帧总时长 | 100 ms | 4800 个采样点 |
| 探测帧重复频率 | 10 Hz | $48000 / 4800 = 10\text{ Hz}$ |
| Chirp 初始数字振幅 (`A`) | 0.15 | 配合约 30% 系统媒体音量，避免削波 |
| 原始录音缓存上限 | 4 秒 | `mic_raw` 有限容量 `192000` 点 |
| Analysis 执行周期 | 20 ms | `sleep="0.02"`（约 50 Hz，用于状态刷新与开关门控） |

### 2.2 单帧三段结构

| 组成部分 | 时长 | 采样点数 | 对应 Buffer |
|---|---:|---:|---|
| 前置保护间隔 | 20 ms | 960 | `zero_pre` |
| Hann 窗加权 Chirp | 30 ms | 1440 | `chirp_wave` |
| 后置静音 | 50 ms | 2400 | `zero_post` |
| **完整探测帧总计** | **100 ms** | **4800** | `probe_template` |

### 2.3 44.1 kHz 降级备选参数（仅当 Android 设备拒绝 48 kHz 时使用）

> 注意：若实测手机报错拒绝 48 kHz，应先记录报错信息，确认需降级后再按以下参数同步更新容器容量、`<ramp>`/`<const>` 长度、音频采样率及 Chirp 公式中的采样率/索引上限（`1322` 与 `44100`），不要只改单一数字。

| 参数 | 44.1 kHz 备选值 |
|---|---:|
| 采样率 | 44100 Hz |
| 前置保护间隔（20 ms） | 882 点 |
| Chirp（30 ms） | 1323 点 |
| 后置静音（50 ms） | 2205 点 |
| 单帧总长度（100 ms） | 4410 点 |
| 4 秒有限缓存 | 176400 点 |

---

## 3. 手机导入方法

### 方法一：扫码导入（使用 Web Editor 在线二维码）

1. 打开 Android 手机上的 **phyphox** App。
2. 点击右上角 `+` -> **从二维码添加实验（Add experiment from QR code）**。
3. 扫描 [experiment_qr.png](file:///f:/project/智能信息处理/phyphox_acoustic_gesture_v1/qr/experiment_qr.png)。

> 说明：由于完整实验配置（含中英文双视图与 19 个数据缓冲区）体积较大，Web Editor 的 `QR Code Offline` 会拆分为 5 张连续二维码；因此本目录保存的是 Web Editor `QR Code Online` 生成的单张可扫描二维码。若后续在线短链过期，可使用方法二直接导入本地 `.phyphox` 文件，或重新打开 `https://phyphox.org/editor/editor/` 加载 `.phyphox` 后再生成新的二维码。

### 方法二：本地 `.phyphox` 文件导入（推荐长期复现）

1. 将 [Acoustic_Gesture_Capture_V1.phyphox](file:///f:/project/智能信息处理/phyphox_acoustic_gesture_v1/Acoustic_Gesture_Capture_V1.phyphox) 发送到 Android 手机本地存储（USB 传输或微信/QQ/网盘下载）。
2. 在手机文件管理器中点击该 `.phyphox` 文件，选择用 **phyphox** 打开（或在 phyphox 中通过“打开实验文件”导入），并收藏保存以便反复采样。

### 方法三：在 Web Editor 中查看或二次编辑

访问 `https://phyphox.org/editor/editor/`，点击顶部 `LOAD` -> 选择上传本地 `Acoustic_Gesture_Capture_V1.phyphox`，即可还原完整可视化模块。

---

## 4. 实验启动与采集步骤

### 4.1 手机摆位要求

- 使用单台 Android 手机，固定在桌面支架上，确保手机扬声器和主麦克风朝向手势活动区域。
- 手掌距离手机约 **15–50 cm**。
- **严禁**连接蓝牙耳机、有线耳机或外接扬声器。
- 整个数据集采集期间保持手机朝向、摆放位置与系统媒体音量一致（建议初始媒体音量设为约 **30%**）。

### 4.2 实验启动与核对

1. 在 phyphox 中打开 `Acoustic Gesture Capture V1`。
2. 确认界面上 `声波发射 / TX Enable` 开关处于**关闭（0）**状态，手机此时不应发出声波。
3. 查看 `探测帧波形 (Probe Template, 4800点 / 100ms)` 图像，确认 960 点前零、1440 点 Chirp 包络与 2400 点后零的位置正确。
4. 可切换至第二页 `操作说明` 随时查阅手机端提示。

### 4.3 单条样本标准采集流程（10 步）

> 单条采集总时长控制在 **4 秒以内**（建议约 **3 秒**，对应约 `144000` 个采样点），避免超出 `mic_raw`（`192000` 点 = 4 秒）循环队列上限导致早段音频被覆盖。

1. **清空上一条实验数据**：点击 phyphox 顶部垃圾桶清空图标。
2. **启动录音**：点击 **Start（播放）** 按钮开始实验。
3. **确认录音正常**：观察 `当前采样点数量 (sample_count)` 开始稳定增长，`实际录音采样率 (mic_rate)` 显示 `48000 Hz`。
4. **打开发射开关**：拨动打开 `声波发射 / TX Enable`（`tx_enable` 变为 `1`），扬声器开始以 10 Hz 发射 5–10 kHz Chirp。
5. **前段静止基线**：手掌在预定区域保持静止约 **0.5 秒**。
6. **执行手势**：在 **1–2 秒** 内完成指定手势动作。
7. **后段静止基线**：手掌再次保持静止约 **0.5 秒**。
8. **关闭发射开关**：关闭 `声波发射 / TX Enable`（`tx_enable` 恢复 `0`），确认扬声器恢复静音。
9. **暂停实验**：点击 **Pause（暂停）** 按钮结束本次采集。
10. **导出数据**：点击菜单 -> **Export Data（导出数据）** -> 选择 **CSV** 格式保存 ZIP 压缩包。

### 4.4 手势类别与数据集命名规范

| 类别编号 | 动作定义 | 建议文件夹 |
|---|---|---|
| `G0` | 静止负类（手掌保持不动或无手势干扰） | `dataset/G0_static/` |
| `G1` | 左向右挥动 | `dataset/G1_left_to_right/` |
| `G2` | 右向左挥动 | `dataset/G2_right_to_left/` |
| `G3` | 手掌靠近或远离手机（首轮合并，后续如差异过大再拆分） | `dataset/G3_approach_recede/` |

建议目录与样本文件命名（`G` 为手势类别，`P` 为参与者编号，`R` 为轮次）：

```text
dataset/
├── G0_static/
├── G1_left_to_right/
├── G2_right_to_left/
├── G3_approach_recede/
└── manifest.csv
```

示例样本名：`G1_P01_R01.zip`、`G1_P01_R02.zip`、`G2_P01_R01.zip`、`G3_P02_R01.zip`。  
`manifest.csv` 中每条样本建议登记：手机型号、参与者编号、手势类别、手掌距离、系统媒体音量百分比、实际采样率 (`mic_rate`)、采集日期、手势起止时间及备注。

---

## 5. 数据导出说明（CSV ZIP 与 WAV 的区别）

phyphox 导出的并不是标准 `.wav` 音频文件，而是一个 **ZIP 压缩包**，内部按 `<export>` 中的 3 个 `<set>` 生成 3 个独立 CSV 文件：

- `Raw Audio.csv`：包含 `mic_raw` 列（手机麦克风采集的原始浮点音频序列）。
- `Probe Template.csv`：包含 `frame_index` 与 `probe_template` 列（4800 点已知探测帧模板，供后续匹配滤波与帧同步使用）。
- `Metadata.csv`：包含 `mic_rate`、`fs_config`、`sample_count`、`tx_enable`、`f0_hz`、`f1_hz`、`chirp_duration_s`、`frame_period_s`、`chirp_amp`。

*(注：不同语言或版本下导出文件名可能含空格或下划线，如 `Raw Audio.csv`，解压后请以实际文件名为准。)*

---

## 6. CSV 转 WAV 后续 Python 处理说明

以下 Python（仅依赖标准库）脚本演示如何安全读取 phyphox 导出的 ZIP 压缩包：读取 `Metadata.csv` 中的实际采样率 `mic_rate`，过滤 `Raw Audio.csv` 中可能出现的空值或 `NaN`，检查是否存在削波，并重建标准 16-bit PCM 单声道 `.wav` 文件：

```python
import csv
import io
import math
import struct
import wave
import zipfile
from pathlib import Path


def phyphox_zip_to_wav(zip_path: Path, wav_out_path: Path) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        raw_name = next(n for n in names if "raw audio" in n.lower() and n.lower().endswith(".csv"))
        meta_name = next(n for n in names if "metadata" in n.lower() and n.lower().endswith(".csv"))

        with zf.open(meta_name) as mf:
            meta_reader = csv.DictReader(io.TextIOWrapper(mf, encoding="utf-8-sig"))
            meta_row = next(meta_reader)
            actual_rate = int(round(float(meta_row["mic_rate"])))

        samples = []
        skipped_invalid = 0
        clipped_count = 0
        with zf.open(raw_name) as rf:
            raw_reader = csv.DictReader(io.TextIOWrapper(rf, encoding="utf-8-sig"))
            for row in raw_reader:
                text = (row.get("mic_raw") or "").strip()
                if not text:
                    skipped_invalid += 1
                    continue
                try:
                    val = float(text)
                except ValueError:
                    skipped_invalid += 1
                    continue
                if not math.isfinite(val):
                    skipped_invalid += 1
                    continue
                if abs(val) >= 0.999:
                    clipped_count += 1
                samples.append(max(-1.0, min(1.0, val)))

    if not samples:
        raise ValueError(f"No valid audio samples found in {zip_path}")

    with wave.open(str(wav_out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(actual_rate)
        pcm_bytes = b"".join(struct.pack("<h", int(round(s * 32767.0))) for s in samples)
        wf.writeframes(pcm_bytes)

    return {
        "sample_rate_hz": actual_rate,
        "valid_samples": len(samples),
        "duration_s": len(samples) / actual_rate,
        "skipped_invalid": skipped_invalid,
        "clipped_count": clipped_count,
    }
```

---

## 7. 已知限制与验证声明

1. **硬件采样率限制**：Android 系统会在启动时校验 `48000 Hz` 录音与放音是否受硬件支持。若特定机型拒绝 `48000 Hz`，请先记录报错信息再决定是否整体切换至 2.3 节给出的 `44100 Hz` 参数组。
2. **Android 系统音频前处理与串扰**：phyphox 标准音频输入模块从系统录音通路获取数据，不同手机厂商可能在底层启用自动增益控制（AGC）、降噪（NS）、回声消除（AEC），且手机扬声器到内置麦克风存在强直达声串扰（Direct Path Crosstalk）。因此原始信号并非保证未经任何系统处理，必须在后续 Python 阶段结合 `Probe Template.csv` 与前后静止段做带通滤波、背景扣除与对齐分析。
3. **4 秒有限缓存上限**：`mic_raw` 容量严格限定为 `192000` 点（48 kHz 下 4.0 秒），超时后环形缓冲区会覆盖最早采样点，因此单条手势录制必须控制在 3–4 秒以内。
4. **实机验证状态**：**配置已完成，手机实机验证待完成。** 本次已在桌面端 phyphox Web Editor 与 Python 离线验证环境中完成配置导出与语法/波形验证；涉及真机扬声器放音连续性、麦克风实际采样率及手掌回波信噪比（验证 B、C、D）需在 Android 手机导入后实测确认。
