# Acoustic Gesture Capture V1 — 配置技术说明

> **验证状态：配置已完成，手机实机验证待完成。**

本文档记录 [Acoustic_Gesture_Capture_V1.phyphox](file:///f:/project/智能信息处理/phyphox_acoustic_gesture_v1/Acoustic_Gesture_Capture_V1.phyphox) 的数据缓冲区结构、数学表达式、音频通道参数、模块执行依赖与离线校验结果，供后续调试及 Python 信号处理对接参考。

---

## 1. 数据缓冲区设计（`<data-containers>`）

共配置 **19 个**数据缓冲区：包含 **12 个**任务书指定核心缓冲区、**5 个**推荐写入 `Metadata` 的静态参数常量缓冲区，以及 **2 个**用于实现无重启边沿门控的辅助缓冲区（`probe_gated`、`tx_prev`）。

| Buffer 名称 | 容量 (`size`) | 初始值 (`init`) | `static` | 用途与说明 |
|---|---:|---:|:---:|---|
| `chirp_index` | `1440` | — | `true` | Chirp 采样索引 $n = 0 \dots 1439$ |
| `chirp_wave` | `1440` | — | `true` | Hann 窗加权 5–10 kHz 线性 Chirp 波形 |
| `zero_pre` | `960` | — | `true` | 前置保护间隔（20 ms 零填充） |
| `zero_post` | `2400` | — | `true` | 后置静音间隔（50 ms 零填充） |
| `probe_template` | `4800` | — | `true` | 完整探测帧模板（`zero_pre + chirp_wave + zero_post`），导出用 |
| `probe_gated` | `4800` | — | `false` | 门控中间缓冲：`probe_template * tx_enable` |
| `probe_frame_out` | `4800` | — | `false` | 实际送入扬声器循环播放的 4800 点输出缓冲区 |
| `frame_index` | `4800` | — | `true` | 探测帧索引 $0 \dots 4799$（用于界面绘图与模板导出） |
| `tx_enable` | `1` | `0` | `false` | 发射开关状态（Toggle 控件绑定，默认 `0` 关闭） |
| `tx_prev` | `1` | `-1` | `false` | 上一轮开关状态记录，初值 `-1` 触发 Cycle 0 初始化写入全零帧 |
| `mic_raw` | `192000` | — | `false` | 有限容量麦克风原始录音缓冲（48 kHz 下 4 秒上限，禁止无限缓冲） |
| `mic_rate` | `1` | — | `false` | 麦克风硬件实际返回采样率（Hz） |
| `sample_count` | `1` | `0` | `false` | 当前 `mic_raw` 缓冲区中已累积的有效采样点数 |
| `fs_config` | `1` | `48000` | `true` | 配置目标采样率元数据（Hz） |
| `f0_hz` | `1` | `5000` | `true` | Chirp 起始频率元数据（Hz） |
| `f1_hz` | `1` | `10000` | `true` | Chirp 终止频率元数据（Hz） |
| `chirp_duration_s` | `1` | `0.03` | `true` | Chirp 时长元数据（s） |
| `frame_period_s` | `1` | `0.1` | `true` | 单帧总周期元数据（s） |
| `chirp_amp` | `1` | `0.15` | `true` | Chirp 初始数字振幅元数据 |

> **Web Editor v1.20 序列化规范说明**：在 phyphox 官方文件格式（v1.20）中，`<container>` 的 `size="1"` 与 `static="false"`、`<audio>` 输入输出的 `rate="48000"` 以及 `<audio>` 输出的 `normalize="false"` 均为缺省默认值，Web Editor 在 `GENERATE` 时会自动省略这些默认属性，但运行时的等效配置与显式填写完全一致。

---

## 2. Formula 数学表达式与离线验证

### 2.1 Chirp 波形公式

设采样率 $f_s = 48000\text{ Hz}$，起始频率 $f_0 = 5000\text{ Hz}$，终止频率 $f_1 = 10000\text{ Hz}$，时长 $T = 0.03\text{ s}$，振幅 $A = 0.15$，采样索引 $n = 0, 1, \dots, 1439$，$t = n / f_s$：

- Hann 窗：
  $$w(n) = 0.5 - 0.5 \cos\left(\frac{2\pi n}{1439}\right)$$
- 线性调频信号（瞬时频率 $f(t) = f_0 + \frac{f_1 - f_0}{T}t$，积分相位 $\phi(t) = 2\pi\left(f_0 t + \frac{f_1 - f_0}{2T}t^2\right)$）：
  $$s(n) = A \cdot w(n) \cdot \sin\left(2\pi\left(f_0 t + \frac{f_1 - f_0}{2T}t^2\right)\right)$$

phyphox `<formula>` 模块实际配置字符串：

```text
0.15*(0.5-0.5*cos(6.283185307*[1_]/1439))*sin(6.283185307*(5000*([1_]/48000)+0.5*(10000-5000)/0.03*([1_]/48000)^2))
```

其中 `[1_]` 对第一个输入缓冲区 `chirp_index` 执行逐元素计算（`keep="true"`）。

### 2.2 发射开关门控公式

```text
[1_]*[2]
```

- `[1_]`：`probe_template`（逐点，`keep="true"`）
- `[2]`：`tx_enable`（标量，`keep="true"`）
- 输出：`probe_gated`

### 2.3 离线 Python 数值验证结果

通过离线 Python 脚本直接解析 `Acoustic_Gesture_Capture_V1.phyphox` 中的 `<formula>` 属性并展开计算（共 1440 点），测得：

- Chirp 样本总数：`1440`，无 `NaN`/`Inf`。
- 首尾端点值：`s[0] = 0.000e+00`，`s[1439] = -0.000e+00`（Hann 窗完美平滑起止跳变）。
- 最大绝对振幅：`0.150000`（严格满足 $\le 0.15$ 且无削波风险）。
- 完整探测帧长度：`4800` 点（`4800 / 48000 = 0.1 s`，重复率精确为 `10.0 Hz`）。
- 1440 点 DFT 频谱能量分布：`4500–10500 Hz` 带内能量占比 **`1.000000`（> 99%）**，峰值频率 `7500.00 Hz`（位于 5–10 kHz 中心）。

---

## 3. 音频输入与输出配置

### 3.1 麦克风输入（`<input><audio>`）

```xml
<input>
  <audio append="true">
    <output component="out">mic_raw</output>
    <output component="rate">mic_rate</output>
  </audio>
</input>
```

- 等效采样率：`48000 Hz`（phyphox `<audio>` 默认即 `48000`）。
- `append="true"`：每次分析周期将新录得的音频块追加至 `mic_raw`（容量 `192000` 的固定长度循环缓冲），禁止覆盖或使用无限缓冲区，且不做归一化或背景扣除。
- `component="rate"` 独立输出至 `mic_rate`，供后续重建 WAV 时使用真实硬件采样率。

### 3.2 扬声器输出（`<output><audio>`）

```xml
<output>
  <audio loop="true">
    <input>probe_frame_out</input>
  </audio>
</output>
```

- 等效采样率：`48000 Hz`，`loop="true"`，`normalize="false"`（不勾选 Normalize，确保 `0.15` 振幅不会被自动拉升到满幅 `1.0`）。
- 输入固定为完整的 `4800` 点缓冲区 `probe_frame_out`，由硬件音频缓冲以 `48000 Hz` 连续循环播放，从而保证精确的 **10 Hz** 探测帧重复周期，不依赖 `Analysis` 周期重新触发。

---

## 4. 模块依赖关系与防重启门控机制

### 4.1 Cycle 0 静态初始化 DAG（仅运行 1 次）

由于 `chirp_index`、`chirp_wave`、`zero_pre`、`zero_post`、`probe_template`、`frame_index` 全部设置了 `static="true"`，根据 phyphox 规范，输出目标全为静态缓冲区的分析模块只在打开实验的 **Cycle 0** 执行一次，此后周期自动跳过：

```text
ramp(0..1439, len=1440) ──▶ chirp_index ──▶ formula(Hann*Chirp) ──▶ chirp_wave ┐
const(0, len=960)       ──▶ zero_pre   ────────────────────────────────────────┼─▶ append ──▶ probe_template
const(0, len=2400)      ──▶ zero_post  ────────────────────────────────────────┘
ramp(0..4799, len=4800) ──▶ frame_index
```

### 4.2 运行期 20 ms 周期循环（`sleep="0.02"`）与防重启门控

phyphox 官方文档指出，`<output><audio>` 在分析周期结束时会将输出缓冲送入内部音频播放队列。若每个 20 ms 周期都向 `probe_frame_out` 写入一次，存在在 100 ms 帧尚未播完时反复打断或重启动循环播放的风险。为此本配置在 `[1_]*[2]` 门控后增加了基于 `tx_prev`（初值 `-1`）的状态边沿保护：

1. `formula([1_]*[2])`：读取 `probe_template`（`keep="true"`）与 `tx_enable`（`keep="true"`）写入中间缓冲 `probe_gated`。
2. `<if less="true" greater="true">`（判断 `tx_enable != tx_prev`，`false` 分支留空）：仅在状态发生跳变时（打开实验首次 `0 != -1`、开启 `1 != 0`、关闭 `0 != 1`）才将 `probe_gated` 写入 `probe_frame_out`；其余所有 20 ms 周期状态不变，`probe_frame_out` 保持不被覆写，100 ms 探测帧平滑循环。
3. 第二个 `<if less="true" greater="true">` 同步将 `tx_prev` 更新为 `tx_enable`。
4. `<count>` 读取 `mic_raw`（`keep="true"`）更新 `sample_count` 供 UI 实时显示。

### 4.3 `keep="true"` 的关键作用

phyphox 分析模块的输入默认 `keep="false"`（读取后立即清空缓冲区）。以下缓冲区在分析模块中被读取时已全部显式配置 `keep="true"`：
- `tx_enable`：避免被读取清空后导致 `<toggle>` 控件自动弹回 `default="0"`。
- `probe_template`、`chirp_index`、`zero_pre`、`chirp_wave`、`zero_post`：保护静态模板波形不被后续读取清空。
- `mic_raw`：避免 `<count>` 计数后清空原始录音数据。

---

## 5. 采样点数量计算

### 5.1 V1 主配置（48000 Hz）

- 每毫秒采样点数：$48000 / 1000 = 48\text{ samples/ms}$
- 前置保护间隔（20 ms）：$20 \times 48 = 960$ 点
- Chirp（30 ms）：$30 \times 48 = 1440$ 点（索引 $0 \dots 1439$）
- 后置静音（50 ms）：$50 \times 48 = 2400$ 点
- 单帧总长度（100 ms）：$960 + 1440 + 2400 = 4800$ 点
- 帧重复周期：$4800 / 48000 = 0.1\text{ s} \Rightarrow 10\text{ Hz}$
- 建议单条样本（约 3 秒）理论采样点数：$3 \times 48000 = 144000$ 点（实机因启动/停止与缓冲块粒度会有小幅偏差）
- 有限缓存上限（4 秒）：$4 \times 48000 = 192000$ 点

### 5.2 44.1 kHz 降级备选对照

- 每毫秒采样点数：$44100 / 1000 = 44.1\text{ samples/ms}$
- 前置保护间隔（20 ms）：$20 \times 44.1 = 882$ 点
- Chirp（30 ms）：$30 \times 44.1 = 1323$ 点（索引 $0 \dots 1322$）
- 后置静音（50 ms）：$50 \times 44.1 = 2205$ 点
- 单帧总长度（100 ms）：$882 + 1323 + 2205 = 4410$ 点（$4410 / 44100 = 0.1\text{ s} \Rightarrow 10\text{ Hz}$）
- 4 秒有限缓存上限：$4 \times 44100 = 176400$ 点

---

## 6. 实机验证记录与待验证项（Android `AMM-AN00` / phyphox `v1.2.1`）

> **当前状态：已在 Android 真机（`AMM-AN00`，phyphox `v1.2.1`）完成核心读写与 5–10 kHz Chirp 发射/采集/导出链路验证；`v1.3.0` 精确 10.0 Hz 等间隔播放与多类别手势数据集验证待完成。**

### 6.1 已在真实设备通过的验证（样本 `G2_P01_R02`，3.320 s @ 48000 Hz）

1. **硬件采样率与缓存逻辑（验证 C）**：
   - `mic_rate = 48000 Hz` 正常初始化并持续采集，3.320 s 录得 `159,360` 个有效采样点，`NaN`/空值数为 `0`，削波数（`|x| >= 0.999`）为 `0`，原始峰值 `0.77643`，RMS `0.11845`。
2. **Chirp 发射、带通与匹配滤波同步（验证 B 核心信号）**：
   - `TX Enable` 开启前（`0.00–0.20 s`）无探测信号发射；开启后 `4.5–10.5 kHz` 带内能量占比达 `99.4%–99.9%`。
   - 完整 30 ms Hann 窗 Chirp 匹配滤波归一化互相关峰值达 `0.876`，直达径信噪比 `57.35 dB`，STFT 中可清晰观察到 5–10 kHz 线性扫频斜条纹；去背景回波包络在 `0.08–0.65 m` 目标区呈现 `3.54x` 运动对比度。
3. **数据导出与 Python 重建链路（验证 D）**：
   - 手机端导出的 ZIP 内完整包含 `Raw Audio.csv`、`Probe Template.csv`（4800 点）与 `Metadata.csv`，经 `scripts/analyze_sample.py` 成功重建标准 16-bit PCM WAV 并生成四联诊断图。

### 6.2 实测发现的 phyphox `v1.2.1` 运行时行为与待验证项

- **`phyphox v1.2.1` 帧间隔量化现象**：实测 `G2_P01_R02` 检出 26 个完整 Chirp（以及最后一个已完整含 5–10 kHz 扫频），首帧间隔为精确 `4800` 点（`100.0 ms`），后续帧间隔量化为 `AudioOutput.bufferBaseSize = 2048` 点的整数倍（`4096` 点 = `85.33 ms` 或 `6144` 点 = `128.00 ms`，中位重复率 `7.81 Hz`）。源码排查确认系 `phyphox-android v1.2.1` 在每次 Analysis 循环结束调用 `AudioOutput.play()` 时无条件将 `index` 重置为 `0` 所致（官方已在 `v1.3.0` 修复）。由于每帧仍完整包含 30 ms Chirp，Python 端按单帧匹配滤波对齐不受影响。
- **待补充的实机验证项**：
  1. 在 `phyphox v1.3.0` 上复测帧间隔是否稳定锁定为 `4800` 点（`100.0 ms / 10.0 Hz`）。
  2. 录完手势后在 `PAUSE` 前关闭 `TX Enable`（确认 `Metadata.csv` 中 `tx_enable = 0` 且录音尾部恢复静音）。
  3. 采集至少一组含 `G0`（静止）/`G1`/`G2`/`G3` 的多类别样本，对比验证各类别在 STFT 与去背景回波特征上的可分性。
