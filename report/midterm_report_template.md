# 基于手机扬声器—麦克风主动声学帧的近场手势识别系统（期中课程设计报告）

> **说明**：本文件已同步最新实机评估结果，与正式提交报告 [midterm_report.md](file:///f:/project/智能信息处理/report/midterm_report.md) 保持完全一致（零占位符）。如需补充多人多轮扩展数据集，只需将新 `.zip` 放入 `dataset/` 并运行 `uv run python scripts/run_pipeline.py --split-mode auto`。

---

## 摘要

本课题针对无外接传感器条件下的普通智能手机近场手势感知问题，设计并实现了一套基于“扬声器发射已知线性调频（Chirp）探测帧—内置麦克风同步录回反射回波”的主动声学手势识别系统。系统以 `phyphox` 作为移动端采集前端，以固定 **48 kHz 单声道** 周期性发射 **5–10 kHz** Hann 窗加权线性 Chirp 探测帧（20 ms 前置保护 + 30 ms Chirp + 50 ms 后置静音，总长 100 ms / 10 Hz，数字振幅 0.15），并在 Python 端构建了完整的数据导入质检、带通滤波、匹配滤波帧同步、时频分析（STFT）、静态背景扣除、80 维物理可解释特征工程、无泄漏留一轮次（LOOR）评估与课堂预测演示全链路。

在 Android 真机（`AMM-AN00`，`phyphox v1.2.1`）实测中，共采集 15 条真实录音，自动质检模块准确拦截了 1 条未开发射的对照组样本 `G2_P01_R01`（`|NCC|=0.2147 < 0.45`），其余 14 条发射开启样本（`G0:4, G1:4, G2:3, G3:3`）全部通过质检（`|NCC| = 0.7863–0.9316`，直达径信噪比 `51.88–57.35 dB`）。在严格隔离的 3 折分层留一轮次（LOOR）真实测试中，主模型（`StandardScaler + 线性 SVM + 80 维手工特征 + 背景扣除 + 仅训练集物理增强 n_aug=8`）达到 **`0.5714`（8/14）** 准确率、**`0.4667`** 宏平均 F1 与 **`0.0000`（0%）`G0` 静止误触发率**（批量推理延迟均值 `0.222 ms`）；对比消融中，**`k-NN + 32×32 背景扣除 STFT`** 取得 **`0.7857`（11/14）准确率与 `0.7708` 宏平均 F1**（`G0` 误触发率仍为 `0.0000`）。

---

## 一、系统与数据帧设计（评分占比：20%）

### 1.1 任务目标与固定场景边界

- **硬件链路**：单台 Android 智能手机（实机型号 `AMM-AN00`），仅使用机身内置扬声器与主麦克风。
- **摆位与环境**：桌面固定支架，手掌距手机 **15–50 cm**，媒体音量固定约 **30%**，安静室内环境。
- **采集时长**：单条样本控制在 **2.8–3.9 秒**（`mic_raw` 有限缓存上限 4.0 s / 192,000 点）。

### 1.2 识别类别与真实数据集（G0–G3）

| 类别编号 | 类别名称 | 存放目录 | 实采总条数 | 质检通过数 |
|---|---|---|---:|---:|
| `G0` | 静止负类（Static） | `dataset/G0_static/` | 4 | **4** (`R01–R04`) |
| `G1` | 左 → 右挥动（Left-to-Right） | `dataset/G1_left_to_right/` | 4 | **4** (`R01–R04`) |
| `G2` | 右 → 左挥动（Right-to-Left） | `dataset/G2_right_to_left/` | 4 | **3** (`R02–R04`，`R01` 为 TX-off) |
| `G3` | 靠近 / 远离（Approach/Recede） | `dataset/G3_approach_recede/` | 3 | **3** (`R01–R03`) |
| **合计** | 4 类实机采集数据集（参与者 `P01`） | `dataset/` | **15** | **14**（1 条 TX-off 拦截） |

### 1.3 声学探测帧与实机 `v1.2.1` 发现

- 单帧结构：`20 ms (960) zero_pre + 30 ms (1440) 5–10 kHz Hann Chirp (A=0.15) + 50 ms (2400) zero_post = 4800 点 (100 ms / 10 Hz)`。
- 实机 `phyphox v1.2.1` 存在 `AudioOutput.bufferBaseSize=2048` 引起的 `4096/6144` 点帧间隔量化现象（`v1.3.0` 已修复）；Python 端采用逐帧匹配滤波检峰而非定长硬切，天然兼容两代版本。
- `preprocess.py` 对 `win_energy` 施加 `0.05 * max + 1e-9` 下界保护并限幅 `max_ncc` 至 `[0, 1]`，14 条 TX-on 样本实测 `max_ncc = 0.7863–0.9316`、`SNR = 51.88–57.35 dB`、`clip_count = 0`、`skipped_invalid = 0`。

---

## 二、信号处理与特征工程（评分占比：25%）

1. **B1–B5 预处理链路**：去直流 + 4 阶零相位 `4.5–10.5 kHz` Butterworth 带通 → 30 ms Chirp 匹配滤波与 Hilbert 解析包络帧同步 → 逐帧 STFT 切片（`[-5 ms, +25 ms]`） → 帧间中值静态背景扣除与 `0.03–1.00 m` 回波距离-时间图 → `(32, 32)` 双线性缩放 STFT 及 80 维手工特征。
2. **80 维物理手工特征**：7 路逐帧序列（PDF 第 8 页 `frame_energy`、`spectral_centroid_hz`、`peak_freq_shift_hz`、`band_delta_energy`、`pos_neg_shift_ratio` + `hand_echo_rms`、`hand_echo_range_m`）× 9 维统计（含早/中/晚均值与 `early_minus_late`）+ 3 维全局质量指标 + 8 维径向/时序质心分布特征 + 6 维三子带 Delta-STFT 特征。
3. **可解释性实机图表**：
   - ![Fig 1 Raw Waveform and Matched Filter](../outputs/report_figures/fig1_raw_and_matched_filter.png)
   - ![Fig 2 STFT and Background Subtraction](../outputs/report_figures/fig2_stft_and_bg_sub.png)
   - ![Fig 3 Handcrafted Features](../outputs/report_figures/fig3_handcrafted_features.png)
   - ![Fig 4 Four-Class Real Comparison](../outputs/report_figures/fig4_four_class_comparison.png)

---

## 三、分类模型与评估结果（评分占比：30%）

### 3.1 零泄漏 LOOR 评估与主模型混淆矩阵（N=14，`n_aug=8`）

- 3 折分层留一轮次（LOOR）仅在 14 条真实录制 ID 上划分 `train_real` 与 `test_real`（`zero_sample_overlap=True`、`zero_parent_overlap=True`），物理增强仅作用于每折 `train_real`，测试严格仅评估原始真实录音。
- **主模型（`SVM + handcrafted + bg_sub=True + n_aug=8`）**：Accuracy **`0.5714` (8/14)**，Macro-F1 **`0.4667`**，`G0` 误触发率 **`0.0000`**，推理延迟均值 **`0.222 ms`**（P95 **`0.327 ms`**）。

| 真实 \ 预测 | `G0` | `G1` | `G2` | `G3` | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G0` | **4** | 0 | 0 | 0 | 0.6667 | **1.0000** | **0.8000** | 4 |
| `G1` | 0 | **3** | 0 | 1 | 0.6000 | 0.7500 | 0.6667 | 4 |
| `G2` | 1 | 1 | **1** | 0 | 0.5000 | 0.3333 | 0.4000 | 3 |
| `G3` | 1 | 1 | 1 | **0** | 0.0000 | 0.0000 | 0.0000 | 3 |

![Confusion Matrix](../outputs/eval/confusion_matrix.png)

### 3.2 三组消融对照（LOOR 真实测试集，N=14）

| 模型名称 | 分类器 | 特征 | 背景扣除 | `n_aug` | Accuracy | Macro-F1 | `G0` 误触发率 | 延迟均值 (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `svm_handcrafted_bg_on`（主模型） | `SVM` | `handcrafted` | 开启 | `8` | 0.5714 | 0.4667 | **0.0000** | **0.222** |
| `svm_handcrafted_bg_off`（消融 1） | `SVM` | `handcrafted` | 关闭 | `8` | 0.5714 | 0.5042 | **0.2500** | 0.200 |
| `knn_handcrafted_bg_on`（消融 2） | `k-NN` | `handcrafted` | 开启 | `8` | 0.5714 | 0.5208 | 0.2500 | 0.258 |
| `svm_stft_flat_bg_on`（消融 2） | `SVM` | `stft_flat` | 开启 | `8` | 0.5714 | 0.4901 | **0.0000** | 0.232 |
| **`knn_stft_flat_bg_on`（消融 2 最优）** | **`k-NN`** | **`stft_flat`** | **开启** | **`8`** | **0.7857** | **0.7708** | **0.0000** | 8.469 |
| `svm_handcrafted_bg_on_aug0`（消融 3） | `SVM` | `handcrafted` | 开启 | `0` | 0.2857 | 0.1250 | **0.0000** | 0.225 |

![Ablation Comparison](../outputs/eval/ablation_comparison.png)

### 3.3 失败样本误差分析

主模型 6 个误分类样本（`G2_P01_R02->G1`、`G3_P01_R02->G1`、`G1_P01_R01->G3`、`G3_P01_R01->G2`、`G2_P01_R04->G0`、`G3_P01_R03->G0`）主要受限于单人小样本下每类仅 2–3 条训练母本、`phyphox v1.2.1` 4096/6144 帧间隔量化导致的时序分段漂移、以及低幅度动态样本被 `static_threshold=0.325` 保守拒识为 `G0`。

![Failure Cases](../outputs/eval/failure_cases.png)

---

## 四、复现性、课堂演示与系统边界（评分占比：25%）

1. **课堂演示输出（`models/gesture_model.joblib`）**：4 类实机测试样本全部预测正确（`G0: 0.904`, `G1: 0.918`, `G2: 0.919`, `G3: 0.918`），端到端耗时 `56.70–78.99 ms`。
   - ![Classroom Demo Prediction G2](../outputs/demo/demo_prediction_G2.png)
2. **复现命令**：详见 [PROJECT_GUIDE.md](file:///f:/project/智能信息处理/PROJECT_GUIDE.md)。
3. **系统边界**：当前模型在单参与者 `P01`、14 条有效录音上验证，后续扩充至多人（`P02`、`P03`）135–180 条并升级至 `phyphox v1.3.0` 后，可使用 `--split-mode participant` 验证跨人泛化。
