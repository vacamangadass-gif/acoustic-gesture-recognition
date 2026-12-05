# 手机声学手势识别（Acoustic Gesture Recognition）项目操作指南

本指南汇总项目当前已完成的基础设施、实机数据集与模型评估结果、后续多人扩展采集配额、目录命名规范及精确的 `uv run` 运行命令。

---

## 1. 当前项目状态与实机结果

项目已完成**手机端采集配置 + 15 条实机采集入库 + 信号处理与 80 维特征工程 + 零泄漏 LOOR 训练评估 + 课堂演示全链路**：

1. **实机数据集现状（`dataset/manifest.csv`，Android `AMM-AN00`，`phyphox v1.2.1`，`48000 Hz`）**
   - 总计 **15 条**真实录制样本：
     - `14` 条 TX-on 样本全部通过 A5 质检（`quality_ok=True`，`G0:4, G1:4, G2:3, G3:3`，`max_ncc = 0.7863–0.9316`，`SNR = 51.88–57.35 dB`，零削波与零空值）。
     - `1` 条 TX-off 对照样本 `G2_P01_R01.zip` 被 A5 质检模块正确拦截（`quality_ok=False`，`max_ncc=0.2147 < 0.45`）。
2. **模型训练与零泄漏 LOOR 评估基线（`outputs/eval/eval_summary.json`）**
   - **主模型（`StandardScaler + 线性 SVM + 80 维手工特征 + 背景扣除 + 仅训练集增强 n_aug=8`）**：3 折 LOOR 真实测试 Accuracy **`0.5714`（8/14）**，Macro-F1 **`0.4667`**，`G0` 误触发率 **`0.0000`（0%）**，批量推理延迟 **`0.222 ms`**（P95 `0.327 ms`）；已全量训练并保存至 [models/gesture_model.joblib](file:///f:/project/智能信息处理/models/gesture_model.joblib)。
   - **关键消融发现**：
     - 去掉仅训练集物理增强（`n_aug=0`）时主模型 Accuracy 降至 `0.2857`（Macro-F1 `0.1250`）。
     - 关闭静态背景扣除时 `G0` 误触发率从 `0.0000` 升至 `0.2500`。
     - 对比特征与分类器，**`k-NN + 32×32 背景扣除 STFT (stft_flat)`** 在当前 14 条实机样本上取得 **`0.7857`（11/14）准确率与 `0.7708` Macro-F1**（`G0` 误触发率 `0.0000`）。
3. **报告与可视化产物**
   - 正式期中报告：[report/midterm_report.md](file:///f:/project/智能信息处理/report/midterm_report.md)
   - 可解释性图表（`outputs/report_figures/`）：`fig1_raw_and_matched_filter.png`、`fig2_stft_and_bg_sub.png`、`fig3_handcrafted_features.png`、`fig4_four_class_comparison.png`。
   - 评估图表（`outputs/eval/`）：`confusion_matrix.png`、`ablation_comparison.png`、`failure_cases.png`。
   - 课堂演示样例（`outputs/demo/`）：`demo_prediction_G0.png`、`demo_prediction_G1.png`、`demo_prediction_G2.png`、`demo_prediction_G3.png`。

---

## 2. 后续扩充采集配额与目录规范（多人泛化）

当前 14 条有效样本均来自 `P01`。如需进一步完成任务书建议的多人泛化评估，请按以下配额补采 `P02`、`P03`：

| 类别标签 | 动作定义 | 存放目录 | 最低规模（2 人 × 10 次） | 推荐规模（3 人 × 15 次） |
|---|---|---|---:|---:|
| `G0` | 静止负类（手掌悬停不动） | `dataset/G0_static/` | `20` 条 | `45` 条 |
| `G1` | 左 → 右挥动 | `dataset/G1_left_to_right/` | `20` 条 | `45` 条 |
| `G2` | 右 → 左挥动 | `dataset/G2_right_to_left/` | `20` 条 | `45` 条 |
| `G3` | 靠近 / 远离 | `dataset/G3_approach_recede/` | `20` 条 | `45` 条 |
| **合计** | 4 类完整多参与者数据集 | `dataset/` | **80 条** | **180 条** |

- 文件命名规范：`<类别>_<参与者>_<轮次>.zip`（例如 `G1_P02_R01.zip`），放入对应子目录后切勿超过 4 秒录制上限。
- 推荐将手机端 `phyphox` 升级至 **`v1.3.0`** 以锁定 10.0 Hz（4800 点）均匀帧间隔（现有 Python 代码已同时兼容 `v1.2.1` 与 `v1.3.0`）。

---

## 3. 精确 `uv run` 运行与课堂演示命令

以下所有命令均在 `f:\project\智能信息处理` 目录下通过 Windows PowerShell 执行：

### 3.1 数据导入、WAV 重建与 A5 质检

```powershell
uv run python scripts/ingest_dataset.py --dataset-dir dataset --wav-dir dataset_wav
```

### 3.2 生成 4 张报告可解释性图表（`fig1`–`fig4`）

```powershell
uv run python scripts/generate_figures.py --zip dataset/G2_right_to_left/G2_P01_R02.zip --dataset-dir dataset --out-dir outputs/report_figures
```

### 3.3 运行训练、消融与评估

- **单参与者阶段（留一轮次 LOOR + 仅训练集 8 倍物理增强）**：

```powershell
uv run python scripts/train_eval.py --dataset-dir dataset --out-dir outputs/eval --model-out models/gesture_model.joblib --split-mode loor --n-aug 8
```

- **多参与者阶段（自动选择 `participant` 或指定 `both`）**：

```powershell
uv run python scripts/train_eval.py --dataset-dir dataset --out-dir outputs/eval --model-out models/gesture_model.joblib --split-mode participant --n-aug 8
```

- **一键全流程编排（导入 → 生图 → 自动评估训练）**：

```powershell
uv run python scripts/run_pipeline.py --split-mode auto
```

### 3.4 课堂实时/离线演示命令（`demo_predict.py`）

- **对 `.zip` 预测并保存/弹出 4 联实时展示图**：

```powershell
uv run python scripts/demo_predict.py dataset/G2_right_to_left/G2_P01_R02.zip --model models/gesture_model.joblib --out-png outputs/demo/demo_prediction_G2.png --show
```

- **分别验证 `G0 / G1 / G2 / G3` 样本（不弹窗，仅保存 PNG）**：

```powershell
uv run python scripts/demo_predict.py dataset/G0_static/G0_P01_R01.zip --model models/gesture_model.joblib --out-png outputs/demo/demo_prediction_G0.png
uv run python scripts/demo_predict.py dataset/G1_left_to_right/G1_P01_R01.zip --model models/gesture_model.joblib --out-png outputs/demo/demo_prediction_G1.png
uv run python scripts/demo_predict.py dataset/G2_right_to_left/G2_P01_R02.zip --model models/gesture_model.joblib --out-png outputs/demo/demo_prediction_G2.png
uv run python scripts/demo_predict.py dataset/G3_approach_recede/G3_P01_R01.zip --model models/gesture_model.joblib --out-png outputs/demo/demo_prediction_G3.png
```

- **对 `.wav` 输入预测**（若模型文件不存在则自动进入 `signal-inspection` 模式）：

```powershell
uv run python scripts/demo_predict.py dataset_wav/G2_right_to_left/G2_P01_R02.wav --model models/gesture_model.joblib --out-png outputs/demo/demo_result.png
```

### 3.5 运行自动化测试套件

```powershell
uv run pytest -v
```
