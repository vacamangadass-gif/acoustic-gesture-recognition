# 基于手机主动声学帧的近场手势识别系统（智能信息处理期中课程设计）

本仓库为《智能信息处理》期中课程设计完整可运行工程，采用单台智能手机扬声器周期发射 **5–10 kHz** 线性调频（Chirp）探测帧，麦克风以 **48 kHz** 同步接收近场反射回波，完成自动质检、匹配滤波帧同步、STFT 跨帧中值静态背景扣除、80 维物理特征与 `32×32` 时频表征提取、防泄漏 3 折留一轮次（LOOR）交叉验证及课堂实时预测演示。

## 目录结构

```text
├── phyphox_acoustic_gesture_v1/      # 手机端 phyphox 采集配置、设计说明与二维码
├── dataset/                          # 按 G0–G3 分类归档的实机采集数据与 manifest.csv
├── src/acoustic_gesture_recognition/ # 核心信号处理、特征工程、物理增强、分类与评估包
├── scripts/                          # 数据导入、训练评估、一键复现、画图与课堂演示脚本
├── tests/                            # 端到端流水线与防泄漏自动化测试
├── models/                           # 已训练保存的模型权重 (gesture_model.joblib)
├── outputs/                          # 原理图 (report_figures)、评估消融图 (eval) 与演示图 (demo)
├── report/                           # 期中课程设计报告 (midterm_report.md)
├── presentation/acoustic_gesture_midterm/  # 汇报 PPT 与 PPTD 工程 (deck.pptx / deck.pptd)
├── PROJECT_GUIDE.md                  # 详细模块与复现操作指南
└── 手机声学手势识别-期中课程设计.pdf   # 课程设计任务书
```

## 组员本地快速运行指南

环境依赖 [uv](https://docs.astral.sh/uv/)（推荐，Python 3.12+）：

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/vacamangadass-gif/acoustic-gesture-recognition.git
cd acoustic-gesture-recognition
uv sync

# 2. 一键运行课堂演示预测（支持 phyphox ZIP 或 WAV）
uv run python scripts/demo_predict.py dataset/G2_right_to_left/G2_P01_R02.zip

# 3. 完整复现数据导入、特征提取、3 折 LOOR 评测与全部报告图表
uv run python scripts/run_pipeline.py

# 4. 运行自动化单元测试与防泄漏校验
uv run pytest -v
```

## 核心文档与汇报材料

- **期中设计报告**：[report/midterm_report.md](report/midterm_report.md)
- **汇报演示文稿（PPTX）**：[presentation/acoustic_gesture_midterm/deck.pptx](presentation/acoustic_gesture_midterm/deck.pptx)
- **复现指南**：[PROJECT_GUIDE.md](PROJECT_GUIDE.md)
