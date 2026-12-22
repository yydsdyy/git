# 健身动作计数器（基于 Ultralytics YOLO Pose）

> 本项目为计算机视觉课程设计的功能扩展部分。完整的实验报告见上一层目录的
> `计算机视觉实验报告.docx`。基础开源项目：https://github.com/ultralytics/ultralytics

这是一个在 Ultralytics YOLO 开源项目基础上自主开发的小型应用。它利用 YOLO Pose
输出的 17 个人体关键点，计算关节角度，通过**状态机 + 滞回阈值**自动统计深蹲 /
俯卧撑的完成次数，并在画面上实时显示骨架、关键角度、动作状态和累计数。

## 一、功能特点

- **姿态估计**：调用 YOLO Pose（`yolov8n-pose.pt`）检测人体 17 个关键点
- **角度计算**：深蹲用髋-膝-踝夹角，俯卧撑用肩-肘-腕夹角，自动选取置信度较高的一侧
- **智能计数**：滞回阈值状态机（下蹲/下降 → 站起/撑起 计 1 次），带角度滑动平均平滑，抑制抖动误计
- **多输入源**：支持图片、视频文件、摄像头实时画面
- **实时可视化**：HUD 面板显示计数、状态、角度和进度条，关节处标注实时角度

## 二、文件结构

```
fitness_counter/
├── pose_utils.py      # 核心模块：关键点索引、角度计算、RepCounter 状态机
├── counter_app.py     # 主应用：图片/视频/摄像头推理与可视化
├── make_demo.py       # 演示视频生成脚本（站立图+深蹲图合成）
├── test_counter.py    # 状态机单元测试
├── README.md          # 本文档
└── demo/              # 演示素材与结果
    ├── standing_full.jpg      # 站立素材
    ├── squat_4164464.jpg      # 深蹲素材
    ├── squat_demo_result.mp4  # 计数演示视频（站→蹲×2）
    ├── demo_stand.jpg / demo_squat.jpg / demo_frame45.jpg  # 演示关键帧
    └── result_image.jpg       # 单图检测标注结果
```

## 三、环境要求

- Python 3.8+，PyTorch，OpenCV，Ultralytics
- 依赖基础项目：先克隆 `https://github.com/ultralytics/ultralytics`，在其虚拟环境中
  `pip install -e .` 安装 ultralytics 后即可运行本应用
- 本机验证环境：Python 3.13 / PyTorch 2.16.0 / ultralytics 8.4.253 / OpenCV 5.1.0

## 四、使用方法

> 在 `ultralytics` 仓库根目录运行以下命令（把本目录的 5 个 `.py` 文件与 `demo/`
> 放到该目录下，或直接以本目录为工作目录并保证 ultralytics 可导入）。

```powershell
# 激活 ultralytics 项目的虚拟环境
.\.venv\Scripts\activate

# 1) 单张图片检测
python counter_app.py --source demo/squat_4164464.jpg --exercise squat --save

# 2) 视频文件计数
python counter_app.py --source demo/squat_demo_result.mp4 --exercise squat --save

# 3) 摄像头实时计数（按 q 退出窗口）
python counter_app.py --source 0 --exercise pushup --show

# 4) 运行状态机单元测试
python test_counter.py

# 5) 重新生成演示视频
python make_demo.py
```

### 主要参数

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--source` | 图片/视频路径，或摄像头编号 | `0` |
| `--exercise` | 动作类型：`squat` / `pushup` | `squat` |
| `--model` | YOLO Pose 权重 | `yolov8n-pose.pt` |
| `--device` | `cpu` 或 GPU 编号 `0` | `cpu` |
| `--conf` | 关键点检测置信度 | `0.5` |
| `--save` | 保存结果到 `demo/` | 关 |
| `--show` | 显示实时窗口 | 关 |

## 五、核心原理

1. **关键点提取**：YOLO Pose 输出 17 个 COCO 格式关键点，每个点含 (x, y) 与置信度。
2. **关节角度**：以关节为顶点，计算两段肢体向量的夹角（0°~180°）。
   - 深蹲：髋(11/12) - 膝(13/14) - 踝(15/16)。站立约 170°，下蹲变小。
   - 俯卧撑：肩(5/6) - 肘(7/8) - 腕(9/10)。撑起约 165°，下降变小。
3. **计数状态机**：
   - 初始 `up` 状态；角度 ≤ 下蹲阈值（深蹲 135°）→ 切换到 `down`；
   - `down` 状态下角度 ≥ 站起阈值（162°）→ 回到 `up` 且计数 +1。
   - 两个阈值之间形成滞回区，避免临界角度反复横跳导致误计。
4. **平滑处理**：对角度做滑动平均（默认 3 帧），进一步抑制抖动。

## 六、实验结果

- 单元测试：角度计算、深蹲 2 次计数、临界抖动不误计 —— 全部通过。
- 演示视频（站立/深蹲交替 5 段共 100 帧）：在第 42、82 帧各完成 1 次计数，
  最终 **REPS = 2**，与预期的 2 次深蹲一致。
- 单图检测：深蹲图标注出 114° 膝关节角度与骨架，HUD 显示正常。
- 俯卧撑模式：撑起姿态识别到 128.4° 肘关节角度，骨架与 HUD 显示正常（见 `demo/result_pushup.jpg`）。

## 七、可扩展方向

- 增加更多动作（开合跳、弓步蹲、平板支撑计时）
- 动作规范性判定（膝盖内扣、下蹲深度不足预警）
- 接入语音播报与训练组数/计时管理
- 多人同时计数与追踪
