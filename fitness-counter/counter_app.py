"""健身动作计数器 —— 主应用

基于 Ultralytics YOLO Pose，对图片 / 视频 / 摄像头中的人体做深蹲或俯卧撑计数。

用法示例（需在 ultralytics 仓库根目录运行，避免同名目录遮蔽）：
    # 单张图片
    python fitness_counter/counter_app.py --source demo/squat.jpg --exercise squat --save
    # 视频文件
    python fitness_counter/counter_app.py --source demo/squat.mp4 --exercise squat --save
    # 摄像头实时
    python fitness_counter/counter_app.py --source 0 --exercise pushup --show
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from ultralytics import YOLO

# 保证从任意目录运行时都能 import 同目录的 pose_utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_utils import RepCounter, SKELETON, joint_angle  # noqa: E402


# 画面配色（BGR）
COLOR_PANEL = (40, 40, 40)
COLOR_ACCENT = (0, 200, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_DOWN = (0, 0, 255)
COLOR_UP = (0, 200, 0)


def draw_hud(img, counter, angle, fps=None):
    """在画面上叠加计数、状态、角度信息面板。"""
    h, w = img.shape[:2]
    panel_h = 92
    cv2.rectangle(img, (0, 0), (w, panel_h), COLOR_PANEL, -1)

    cv2.putText(img, f"{counter.exercise.upper()} COUNTER", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ACCENT, 2)
    cv2.putText(img, f"REPS: {counter.count}", (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_TEXT, 2)

    state_color = COLOR_DOWN if counter.state == "down" else COLOR_UP
    cv2.putText(img, f"STATE: {counter.state.upper()}", (w // 2, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

    if angle is not None:
        cv2.putText(img, f"ANGLE: {angle:.1f} deg", (w // 2, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2)
        # 角度进度条：把 60~180° 映射到 0~100%
        bar_x, bar_y, bar_w = w // 2, 78, min(260, w // 2 - 20)
        ratio = max(0.0, min(1.0, (angle - 60.0) / 120.0))
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + 6),
                      (90, 90, 90), -1)
        cv2.rectangle(img, (bar_x, bar_y),
                      (bar_x + int(bar_w * ratio), bar_y + 6),
                      COLOR_ACCENT, -1)
    if fps is not None:
        cv2.putText(img, f"FPS: {fps:.0f}", (w - 120, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1)
    return img


def draw_angle_marker(img, kps, triple, angle):
    """在关节处画出角度数值标记。"""
    if triple is None or angle is None:
        return img
    _, b = triple[0], triple[1]
    x, y = int(kps[b][0]), int(kps[b][1])
    cv2.circle(img, (x, y), 8, COLOR_ACCENT, -1)
    cv2.putText(img, f"{angle:.0f}", (x + 10, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ACCENT, 2)
    return img


def process_frame(frame, model, counter, device="cpu", conf=0.5):
    """对单帧做姿态估计 + 计数，返回 (标注帧, 角度)。"""
    results = model(frame, device=device, conf=conf, verbose=False)
    result = results[0]
    angle = None
    triple = None

    if result.keypoints is not None and len(result.keypoints) > 0:
        # 取置信度最高（面积最大 / 排最前）的一个人
        kps = result.keypoints.xy[0].cpu().numpy()
        confs = result.keypoints.conf[0].cpu().numpy()
        _, _, angle, triple = counter.update(kps, confs)

    # 用 YOLO 自带 plotted 骨架图作为底图
    annotated = result.plot() if hasattr(result, "plot") else frame.copy()
    if triple is not None:
        annotated = draw_angle_marker(annotated, kps, triple, angle)
    draw_hud(annotated, counter, angle)
    return annotated, angle


def imread_unicode(path):
    """支持中文路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """支持中文路径的图片保存。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def run_image(args, model, counter):
    img = imread_unicode(args.source)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {args.source}")
    annotated, angle = process_frame(img, model, counter, args.device, args.conf)
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "demo", "result_image.jpg")
    imwrite_unicode(out, annotated)
    print(f"[RESULT] 计数={counter.count} 状态={counter.state} 角度={angle}")
    print(f"[SAVED] {out}")
    if args.show:
        cv2.imshow("Fitness Counter", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return counter.count


def run_video(args, model, counter):
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频/摄像头: {args.source}")

    is_camera = args.source.isdigit()
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    out = args.output
    if not is_camera and out:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out, fourcc, fps_in, (w, h))

    frame_idx = 0
    t0 = time.time()
    last_angle = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, last_angle = process_frame(
            frame, model, counter, args.device, args.conf)
        frame_idx += 1
        fps = frame_idx / max(1e-6, time.time() - t0)

        if writer is not None:
            writer.write(annotated)
        if args.show:
            cv2.imshow("Fitness Counter", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if frame_idx % 30 == 0:
            print(f"  frame {frame_idx}  reps={counter.count}  "
                  f"state={counter.state}  angle={last_angle}")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[RESULT] 总帧数={frame_idx} 完成次数={counter.count} "
          f"平均FPS={fps:.1f}")
    if out and not is_camera:
        print(f"[SAVED] {out}")
    return counter.count


def main():
    parser = argparse.ArgumentParser(description="健身动作计数器（深蹲/俯卧撑）")
    parser.add_argument("--source", default="0",
                        help="图片/视频路径，或摄像头编号（默认 0）")
    parser.add_argument("--exercise", choices=["squat", "pushup"],
                        default="squat", help="动作类型")
    parser.add_argument("--model", default="yolov8n-pose.pt",
                        help="YOLO Pose 权重")
    parser.add_argument("--device", default="cpu", help="cpu 或 0（GPU）")
    parser.add_argument("--conf", type=float, default=0.5, help="检测置信度")
    parser.add_argument("--output", default=None, help="输出图片/视频路径")
    parser.add_argument("--save", action="store_true", help="保存结果到 demo 目录")
    parser.add_argument("--show", action="store_true", help="实时显示窗口")
    args = parser.parse_args()

    # 阈值设置：深蹲和俯卧撑的关节角度范围不同
    if args.exercise == "squat":
        counter = RepCounter("squat", down_angle=135, up_angle=162)
    else:
        counter = RepCounter("pushup", down_angle=120, up_angle=165)

    model = YOLO(args.model)

    src = str(args.source)
    is_image = src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    is_camera = src.isdigit()

    if args.save and not args.output:
        demo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo")
        os.makedirs(demo_dir, exist_ok=True)
        if is_image:
            args.output = os.path.join(demo_dir, "result_image.jpg")
        elif not is_camera:
            args.output = os.path.join(demo_dir, "result_video.mp4")

    if is_image:
        run_image(args, model, counter)
    else:
        run_video(args, model, counter)


if __name__ == "__main__":
    main()
