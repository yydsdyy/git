"""生成健身动作计数器演示视频

把站立图与深蹲图交替拼接成一段模拟深蹲训练的视频，
用 counter_app 的姿态估计与计数逻辑逐帧处理，输出带标注的结果视频。
这样无需摄像头即可演示“站→蹲→站”的完整计数过程。
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from counter_app import process_frame, imread_unicode, imwrite_unicode  # noqa: E402
from pose_utils import RepCounter  # noqa: E402
from ultralytics import YOLO  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, "demo")


def fit_to_canvas(img, size):
    """等比缩放并居中填充到目标尺寸 (w, h)。"""
    tw, th = size
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((th, tw, 3), 60, dtype=np.uint8)
    x = (tw - nw) // 2
    y = (th - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def main():
    stand = imread_unicode(os.path.join(DEMO, "standing_full.jpg"))
    squat = imread_unicode(os.path.join(DEMO, "squat_4164464.jpg"))
    if stand is None or squat is None:
        raise FileNotFoundError("演示素材缺失")

    size = (640, 640)
    stand = fit_to_canvas(stand, size)
    squat = fit_to_canvas(squat, size)

    # 动作序列：站2s -> 蹲2s -> 站2s -> 蹲2s -> 站2s，模拟 2 次深蹲
    fps = 10
    seg = 2 * fps
    phases = [("stand", seg), ("squat", seg), ("stand", seg),
              ("squat", seg), ("stand", seg)]

    model = YOLO("yolov8n-pose.pt")
    counter = RepCounter("squat", down_angle=135, up_angle=162)

    out_path = os.path.join(DEMO, "squat_demo_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, size)

    # 同时保存几个关键帧
    keyframes = {}
    frame_idx = 0
    log = []
    for name, n in phases:
        base = stand if name == "stand" else squat
        for _ in range(n):
            annotated, angle = process_frame(
                base.copy(), model, counter, device="cpu", conf=0.5)
            writer.write(annotated)
            # 记录每阶段首帧角度
            if name not in keyframes:
                keyframes[name] = annotated.copy()
            log.append((frame_idx, name, round(angle, 1) if angle else None,
                        counter.count, counter.state))
            frame_idx += 1

    writer.release()

    # 保存关键帧图片
    imwrite_unicode(os.path.join(DEMO, "demo_stand.jpg"), keyframes["stand"])
    imwrite_unicode(os.path.join(DEMO, "demo_squat.jpg"), keyframes["squat"])

    print(f"[RESULT] 视频总帧数={frame_idx} 最终计数={counter.count}")
    print(f"[SAVED] {out_path}")
    print("\n阶段首帧角度记录:")
    for name in ("stand", "squat"):
        rec = next(r for r in log if r[1] == name)
        print(f"  {name}: angle={rec[2]} count={rec[3]} state={rec[4]}")
    # 打印计数变化点
    changes = [log[i] for i in range(1, len(log)) if log[i][3] != log[i - 1][3]]
    print("计数变化点:", [(c[0], c[1], c[3]) for c in changes])


if __name__ == "__main__":
    main()
