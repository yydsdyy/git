"""健身动作计数核心模块

基于 YOLO Pose 输出的 17 个 COCO 关键点，计算关节角度，
通过状态机判断深蹲 / 俯卧撑的完成次数。

COCO 关键点索引:
    0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
    5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow,
    9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
    13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
"""

import math

# 关键点索引常量
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# 骨架连线（用于可视化）
SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def joint_angle(a, b, c):
    """计算三点夹角，b 为关节顶点，返回角度（0~180）。"""
    ax, ay = a
    bx, by = b
    cx, cy = c
    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by
    dot = v1x * v2x + v1y * v2y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_theta = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_theta))


def side_angle(kps, confs, joint_a, joint_b, joint_c, min_conf=0.3):
    """取左右两侧中置信度较高且有效的一侧计算角度。

    kps: (17, 2) 关键点坐标
    confs: (17,) 关键点置信度
    返回 (角度, 使用的三对关键点索引) 或 (None, None)
    """
    candidates = []
    for triple in ((joint_a[0], joint_b[0], joint_c[0]),
                   (joint_a[1], joint_b[1], joint_c[1])):
        if min(confs[i] for i in triple) >= min_conf:
            ang = joint_angle(kps[triple[0]], kps[triple[1]], kps[triple[2]])
            if ang is not None:
                score = sum(confs[i] for i in triple) / 3.0
                candidates.append((score, ang, triple))
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, ang, triple = candidates[0]
    return ang, triple


def squat_angle(kps, confs, min_conf=0.3):
    """深蹲角度：髋-膝-踝夹角。站立时接近 180°，下蹲时变小。"""
    return side_angle(kps, confs, (L_HIP, R_HIP), (L_KNEE, R_KNEE),
                      (L_ANKLE, R_ANKLE), min_conf)


def pushup_angle(kps, confs, min_conf=0.3):
    """俯卧撑角度：肩-肘-腕夹角。撑起时接近 180°，下降时变小。"""
    return side_angle(kps, confs, (L_SHOULDER, R_SHOULDER),
                      (L_ELBOW, R_ELBOW), (L_WRIST, R_WRIST), min_conf)


class RepCounter:
    """动作次数状态机

    采用滞回阈值（down_angle / up_angle）防止在临界角度附近反复计数。
    深蹲：角度从大变小越过 down_angle 视为下蹲到底，再回升越过 up_angle 计 1 次。
    俯卧撑：同理，角度变小为下降，回升为撑起。
    """

    def __init__(self, exercise="squat", down_angle=100.0, up_angle=160.0,
                 min_conf=0.3, smooth=3):
        self.exercise = exercise
        self.down_angle = down_angle
        self.up_angle = up_angle
        self.min_conf = min_conf
        self.smooth = smooth
        self.count = 0
        self.state = "up"          # up / down
        self._angle_history = []

    def _angle_fn(self):
        return squat_angle if self.exercise == "squat" else pushup_angle

    def update(self, kps, confs):
        """输入单人关键点，返回 (count, state, angle, triple)。

        triple 为当前使用的关节索引，用于可视化；无有效姿态时 angle 为 None。
        """
        ang, triple = self._angle_fn()(kps, confs, self.min_conf)
        if ang is None:
            return self.count, self.state, None, None

        # 滑动平均平滑角度，抑制抖动
        self._angle_history.append(ang)
        if len(self._angle_history) > self.smooth:
            self._angle_history.pop(0)
        ang_s = sum(self._angle_history) / len(self._angle_history)

        if self.state == "up" and ang_s <= self.down_angle:
            self.state = "down"
        elif self.state == "down" and ang_s >= self.up_angle:
            self.state = "up"
            self.count += 1

        return self.count, self.state, ang_s, triple

    def reset(self):
        self.count = 0
        self.state = "up"
        self._angle_history = []
