"""状态机单元测试：用合成关键点序列验证深蹲/俯卧撑计数逻辑。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_utils import RepCounter, joint_angle, squat_angle  # noqa: E402

import numpy as np  # noqa: E402


def make_kps(hip, knee, ankle, shoulder=None, elbow=None, wrist=None):
    """构造 17 点关键点，其余点置于画面外并给低置信度。"""
    kps = np.full((17, 2), -100.0)
    conf = np.full(17, 0.1)
    kps[11], kps[13], kps[15] = hip, knee, ankle
    conf[11] = conf[13] = conf[15] = 0.95
    if shoulder is not None:
        kps[5], kps[7], kps[9] = shoulder, elbow, wrist
        conf[5] = conf[7] = conf[9] = 0.95
    return kps, conf


def test_squat():
    """站(180) -> 蹲(80) -> 站(180) -> 蹲(80) -> 站(180) = 2 次"""
    c = RepCounter("squat", down_angle=100, up_angle=160, smooth=1)
    # 站立：hip 在 knee 正上方（与 ankle 反向）
    stand = ((0, 100), (0, 0), (0, -100))
    # 深蹲：hip 移到 knee 侧前方（夹角变小）
    squat = ((95, 10), (0, 0), (0, -100))
    seq = [stand, squat, squat, stand, stand, squat, squat, stand]
    for hip, knee, ankle in seq:
        kps, conf = make_kps(hip, knee, ankle)
        c.update(kps, conf)
    print(f"[深蹲测试] count={c.count} state={c.state} 期望=2")
    assert c.count == 2, f"深蹲计数错误: {c.count}"
    print("[PASS] 深蹲计数正确")


def test_jitter():
    """临界角度附近抖动不应误计"""
    c = RepCounter("squat", down_angle=100, up_angle=160, smooth=1)
    # 在 100~160 之间来回抖动，不应计数
    jitter = [((0, 100), (0, 0), (0, -100)),   # 180
              ((70, 70), (0, 0), (0, -100)),   # ~135
              ((0, 100), (0, 0), (0, -100)),   # 180
              ((70, 70), (0, 0), (0, -100))]
    for hip, knee, ankle in jitter:
        kps, conf = make_kps(hip, knee, ankle)
        c.update(kps, conf)
    print(f"[抖动测试] count={c.count} 期望=0")
    assert c.count == 0, f"抖动误计: {c.count}"
    print("[PASS] 抖动未误计")


def test_angle():
    """角度计算基本校验"""
    a = joint_angle((0, 100), (0, 0), (0, -100))
    b = joint_angle((100, 0), (0, 0), (0, -100))
    print(f"[角度校验] 直线={a:.1f} 直角={b:.1f} 期望=180/90")
    assert abs(a - 180) < 0.1 and abs(b - 90) < 0.1
    print("[PASS] 角度计算正确")


if __name__ == "__main__":
    test_angle()
    test_squat()
    test_jitter()
    print("\n全部单元测试通过")
