
import mujoco
import numpy as np
import cv2
import time

# ==========================
# 1. 初始化仿真环境
# ==========================

model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene_pick.xml"
)

data = mujoco.MjData(model)

if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)

# 初始化红色方块
adr = int(model.joint("cube_joint").qposadr[0])
data.qpos[adr:adr + 7] = [
    0.5, 0, 0.025, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

hand_id = model.body("hand").id

# TCP 相对于手掌原点的局部坐标
tcp_offset = np.array([0.0, 0.0, 0.1034])

# 保持初始夹爪朝下的姿态
target_rotation = (
    data.xmat[hand_id].reshape(3, 3).copy()
)

def get_tcp(d):
    R = d.xmat[hand_id].reshape(3, 3)

    return d.xpos[hand_id] + R @ tcp_offset

# 独立的 IK 求解状态
ik_data = mujoco.MjData(model)

jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))

def get_rotation_error(current, target):

    R_error = target @ current.T

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(
        quat, R_error.flatten()
    )

    error = np.zeros(3)

    mujoco.mju_quat2Vel(
        error, quat, 1.0
    )

    return error

# ==========================
# 2. IK 求解器
# ==========================


def solve_ik(target, initial_q):

    ik_data.qpos[:] = data.qpos
    ik_data.qpos[:7] = initial_q

    for i in range(100):

        mujoco.mj_forward(model, ik_data)

        # 当前 TCP 位置和手掌姿态
        current = get_tcp(ik_data)

        current_rotation = (
            ik_data.xmat[hand_id].reshape(3, 3)
        )

        # 位置误差
        pos_error = target - current

        # 旋转误差
        rot_error = get_rotation_error(
            current_rotation,
            target_rotation
        )

        if (
            np.linalg.norm(pos_error) < 0.001
            and np.linalg.norm(rot_error) < 0.01
        ):
            break

        # 计算 TCP 位置处的 Jacobian
        mujoco.mj_jac(
            model,
            ik_data,
            jacp,
            jacr,
            current,
            hand_id
        )

        # 六维 Jacobian
        J = np.vstack([
            jacp[:, :7],
            jacr[:, :7]
        ])

        # 六维误差
        error = np.concatenate([
            pos_error,
            rot_error
        ])

        # 阻尼最小二乘法 DLS
        damping = 0.03

        dq = J.T @ np.linalg.solve(
            J @ J.T
            + damping**2 * np.eye(6),
            error
        )

        dq = np.clip(dq, -0.1, 0.1)

        ik_data.qpos[:7] += 0.5 * dq

        ik_data.qpos[:7] = np.clip(
            ik_data.qpos[:7],
            model.jnt_range[:7, 0],
            model.jnt_range[:7, 1]
        )

    mujoco.mj_forward(model, ik_data)

    residual = np.linalg.norm(
        target - get_tcp(ik_data)
    )

    rot_residual = np.linalg.norm(
        get_rotation_error(
            ik_data.xmat[hand_id].reshape(3, 3),
            target_rotation
        )
    )

    # 拒绝姿态误差过大的解
    if rot_residual > 0.03:
        residual = float("inf")

    return ik_data.qpos[:7].copy(), residual



# ==========================
# 3. 摄像头与渲染器
# ==========================

renderer = mujoco.Renderer(
    model, height=480, width=640
)

camera = mujoco.MjvCamera()
camera.lookat[:] = [0.25, 0, 0.35]
camera.distance = 1.6
camera.azimuth = 135
camera.elevation = -25

# ==========================
# 4. 创建控制滑块
# ==========================

window = "Cartesian IK Control"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)

def nothing(x):
    pass

# XYZ 滑块单位：毫米
initial_pos = get_tcp(data)

cv2.createTrackbar(
    "X (mm)", window,
    int(initial_pos[0] * 1000),
    800, nothing
)

cv2.createTrackbar(
    "Y (mm) + 400", window,
    int(initial_pos[1] * 1000 + 400),
    800, nothing
)

cv2.createTrackbar(
    "Z (mm)", window,
    int(initial_pos[2] * 1000),
    900, nothing
)

cv2.createTrackbar(
    "Gripper", window, 1000,
    1000, nothing
)

# ==========================
# 5. 仿真主循环
# ==========================

q_target = data.qpos[:7].copy()
last_target = None
ik_error = 0.0

try:

    while True:

        start = time.time()

        # 读取目标坐标
        x = cv2.getTrackbarPos(
            "X (mm)", window
        ) / 1000.0

        y = (
            cv2.getTrackbarPos(
                "Y (mm) + 400", window
            ) - 400
        ) / 1000.0

        z = cv2.getTrackbarPos(
            "Z (mm)", window
        ) / 1000.0

        target = np.array([x, y, z])

        # 目标改变时重新求解 IK
        if (
            last_target is None
            or np.linalg.norm(
                target - last_target
            ) > 0.0001
        ):

            candidate, ik_error = solve_ik(
                target, q_target
            )

            # 只接受误差小于 5 mm 的解
            if ik_error < 0.005:
                q_target = candidate

            last_target = target.copy()

        # 通过执行器控制机械臂
        data.ctrl[:7] = q_target

        # 控制夹爪
        grip = cv2.getTrackbarPos(
            "Gripper", window
        ) / 1000.0

        low, high = model.actuator_ctrlrange[7]

        data.ctrl[7] = low + grip * (high - low)

        # 执行物理仿真
        for _ in range(10):
            mujoco.mj_step(model, data)

        mujoco.mj_forward(model, data)

        # 渲染画面
        renderer.update_scene(data, camera=camera)

        frame = renderer.render()
        frame = cv2.cvtColor(
            frame, cv2.COLOR_RGB2BGR
        )

        actual = get_tcp(data)

        actual_error = np.linalg.norm(
            target - actual
        )

        # 显示目标位置
        cv2.putText(
            frame,
            f"Target: {x:.3f}, {y:.3f}, {z:.3f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )

        # 显示实际位置
        cv2.putText(
            frame,
            f"Actual: {actual[0]:.3f}, "
            f"{actual[1]:.3f}, {actual[2]:.3f}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )

        cv2.putText(
            frame,
            f"IK error: {ik_error * 1000:.2f} mm",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )

        cv2.putText(
            frame,
            f"Actual error: {actual_error * 1000:.2f} mm",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )

        cv2.imshow(window, frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

        if cv2.getWindowProperty(
            window, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

        time.sleep(
            max(0, 1 / 30 - (time.time() - start))
        )

finally:
    renderer.close()
    cv2.destroyAllWindows()
