
import mujoco
import numpy as np
import cv2
import time

# ==========================
# 1. 初始化仿真环境
# ==========================

compensation_ratio = 1.5

model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene_pick.xml"
)

# 恢复正常重力
model.opt.gravity[:] = [0, 0, -9.81]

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

window = "Autonomous Pick"
cv2.namedWindow(window, cv2.WINDOW_NORMAL)

def step_simulation(seconds):
    steps = int(seconds / model.opt.timestep)

    for i in range(steps):
        mujoco.mj_forward(model, data)

        # 动力学偏置力补偿
        data.qfrc_applied[:7] = (
    		compensation_ratio * data.qfrc_bias[:7]
	)

        mujoco.mj_step(model, data)

        if i % 10 == 0:
            renderer.update_scene(data, camera=camera)

            frame = cv2.cvtColor(
                renderer.render(),
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow(window, frame)

            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                raise KeyboardInterrupt

            time.sleep(10 * model.opt.timestep)

    mujoco.mj_forward(model, data)

# ==========================
# 实现移动技能
# ==========================

def move_to(x, y, z):
    target = np.array([x, y, z])

    q_target, ik_error = solve_ik(
        target,
        data.qpos[:7].copy()
    )

    if ik_error > 0.005:
        raise RuntimeError(
            f"IK failed: {ik_error}"
        )

    data.ctrl[:7] = q_target

    step_simulation(2.0)

    print("\n--- Dynamics ---")

    print("Joint velocity:")
    print(np.round(data.qvel[:7], 6))

    print("Actuator torque (Nm):")
    print(np.round(data.qfrc_actuator[:7], 4))

    print("Bias force (Nm):")
    print(np.round(data.qfrc_bias[:7], 4))

    print("Passive force (Nm):")
    print(np.round(data.qfrc_passive[:7], 4))

    print("Constraint force (Nm):")
    print(np.round(data.qfrc_constraint[:7], 4))
    print("Applied torque (Nm):")
    print(np.round(data.qfrc_applied[:7], 4))

    print("IK error (mm):", ik_error * 1000)

    print("Target joints:", q_target)

    print("Actual joints:", data.qpos[:7])

    print(
    	"Joint error (deg):",
    	np.degrees(q_target - data.qpos[:7])
    )

    actual = get_tcp(data)
    error = np.linalg.norm(target - actual)

    print("Target:", target)
    print("Actual:", actual)
    print("Actual error:", error)

    if error > 0.01:
        raise RuntimeError(
            f"Tracking failed: {error}"
        )

# ==========================
# 实现抓夹技能
# ==========================

def open_gripper():
    data.ctrl[7] = model.actuator_ctrlrange[7, 1]
    step_simulation(1.0)


def close_gripper():
    data.ctrl[7] = model.actuator_ctrlrange[7, 0]
    step_simulation(1.0)

# ==========================
# 组合技能完成抓取
# ==========================

def pick(x, y, z):
    print("1. Open gripper")
    open_gripper()

    print("2. Approach")
    move_to(x, y, z + 0.125)

    print("3. Descend")
    move_to(x, y, z)

    print("4. Close gripper")
    close_gripper()

    print("5. Lift")
    move_to(x, y, z + 0.225)

try:
    pick(0.5, 0, 0.025)

    step_simulation(3.0)

    cube_id = model.body("red_cube").id
    cube_z = data.xpos[cube_id][2]

    print("Cube height:", cube_z)
    print("Pick success:", cube_z > 0.15)

except KeyboardInterrupt:
    pass

finally:
    renderer.close()
    cv2.destroyAllWindows()
