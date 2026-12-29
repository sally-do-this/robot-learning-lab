
import time
import numpy as np
import mujoco
import cv2


# ==========================================
# 1. 加载真实模型与标称模型
# ==========================================

xml_path = (
    "mujoco_menagerie/"
    "franka_emika_panda/scene_pick.xml"
)

# 真实机器人
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# 控制器内部的标称模型
nominal_model = mujoco.MjModel.from_xml_path(xml_path)
nominal_data = mujoco.MjData(nominal_model)


# ==========================================
# 2. 制造真实物理模型偏差
# ==========================================

hand_id = model.body("hand").id

mass_scale = 2.0

model.body_mass[hand_id] *= mass_scale
model.body_inertia[hand_id] *= mass_scale

mujoco.mj_setConst(model, data)

print("Nominal hand mass:",
      nominal_model.body_mass[hand_id])

print("Actual hand mass:",
      model.body_mass[hand_id])


# ==========================================
# 3. 初始化机器人状态
# ==========================================

mujoco.mj_resetDataKeyframe(model, data, 0)

# 初始化方块位置
adr = int(model.joint("cube_joint").qposadr[0])

data.qpos[adr:adr + 7] = [
    0.5, 0.0, 0.025,
    1.0, 0.0, 0.0, 0.0
]

mujoco.mj_forward(model, data)

# IK 使用独立的数据对象
ik_data = mujoco.MjData(model)

# TCP 相对于 hand 的偏移
tcp_offset = np.array([0.0, 0.0, 0.1034])

# 保持初始末端姿态
target_rotation = (
    data.xmat[hand_id].reshape(3, 3).copy()
)

jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))


# ==========================================
# 4. 初始化可视化
# ==========================================

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

camera = mujoco.MjvCamera()

camera.lookat[:] = [0.4, 0.0, 0.3]
camera.distance = 1.5
camera.azimuth = 135
camera.elevation = -25

window = "09 - Nominal Dynamics"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)


# ==========================================
# 5. 正向运动学与 TCP
# ==========================================

def get_tcp(d):

    R = d.xmat[hand_id].reshape(3, 3)

    return d.xpos[hand_id] + R @ tcp_offset


def get_rotation_error(current, target):

    R_error = target @ current.T

    quat = np.zeros(4)

    mujoco.mju_mat2Quat(
        quat,
        R_error.flatten()
    )

    error = np.zeros(3)

    mujoco.mju_quat2Vel(error, quat, 1.0)

    return error


# ==========================================
# 6. 六维位姿 IK
# ==========================================

def solve_ik(target, initial_q):

    ik_data.qpos[:] = data.qpos
    ik_data.qpos[:7] = initial_q

    for i in range(100):

        mujoco.mj_forward(model, ik_data)

        current = get_tcp(ik_data)

        current_rotation = (
            ik_data.xmat[hand_id].reshape(3, 3)
        )

        pos_error = target - current

        rot_error = get_rotation_error(
            current_rotation,
            target_rotation
        )

        if (
            np.linalg.norm(pos_error) < 0.001
            and np.linalg.norm(rot_error) < 0.01
        ):
            break

        mujoco.mj_jac(
            model,
            ik_data,
            jacp,
            jacr,
            current,
            hand_id
        )

        J = np.vstack([
            jacp[:, :7],
            jacr[:, :7]
        ])

        error = np.concatenate([
            pos_error,
            rot_error
        ])

        damping = 0.03

        dq = J.T @ np.linalg.solve(
            J @ J.T
            + damping ** 2 * np.eye(6),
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

    if rot_residual > 0.03:
        residual = float("inf")

    return ik_data.qpos[:7].copy(), residual


# ==========================================
# 7. 标称动力学预测（本次核心）
# ==========================================

def predict_nominal_bias():

    # 将观测到的机器人状态同步给标称模型
    nominal_data.qpos[:] = data.qpos
    nominal_data.qvel[:] = data.qvel

    mujoco.mj_forward(
        nominal_model,
        nominal_data
    )

    # 只使用标称模型预测的动力学力矩
    return nominal_data.qfrc_bias[:7].copy()


# ==========================================
# 8. 仿真与动力学补偿
# ==========================================

def step_simulation(seconds):

    steps = int(seconds / model.opt.timestep)

    for i in range(steps):

        # 控制器不能直接使用真实 bias
        data.qfrc_applied[:7] = (
            predict_nominal_bias()
        )

        mujoco.mj_step(model, data)

        if i % 10 == 0:

            renderer.update_scene(
                data,
                camera=camera
            )

            frame = cv2.cvtColor(
                renderer.render(),
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                raise KeyboardInterrupt

            time.sleep(
                10 * model.opt.timestep
            )

    mujoco.mj_forward(model, data)


# ==========================================
# 9. 机器人运动控制
# ==========================================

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

    actual = get_tcp(data).copy()

    error = np.linalg.norm(target - actual)

    print("\nTarget:", target)
    print("Actual:", actual)
    print("IK error (mm):", ik_error * 1000)
    print("TCP error (mm):", error * 1000)

    if error > 0.01:
        raise RuntimeError(
            f"Tracking failed: {error}"
        )


def open_gripper():

    data.ctrl[7] = (
        model.actuator_ctrlrange[7, 1]
    )

    step_simulation(1.0)


# ==========================================
# 10. 评估动力学模型偏差
# ==========================================

def evaluate_position(position):

    move_to(*position)

    # 等待机器人达到静态平衡
    step_simulation(2.0)

    mujoco.mj_forward(model, data)

    nominal_bias = predict_nominal_bias()

    # 真实 bias 仅用于实验评价
    # 不参与控制
    true_bias = data.qfrc_bias[:7].copy()

    feedback = data.qfrc_actuator[:7].copy()

    residual = true_bias - nominal_bias

    estimation_error = np.linalg.norm(
        residual - feedback
    )

    tcp_error = np.linalg.norm(
        np.array(position) - get_tcp(data)
    ) * 1000

    velocity_norm = np.linalg.norm(
        data.qvel[:7]
    )

    constraint_norm = np.linalg.norm(
        data.qfrc_constraint[:7]
    )

    print("\n--- Model mismatch ---")

    print("Position:", position)

    print("Joint angles:",
          np.round(data.qpos[:7], 4))

    print("Nominal bias:",
          np.round(nominal_bias, 4))

    print("True bias:",
          np.round(true_bias, 4))

    print("Dynamics residual:",
          np.round(residual, 4))

    print("Feedback torque:",
          np.round(feedback, 4))

    print("Residual norm:",
          np.linalg.norm(residual))

    print("Feedback norm:",
          np.linalg.norm(feedback))

    print("Residual estimation error:",
          estimation_error)

    print("Joint velocity norm:",
          velocity_norm)

    print("Constraint force norm:",
          constraint_norm)

    return [
        tcp_error,
        np.linalg.norm(residual),
        np.linalg.norm(feedback),
        estimation_error
    ]


# ==========================================
# 11. 主实验
# ==========================================

try:

    open_gripper()

    positions = [
        (0.5, 0.0, 0.15),
        (0.4, 0.0, 0.30),
        (0.5, 0.15, 0.30),
        (0.5, -0.15, 0.30),
        (0.6, 0.0, 0.25),
    ]

    results = []

    for i, position in enumerate(positions):

        print("\n" + "=" * 45)
        print(f"Test position {i + 1}")
        print("=" * 45)

        result = evaluate_position(position)

        results.append(result)

    results = np.asarray(results)

    print("\n" + "=" * 45)
    print("Final summary")
    print("=" * 45)

    for i, position in enumerate(positions):

        print(f"\nPosition {i + 1}: {position}")

        print(
            f"TCP error: "
            f"{results[i, 0]:.6f} mm"
        )

        print(
            f"Residual norm: "
            f"{results[i, 1]:.6f} Nm"
        )

        print(
            f"Feedback norm: "
            f"{results[i, 2]:.6f} Nm"
        )

        print(
            f"Residual estimation error: "
            f"{results[i, 3]:.6f} Nm"
        )

    print("\nMean TCP error:",
          np.mean(results[:, 0]), "mm")

    print("Mean residual norm:",
          np.mean(results[:, 1]), "Nm")

    print("Mean feedback norm:",
          np.mean(results[:, 2]), "Nm")

    print("Mean residual estimation error:",
          np.mean(results[:, 3]), "Nm")

    np.save("09_nominal_results.npy", results)

except KeyboardInterrupt:

    print("\nExperiment stopped.")

finally:

    renderer.close()
    cv2.destroyAllWindows()
