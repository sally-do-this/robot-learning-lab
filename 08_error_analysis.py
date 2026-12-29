import mujoco
import numpy as np
import cv2
import time

# 不准确的动力学模型
model_ratio = np.array([
    1.0,  # J1
    0.5,  # J2
    0.8,  # J3
    1.2,  # J4
    0.7,  # J5
    0.3,  # J6
    1.0   # J7
])

# 可学习参数
w = np.ones(7)

learned_models = {
    degree: np.load(
        f"j2_model_degree_{degree}.npy"
    )
    for degree in [0, 1, 2]
}

active_degree = 0

# 学习率
learning_rate = 0.2

# ==========================
# 1. 初始化仿真环境
# ==========================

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

def get_model_ratio():
    ratios = model_ratio.copy()

    q2 = data.qpos[1]

    ratios[1] = 0.5 + 0.3 * np.sin(q2)

    return ratios

def get_compensation_weights():
    weights = 1.0 / model_ratio.copy()

    q2 = data.qpos[1]

    coefficients = learned_models[active_degree]

    weights[1] = np.polyval(
        coefficients, q2
    )

    return weights


def predict_bias():
    return get_model_ratio() * data.qfrc_bias[:7].copy()

def step_simulation(seconds):
    steps = int(seconds / model.opt.timestep)

    for i in range(steps):
        mujoco.mj_forward(model, data)

        # 动力学偏置力补偿
        predicted_bias = predict_bias()
        weights = get_compensation_weights()
        data.qfrc_applied[:7] = (
            weights * predicted_bias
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

    # 1. 求解 IK
    q_target, ik_error = solve_ik(
        target, data.qpos[:7].copy()
    )

    if ik_error > 0.005:
        raise RuntimeError(f"IK failed: {ik_error}")

    # 2. 计算 IK 解对应的 TCP 位置
    ik_data.qpos[:] = data.qpos
    ik_data.qpos[:7] = q_target

    mujoco.mj_forward(model, ik_data)

    ik_position = get_tcp(ik_data).copy()

    # 3. 执行机器人运动
    data.ctrl[:7] = q_target

    step_simulation(2.0)

    mujoco.mj_forward(model, data)

    actual = get_tcp(data).copy()

    error = np.linalg.norm(target - actual)

    # 4. 分解误差，单位 mm
    e_ik = (ik_position - target) * 1000
    e_control = (actual - ik_position) * 1000
    e_total = (actual - target) * 1000

    cross_term = 2 * np.dot(e_ik, e_control)

    cosine = np.dot(e_ik, e_control) / (
        np.linalg.norm(e_ik)
        * np.linalg.norm(e_control)
        + 1e-12
    )

    # 5. 输出实验结果
    print("\n--- Error decomposition ---")

    print("Target:", target)
    print("IK position:", ik_position)
    print("Actual:", actual)

    print("IK error vector:", e_ik)
    print("Control error vector:", e_control)
    print("Total error vector:", e_total)

    print("IK error norm:", np.linalg.norm(e_ik))
    print("Control error norm:", np.linalg.norm(e_control))
    print("Total error norm:", np.linalg.norm(e_total))

    print("Cross term:", cross_term)
    print("Cosine similarity:", cosine)

    if error > 0.01:
        raise RuntimeError(f"Tracking failed: {error}")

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

def learn_compensation(iterations=20):
    global w

    for i in range(iterations):

        # 使用当前参数执行控制
        step_simulation(2.0)

        # 获取模型预测与反馈力矩
        predicted_bias = predict_bias()
        feedback = data.qfrc_actuator[:7].copy()

        # 计算损失
        loss = 0.5 * np.sum(feedback ** 2)

        # 每个关节独立计算更新方向
        update = np.zeros(7)

        # 力矩过小时，不进行参数学习
        valid = np.abs(predicted_bias) > 0.01

        update[valid] = (
            predicted_bias[valid] * feedback[valid]
            / (predicted_bias[valid] ** 2 + 1e-8)
        )

        new_w = w + learning_rate * update

        print(f"\nIteration {i + 1}")
        print("Old w:", np.round(w, 6))
        print("New w:", np.round(new_w, 6))
        print("Loss:", loss)

        print(
            "Feedback per joint:",
            np.round(feedback, 6)
        )

        print(
            "Feedback norm:",
            np.linalg.norm(feedback)
        )

        w = new_w

def evaluate_positions(positions):
    results = []

    for i, position in enumerate(positions):
        print(f"\n--- Test position {i + 1} ---")

        move_to(*position)

        target = np.array(position)

        tcp_error = (
            np.linalg.norm(target - get_tcp(data))
            * 1000
        )

        feedback_norm = np.linalg.norm(
            data.qfrc_actuator[:7]
        )
        print(
            "Feedback per joint:",
            np.round(data.qfrc_actuator[:7], 4)
        )

        print("J2 angle:", data.qpos[1])

        print(
            "J2 model ratio:",
            get_model_ratio()[1]
        )

        print(
            "J2 ideal w:",
            1.0 / get_model_ratio()[1]
        )

        print(
            "J2 learned w:",
            w[1]
        )

        print(
            "Effective compensation ratios:",
            np.round(w * get_model_ratio(), 4)
        )

        results.append([
            tcp_error,
            feedback_norm
        ])

    return np.array(results)
def collect_training_data():
    positions = [
        (0.35, 0.0, 0.30),
        (0.40, 0.0, 0.20),
        (0.45, 0.0, 0.25),
        (0.50, 0.0, 0.15),
        (0.55, 0.0, 0.30),
        (0.60, 0.0, 0.25),
    ]

    samples = []

    for position in positions:
        move_to(*position)

        # 等待机械臂进入稳态
        step_simulation(2.0)
        mujoco.mj_forward(model, data)

        q2 = float(data.qpos[1])
        predicted = float(predict_bias()[1])
        feedback = float(data.qfrc_actuator[1])

        # 排除非稳态、接触及弱信号样本
        if np.linalg.norm(data.qvel[:7]) > 1e-3:
            continue

        if np.linalg.norm(data.qfrc_constraint[:7]) > 1e-3:
            continue

        if abs(predicted) < 0.1:
            continue

        # 从反馈力矩估计监督学习标签
        label = w[1] + feedback / predicted

        samples.append([q2, label])

        print(
            f"q2={q2:.6f}, "
            f"label={label:.6f}, "
            f"feedback={feedback:.6f}"
        )

    samples = np.asarray(samples)

    np.save("j2_training_data.npy", samples)

    return samples

def fit_models(samples):
    q = samples[:, 0]
    labels = samples[:, 1]

    if len(np.unique(q)) < 3:
        raise RuntimeError(
            "Not enough distinct training states"
        )

    for degree in [0, 1, 2]:
        coefficients = np.polyfit(
            q, labels, degree
        )

        predictions = np.polyval(
            coefficients, q
        )

        rmse = np.sqrt(
            np.mean((predictions - labels) ** 2)
        )

        print("\nModel degree:", degree)
        print("Coefficients:", coefficients)
        print("Training RMSE:", rmse)

        np.save(
            f"j2_model_degree_{degree}.npy",
            coefficients
        )

def test_learned_model(degree):
    global active_degree

    active_degree = degree

    test_positions = [
        (0.40, 0.00, 0.30),
        (0.50, 0.15, 0.30),
        (0.50, -0.15, 0.30),
        (0.45, 0.10, 0.20),
        (0.55, 0.10, 0.25),
        (0.35, 0.00, 0.40),
        (0.65, 0.00, 0.20),
    ]

    results = []

    print(f"\n--- Model degree {degree} ---")

    for position in test_positions:

        move_to(*position)
        step_simulation(2.0)

        mujoco.mj_forward(model, data)

        q2 = float(data.qpos[1])

        learned_w = get_compensation_weights()[1]

        ideal_w = 1.0 / get_model_ratio()[1]

        feedback = float(data.qfrc_actuator[1])

        tcp_error = np.linalg.norm(
            np.array(position) - get_tcp(data)
        ) * 1000

        results.append([
            q2,
            learned_w,
            ideal_w,
            feedback,
            tcp_error
        ])

        print("\nPosition:", position)
        print("J2 angle:", q2)
        print("Learned w:", learned_w)
        print("Ideal w:", ideal_w)
        print("J2 feedback (Nm):", feedback)
        print("TCP error (mm):", tcp_error)

    return np.asarray(results)

try:
    all_results = {}

    for degree in [0, 1, 2]:

        # 每种模型从相同初始状态开始
        mujoco.mj_resetDataKeyframe(
            model, data, 0
        )

        mujoco.mj_forward(model, data)

        active_degree = degree

        open_gripper()

        results = test_learned_model(degree)

        all_results[degree] = results

    print("\n--- Final comparison ---")

    for degree, results in all_results.items():

        parameter_rmse = np.sqrt(
            np.mean(
                (results[:, 1] - results[:, 2]) ** 2
            )
        )

        feedback_rmse = np.sqrt(
            np.mean(results[:, 3] ** 2)
        )

        tcp_mean = np.mean(results[:, 4])

        print("\nModel degree:", degree)
        print("Test parameter RMSE:", parameter_rmse)
        print("J2 feedback RMSE:", feedback_rmse)
        print("Mean TCP error (mm):", tcp_mean)

        np.save(
            f"test_results_degree_{degree}.npy",
            results
        )

except KeyboardInterrupt:
    pass

finally:
    renderer.close()
    cv2.destroyAllWindows()