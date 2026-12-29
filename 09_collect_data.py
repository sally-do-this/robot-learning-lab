
import time
import numpy as np
import mujoco


# ==========================================
# 1. 实验配置
# ==========================================

NUM_SAMPLES = 500
MAX_ATTEMPTS = NUM_SAMPLES * 5
MASS_SCALE = 2.0
SEED = 42

rng = np.random.default_rng(SEED)

xml_path = (
    "mujoco_menagerie/"
    "franka_emika_panda/scene_pick.xml"
)


# ==========================================
# 2. 创建真实模型和标称模型
# ==========================================

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

nominal_model = mujoco.MjModel.from_xml_path(
    xml_path
)
nominal_data = mujoco.MjData(nominal_model)

hand_id = model.body("hand").id

model.body_mass[hand_id] *= MASS_SCALE
model.body_inertia[hand_id] *= MASS_SCALE

mujoco.mj_setConst(model, data)

print("Nominal hand mass:",
      nominal_model.body_mass[hand_id])

print("Actual hand mass:",
      model.body_mass[hand_id])


# ==========================================
# 3. 初始化
# ==========================================

def reset_robot():

    mujoco.mj_resetDataKeyframe(
        model, data, 0
    )

    adr = int(
        model.joint("cube_joint").qposadr[0]
    )

    data.qpos[adr:adr + 7] = [
        0.5, 0.0, 0.025,
        1.0, 0.0, 0.0, 0.0
    ]

    data.ctrl[:7] = data.qpos[:7]

    data.ctrl[7] = (
        model.actuator_ctrlrange[7, 1]
    )

    mujoco.mj_forward(model, data)


reset_robot()

home_q = data.qpos[:7].copy()


# ==========================================
# 4. 设计关节采样范围
# ==========================================

# 单位：弧度
# 第一轮先限制在初始姿态附近

sampling_radius = np.array([
    1.0,
    0.7,
    1.0,
    0.9,
    1.0,
    0.8,
    1.0
])

joint_low = model.jnt_range[:7, 0]
joint_high = model.jnt_range[:7, 1]

sample_low = np.maximum(
    home_q - sampling_radius,
    joint_low + 0.1
)

sample_high = np.minimum(
    home_q + sampling_radius,
    joint_high - 0.1
)

print("Sampling lower bounds:", sample_low)
print("Sampling upper bounds:", sample_high)


def sample_joint_target():

    return rng.uniform(
        sample_low,
        sample_high
    )


# ==========================================
# 5. 标称动力学补偿
# ==========================================

def predict_nominal_bias():

    nominal_data.qpos[:] = data.qpos
    nominal_data.qvel[:] = data.qvel

    mujoco.mj_forward(
        nominal_model,
        nominal_data
    )

    return nominal_data.qfrc_bias[:7].copy()


def step_simulation(seconds):

    steps = int(
        seconds / model.opt.timestep
    )

    for _ in range(steps):

        data.qfrc_applied[:7] = (
            predict_nominal_bias()
        )

        mujoco.mj_step(model, data)

    data.qfrc_applied[:7] = (
        predict_nominal_bias()
    )

    mujoco.mj_forward(model, data)


# ==========================================
# 6. 数据质量检查
# ==========================================

def check_sample():

    velocity_norm = np.linalg.norm(
        data.qvel[:7]
    )

    acceleration_norm = np.linalg.norm(
        data.qacc[:7]
    )

    constraint_norm = np.linalg.norm(
        data.qfrc_constraint[:7]
    )

    passive_norm = np.linalg.norm(
        data.qfrc_passive[:7]
    )

    if velocity_norm > 1e-3:
        return False, "velocity"

    if acceleration_norm > 1e-2:
        return False, "acceleration"

    if constraint_norm > 1e-3:
        return False, "constraint"

    if passive_norm > 1e-3:
        return False, "passive"

    return True, "valid"


# ==========================================
# 7. 采集单条数据
# ==========================================

def collect_sample():

    q_target = sample_joint_target()

    data.ctrl[:7] = q_target

    step_simulation(3.0)

    valid, reason = check_sample()

    if not valid:
        return None, reason

    # 输入：实际关节角度
    x = data.qpos[:7].copy()

    # 标签：反馈力矩
    y = data.qfrc_actuator[:7].copy()

    # 真实残差仅用于验证
    true_bias = data.qfrc_bias[:7].copy()

    nominal_bias = predict_nominal_bias()

    true_residual = true_bias - nominal_bias

    estimation_error = np.linalg.norm(
        true_residual - y
    )

    return (x, y, estimation_error), "valid"


# ==========================================
# 8. 自动化采集数据
# ==========================================

X = []
Y = []
errors = []

rejected = {
    "velocity": 0,
    "acceleration": 0,
    "constraint": 0,
    "passive": 0
}

attempts = 0
start_time = time.perf_counter()

try:

    while (
        len(X) < NUM_SAMPLES
        and attempts < MAX_ATTEMPTS
    ):

        attempts += 1

        result, reason = collect_sample()

        if result is None:

            rejected[reason] += 1

            reset_robot()

            continue

        x, y, error = result

        X.append(x)
        Y.append(y)
        errors.append(error)

        if len(X) % 50 == 0:

            elapsed = (
                time.perf_counter()
                - start_time
            )

            print(
                f"Collected: {len(X)}/{NUM_SAMPLES}"
                f" | Attempts: {attempts}"
                f" | Time: {elapsed:.2f}s"
            )

except KeyboardInterrupt:

    print("\nCollection interrupted.")


# ==========================================
# 9. 保存数据
# ==========================================

X = np.asarray(X).reshape(-1, 7)
Y = np.asarray(Y).reshape(-1, 7)
errors = np.asarray(errors)

np.savez(
    "09_residual_dataset.npz",
    X=X,
    Y=Y,
    estimation_errors=errors,
    mass_scale=MASS_SCALE,
    seed=SEED
)

print("\n========== Final summary ==========")

print("X shape:", X.shape)
print("Y shape:", Y.shape)

print("Total attempts:", attempts)
print("Valid samples:", len(X))
print("Rejected samples:", rejected)

print(
    "Elapsed time:",
    time.perf_counter() - start_time
)

if len(X) > 0:

    print(
        "Mean estimation error:",
        np.mean(errors)
    )

    print(
        "Max estimation error:",
        np.max(errors)
    )

    print("\nJoint angle min:")
    print(np.round(X.min(axis=0), 4))

    print("\nJoint angle max:")
    print(np.round(X.max(axis=0), 4))

    print("\nTorque mean:")
    print(np.round(Y.mean(axis=0), 4))

    print("\nTorque std:")
    print(np.round(Y.std(axis=0), 4))

    print("\nFirst sample X:")
    print(X[0])

    print("\nFirst sample Y:")
    print(Y[0])

print("\nDataset saved.")
