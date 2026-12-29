
import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene.xml"
)
data = mujoco.MjData(model)

if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)

mujoco.mj_forward(model, data)

np.set_printoptions(precision=5, suppress=True)

hand_id = model.body("hand").id

# 目标位置
target = np.array([0.5, 0.0, 0.3])

# 求解参数
alpha = 2
tolerance = 0.001
max_iterations = 200

jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))

print("初始位置:", data.xpos[hand_id])
print("目标位置:", target)

for i in range(max_iterations):

    # 1. 计算当前位置
    mujoco.mj_forward(model, data)
    current = data.xpos[hand_id].copy()

    # 2. 计算位置误差
    error = target - current
    distance = np.linalg.norm(error)

    if i % 10 == 0:
        print(f"Iteration {i}: error={distance:.6f} m")

    # 3. 判断是否到达目标
    if distance < tolerance:
        print(f"Converged at iteration {i}")
        break

    # 4. 计算当前位置的 Jacobian
    mujoco.mj_jacBody(
        model, data, jacp, jacr, hand_id
    )

    J = jacp[:, :7]

    # 5. 通过伪逆计算关节增量
    dq = np.linalg.pinv(J) @ error

    # 6. 小步更新关节角度
    data.qpos[:7] += alpha * dq

    # 7. 限制关节角度
    data.qpos[:7] = np.clip(
        data.qpos[:7],
        model.jnt_range[:7, 0],
        model.jnt_range[:7, 1]
    )

mujoco.mj_forward(model, data)

print("\n最终位置:", data.xpos[hand_id])
print("目标位置:", target)

final_error = np.linalg.norm(
    target - data.xpos[hand_id]
)

print("最终误差:", final_error, "m")
print("是否成功:", final_error < tolerance)

print("最终关节角度（度）:")
print(np.degrees(data.qpos[:7]))

print("最终手掌旋转矩阵:")
print(data.xmat[hand_id].reshape(3, 3))
