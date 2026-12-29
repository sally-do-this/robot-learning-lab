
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

# 1. 计算雅可比矩阵
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))

mujoco.mj_jacBody(
    model, data, jacp, jacr, hand_id
)

J = jacp[:, :7]

print("位置 Jacobian:")
print(J)

print("\n旋转 Jacobian:")
print(jacr[:, :7])

# 2. 保存初始末端位置
p0 = data.xpos[hand_id].copy()

# 3. 定义关节角度变化
dq = np.zeros(7)
dq[0] = np.radians(30)

# 4. 使用 Jacobian 预测末端位置变化
predicted_dp = J @ dq

# 5. 使用正运动学计算实际位置变化
data.qpos[:7] += dq
mujoco.mj_forward(model, data)

actual_dp = data.xpos[hand_id] - p0

print("\nJacobian 预测的位置变化:")
print(predicted_dp)

print("\n实际位置变化:")
print(actual_dp)

print("\n预测误差:")
print(np.linalg.norm(predicted_dp - actual_dp))
