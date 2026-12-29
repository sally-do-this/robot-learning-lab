
import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene.xml"
)

data = mujoco.MjData(model)

if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)

mujoco.mj_forward(model, data)

np.set_printoptions(precision=4, suppress=True)

# 获取夹爪手掌的位置
hand_id = model.body("hand").id

print("初始关节角度（弧度）:")
print(data.qpos[:7])

print("初始关节角度（度）:")
print(np.degrees(data.qpos[:7]))

print("手掌初始坐标:")
print(data.xpos[hand_id])

print("手掌初始旋转矩阵:")
print(data.xmat[hand_id].reshape(3, 3))

# 将第一个关节旋转30度
data.qpos[0] += np.radians(30)

# 重新计算正运动学
mujoco.mj_forward(model, data)

print("\n旋转第一个关节30度后:")

print("手掌新坐标:")
print(data.xpos[hand_id])

print("手掌新旋转矩阵:")
print(data.xmat[hand_id].reshape(3, 3))
