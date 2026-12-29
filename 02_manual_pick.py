
import mujoco
import cv2
import numpy as np
import time

# 1. 加载机械臂模型
model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene_pick.xml"
)
data = mujoco.MjData(model)

# 2. 初始化机器人姿态
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)

cube_joint = model.joint("cube_joint")
adr = int(cube_joint.qposadr[0])

# 设置方块的位置和四元数姿态
data.qpos[adr:adr + 7] = [
    0.5, 0.0, 0.025,
    1.0, 0.0, 0.0, 0.0
]

mujoco.mj_forward(model, data)

print("关节数量:", model.njnt)
print("控制输入数量:", model.nu)
print("初始关节位置:", data.qpos)
print("控制范围:\n", model.actuator_ctrlrange)

# 3. 创建摄像头
camera = mujoco.MjvCamera()
camera.lookat[:] = [0.25, 0, 0.3]
camera.distance = 1.4
camera.azimuth = 90
camera.elevation = -35

# 4. 创建可视化窗口
window = "Robot Learning Lab"
cv2.namedWindow(window, cv2.WINDOW_NORMAL)

def on_change(value):
    pass

# 为每个执行器创建控制滑块
for i in range(model.nu):
    low, high = model.actuator_ctrlrange[i]
    initial = int(np.clip(
        (data.ctrl[i] - low) / (high - low) * 1000,
        0, 1000
    ))

    cv2.createTrackbar(
        f"Actuator {i + 1}",
        window,
        initial,
        1000,
        on_change
    )

# 5. 实时仿真循环
try:
    with mujoco.Renderer(
        model, height=480, width=640
    ) as renderer:

        while True:
            start = time.perf_counter()

            # 读取滑块，转换为控制指令
            for i in range(model.nu):
                value = cv2.getTrackbarPos(
                    f"Actuator {i + 1}", window
                )
                low, high = model.actuator_ctrlrange[i]

                data.ctrl[i] = (
                    low + value / 1000 * (high - low)
                )

            # 推进物理仿真
            for _ in range(10):
                mujoco.mj_step(model, data)

            # 渲染当前机器人状态
            renderer.update_scene(data, camera=camera)
            pixels = renderer.render()

            # RGB 转换为 OpenCV 的 BGR
            frame = cv2.cvtColor(
                pixels, cv2.COLOR_RGB2BGR
            )

            cv2.imshow(window, frame)

            # 按 Q 或 ESC 退出
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if cv2.getWindowProperty(
                window, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

            elapsed = time.perf_counter() - start
            time.sleep(max(0, 1 / 30 - elapsed))

finally:
    cv2.destroyAllWindows()
