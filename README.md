# Robot Learning Lab

基于 MuJoCo 和 Franka Panda 的机器人学习实验，包含运动学、逆运动学、抓取、动力学、重力补偿和残差回归。

## 环境准备

```bash
git clone --recurse-submodules https://github.com/sally-do-this/robot-learning-lab.git
cd robot-learning-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp scenes/scene_pick.xml mujoco_menagerie/franka_emika_panda/scene_pick.xml
```

如果已经克隆但没有模型目录，先运行 `git submodule update --init --recursive`。
依赖版本来自提交时的本地环境；Python 版本须满足依赖要求。

## 运行

从项目根目录运行各实验，例如：

```bash
python 03_forward_kinematics.py
python 09_regression.py
```

`01`–`05` 涉及机器人模型、手动抓取、正运动学、雅可比与逆运动学；`06`–`07` 涉及自动抓取、动力学与重力补偿；`08` 涉及动力学学习、泛化和误差分析；`09` 涉及名义动力学、残差数据采集与多项式回归。

交互脚本通过 OpenCV 显示仿真画面，需要图形环境。仓库保留当前实验生成的 `.npy` 和 `.npz` 数据及模型；重新运行数据采集、训练或分析脚本可能覆盖对应文件。

## 模型与自定义场景

`mujoco_menagerie` 以 Git 子模块固定到原仓库的具体提交，模型许可见其目录内的 `LICENSE`。自定义红色方块抓取场景保存在 `scenes/scene_pick.xml`，按环境准备中的命令复制到 Panda 模型目录后使用。
