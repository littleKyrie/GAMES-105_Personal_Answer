# Lab 1 基础笔记：前向运动学与逆向运动学

对照 [Lab 1 作业说明](../README.md)，本文按 Part 梳理实现所需的数学、Python 和 PyTorch 知识。前向运动学（FK）给定关节的局部旋转，求世界坐标下的姿态。逆向运动学（IK）给定手等末端的目标位置，反过来调整关节旋转。先用 NumPy 和 SciPy 复用同一套坐标变换，再用末尾的 PyTorch 小例子理解梯度和雅可比矩阵。

| 部分 | 对照的函数 | 需要掌握的知识 |
| --- | --- | --- |
| 任务一 Part 1 | `part1_calculate_T_pose` | BVH 层级、树的前序遍历、栈 |
| 任务一 Part 2 | `part2_forward_kinematics` | 局部到世界变换、欧拉角、四元数 |
| 任务一 Part 3 | `part3_retarget_func` | 静止姿态、坐标基变换、动作列重排 |
| 任务一 Part 4（选做） | 任意 BVH 重定向 | 骨骼映射、单位和轴向、比例差异 |
| 任务二 Part 1 | `part1_inverse_kinematics` | 固定点到末端的路径、CCD、雅可比 |
| 任务二 Part 2 | `part2_inverse_kinematics` | 角色朝向、世界目标、对 BVH 帧做局部修正 |
| 任务二 Part 3（选做） | `bonus_inverse_kinematics` | 共享关节、双目标残差、阻尼最小二乘 |

FK 的三个作答函数在 [Lab1_FK_answers.py](../Lab1_FK_answers.py)。README 里的 `part2_one_pose` 是 [演示脚本](../task1_forward_kinematics.py) 中的调用入口。IK 的三个作答函数在 [Lab2_IK_answers.py](../Lab2_IK_answers.py)，`MetaData` 和演示入口在 [task2_inverse_kinematics.py](../task2_inverse_kinematics.py)。

实现时可直接查阅 [Python 语法](#python-语法读取-bvh记录树和查找关节)、[NumPy 语法](#numpy-语法数组形状批处理和数值检查)、[SciPy 语法](#scipy-语法旋转构造组合和转换)和 [PyTorch 张量语法](#张量语法速查)。

## 通用约定

- 设 $p(i)$ 为关节 $i$ 的父关节索引，$d_i$ 为 BVH 的 `OFFSET`，以父关节坐标系表达。$L_i$ 是从关节 $i$ 的局部坐标到父关节坐标的旋转，$Q_i$ 是从关节 $i$ 的局部坐标到世界坐标的旋转，$x_i$ 是关节的世界位置。
- 位置和向量都用三个数表达。方向向量只需旋转，点的位置还要加上坐标系原点的平移。实验中 $Y$ 是高度，水平面是 $XZ$。
- 课程自带 BVH 的旋转列按 `XYZ` 排列，角度单位是度。转换用 `R.from_euler("XYZ", angles, degrees=True)`，写回动作用 `as_euler("XYZ", degrees=True)`。SciPy 大写表示内禀旋转（绕随物体转动的轴），小写表示外禀旋转（绕固定轴）。
- `scipy.spatial.transform.Rotation` 用 `a * b` 组合旋转，对同一个向量相当于先施加 `b`，再施加 `a`。用 `apply(v)` 旋转向量，用 `inv()` 取逆。四元数接口使用 $(x,y,z,w)$，单位旋转为 `[0, 0, 0, 1]`，$q$ 与 $-q$ 表示同一旋转。检查旋转是否相等时，可比较旋转矩阵或相对旋转角。参见 [SciPy Rotation 参考](https://docs.scipy.org/doc/scipy-1.9.1/reference/generated/scipy.spatial.transform.Rotation.html)。
- $M$ 是含末端节点的关节数，$N$ 是帧数，$C$ 是动作列数。常用数组形状为 `joint_offset.shape == (M, 3)`、`motion_data.shape == (N, C)`、世界位置 `(M, 3)`、世界四元数 `(M, 4)`。`motion_data[frame_id]` 取一帧，`motion_data[:, start:start+3]` 取某个关节在所有帧的三列。切片通常共享原数组，打算改动作而保留输入时先 `.copy()`。

## 任务一 Part 1：读取 BVH 骨架

BVH 的 `HIERARCHY` 描述树，`MOTION` 部分记录每帧通道值。`ROOT`、`JOINT`、`End Site` 定义节点，花括号围出子树，`OFFSET` 给出当前节点相对父节点的偏移。静止骨架来自这些偏移，动画的第一帧可能已经在走路或跑步。

用 `with open(...)` 读文件，逐行用 `strip()` 去掉缩进、用 `split()` 拆字段，再用 `float()` 解析偏移。对课程文件可以用列表作为栈：从声明和左花括号确定进入了哪个节点，读到对应的右花括号就退回上一层。按文件出现顺序记录节点，给根节点命名 `RootJoint`、记录父索引 `-1`，给末端命名为 `父节点名 + "_end"`。读取 `MOTION` 后停止解析层级。按这个顺序追加节点，父节点自然位于子节点之前，FK 可以顺序遍历。

课程文件中，根有 6 列（平移三列、旋转三列），普通关节有 3 列（旋转），末端有 0 列（仅偏移）。因此建议为动作列维护独立游标，或者建立 `关节名 -> 列切片` 的字典。关节索引和动作列的位置会在第一个 `End Site` 之后进一步错开。文件 [walk60.bvh](../data/walk60.bvh) 有 25 个节点，其中 20 个有通道，动作形状是 `(182, 63)`。

**自检**：三个关节输出的长度一致。根的父索引为 `-1`，其余父索引均小于当前索引。休止时各局部旋转为单位旋转，子关节的世界位置等于父节点位置加偏移。用 `part1` 演示确认脚、手和头的末端都连接到正确分支。

## 任务一 Part 2：从局部数据计算世界姿态

### 读入逐帧数据：`load_motion_data`

[`load_motion_data`](../Lab1_FK_answers.py) 分两轮处理文件，先定位帧数据的起点，再解析每一帧。

1. `lines = f.readlines()` 将整个文件读成一个 Python 列表，每个元素是一行字符串，通常带有末尾的换行符 `\n`。`len(lines)` 是总行数，`lines[0]` 是第一行（`HIERARCHY`），`lines[i]` 是索引为 `i` 的那一行。
2. `for i in range(len(lines))` 从索引 0 开始扫描。`lines[i].startswith("Frame Time")` 检查行首是否匹配，找到标记后执行 `break`。跳出循环后，`i` 仍是该行的索引。扫描过程中只做字符串判断，`OFFSET` 和其他文件头内容不会传给 `float()`。
3. `lines[i+1:]` 是从标记的下一行到文件末尾的列表切片。`for line in lines[i+1:]` 每次拿到其中一行字符串，第一行就是第一帧。这里的 `i` 是文件行索引，之后的 `frame_id` 是从第一帧重新计数的帧索引。该函数依赖文件中存在以 `Frame Time` 开头的标记行。

`[float(x) for x in line.split()]` 是列表推导式。`line.split()` 先把这一行拆成字符串字段，`for x in ...` 依次遍历字段，`float(x)` 把每个字段转成一个浮点数。外层方括号把结果收集为新的列表。

| 步骤 | 写法 | 结果 |
| --- | --- | --- |
| 拆分一帧并转换为数值 | `data = [float(x) for x in line.split()]` | 长度为 `C` 的 Python 列表 |
| 整理成单行数组 | `np.array(data).reshape(1, -1)` | 形状为 `(1, C)` 的 NumPy 数组。`-1` 让 NumPy 推算列数 |
| 收集每帧 | `motion_data.append(row)` | 包含多个单行数组的 Python 列表。当前代码读到空白行会停止 |
| 沿行轴拼接 | `motion_data = np.concatenate(motion_data, axis=0)` | 形状为 `(N, C)` 的二维 `np.ndarray`。赋值后 `motion_data` 指向这个数组 |

用两行简化数据走一遍。`rows` 相当于函数完成拼接前的 `motion_data`：

```python
import numpy as np

rows = []
for line in ["1 2 3\n", "4 5 6\n"]:
    data = [float(x) for x in line.split()]  # 第一轮为 [1.0, 2.0, 3.0]
    vector = np.array(data)                # (3,)：只有一个轴
    row = vector.reshape(1, -1)            # (1, 3)：有行、列两个轴
    rows.append(row)                       # 每次把整行数组加为一个列表元素

motion_data = np.concatenate(rows, axis=0)
assert motion_data.shape == (2, 3)
assert motion_data[1, 0] == 4.0
assert motion_data.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
```

| 操作 | Python 列表 | NumPy 数组 |
| --- | --- | --- |
| 创建或转换 | `[]` 创建空列表，`array.tolist()` 将数组转成列表 | `np.array(data)` 或 `np.asarray(data)` 将列表转成数组 |
| 取行和列 | 若是嵌套列表，用 `values[i][j]` 取第 `i` 行第 `j` 列 | `motion_data[i, j]` 取单个值。`motion_data[i]` 取一帧，形状为 `(C,)` |
| 查看大小 | `len(rows)` 是列表元素数，这里也就是已收集的帧数 | `motion_data.shape` 给出 `(帧数, 通道数)`，`motion_data.size` 是总元素数 |
| 增加或合并行 | `rows.append(row)` 修改列表，在末尾多放一个元素 | `np.concatenate(rows, axis=0)` 返回合并后的新数组。各行的列数须相同 |

在 [walk60.bvh](../data/walk60.bvh) 中，根占 6 列，19 个普通关节各占 3 列，5 个 `End Site` 占 0 列，所以 `C = 6 + 19 * 3 = 63`，最终形状是 `(182, 63)`。每行是一帧，每列对应 BVH 中按声明顺序展开的一个通道。参见 [NumPy reshape](https://numpy.org/doc/1.23/reference/generated/numpy.reshape.html) 和 [concatenate](https://numpy.org/doc/1.23/reference/generated/numpy.concatenate.html)。

### 单帧 FK 的实现顺序

1. **准备输出。** 用 `M = len(joint_name)` 得到节点数，包含根、普通关节和末端点。用 `frame = motion_data[frame_id]` 取出当前帧。按节点顺序保存形状为 `(M, 3)` 的世界位置和 `(M, 4)` 的世界四元数。
2. **处理根节点。** 在课程文件里，`frame[:3]` 是根平移，`frame[3:6]` 是根的 `XYZ` 欧拉角。世界位置是根 `OFFSET` 加**当前帧**的平移，每帧独立计算。以单位旋转作为静止姿态的朝向，当前帧的根旋转直接作为世界朝向。读完根节点后，通道列游标设为 `6`。
3. **处理普通关节。** 用节点索引 `i` 查 `joint_parent[i]` 和 `joint_offset[i]`，用列游标读取这一帧的三个欧拉角，然后把游标加 `3`。节点顺序与通道声明顺序一致，但节点索引和列索引各自计数。
4. **处理末端点。** 末端点仍用父节点的世界旋转来转换自己的 `OFFSET`，朝向直接继承父节点。它没有通道，所以列游标保持原值。

Part 1 按 BVH 的前序遍历记录关节，所以父节点排在子节点之前。设 $p(i)$ 是父索引，对普通关节和末端点都可以用同一组递推式：

$$
x_i=x_{p(i)}+Q_{p(i)}d_i,\qquad Q_i=Q_{p(i)}L_i.
$$

$Q_{p(i)}d_i$ 把父坐标系下的骨段偏移转到世界坐标，再加父关节的位置。当前关节的局部旋转 $L_i$ 决定它自身的朝向，并通过递推影响后代的位置。`End Site` 相当于取 $L_i=I$。

### 对应的 SciPy 操作

在当前帧内可以用列表 `world_rot` 保存每个节点的 `Rotation` 对象。下面的片段展示如何初始化根朝向和列游标，再更新一个普通关节 `i`。变换位置用 `apply`，旋转组合用 `*`，输出用 `as_quat()`。

```python
from scipy.spatial.transform import Rotation as R

# joint_positions、joint_orientations 和 world_rot 已按 M 个节点分配。
joint_positions[0] = joint_offset[0] + frame[:3]
world_rot[0] = R.from_euler("XYZ", frame[3:6], degrees=True)
joint_orientations[0] = world_rot[0].as_quat()
cursor = 6

# 普通关节 i 的一次更新。根之后按 joint_name 顺序遍历。
p = joint_parent[i]
angles = frame[cursor:cursor + 3]
cursor += 3
local_rot = R.from_euler("XYZ", angles, degrees=True)
world_rot[i] = world_rot[p] * local_rot
joint_positions[i] = joint_positions[p] + world_rot[p].apply(joint_offset[i])
joint_orientations[i] = world_rot[i].as_quat()
```

遇到末端点时，跳过读取角度和移动游标的步骤。它的局部旋转是单位旋转，`world_rot[p] * R.identity()` 等价于直接继承 `world_rot[p]`。位置仍按父节点的世界朝向计算：

```python
p = joint_parent[i]
world_rot[i] = world_rot[p]
joint_positions[i] = joint_positions[p] + world_rot[p].apply(joint_offset[i])
joint_orientations[i] = joint_orientations[p]
```

这里 `joint_orientations[p]` 已经是 `(x, y, z, w)` 四元数，直接复制这一行即可。如果用矩阵表示旋转，单位矩阵应与父旋转矩阵用 `@` 相乘。遍历完一帧时，可用 `assert cursor == frame.size` 检查通道是否恰好读完。角度单位和单位旋转的三种表示见 [SciPy 语法](#scipy-语法旋转构造组合和转换)。

### 从父节点的四元数恢复 `Rotation`

如果只用 `joint_orientations` 保存朝向，每行取出来是形状为 `(4,)` 的 NumPy 数组。需要用父节点朝向旋转 `OFFSET` 或和局部旋转组合时，先用 `R.from_quat(joint_orientations[p])` 将父四元数转回 SciPy 的 `Rotation` 对象。对四元数数组直接调用 `.apply()` 会报 `AttributeError`。普通关节和末端点都可以共用下面的位置计算：

```python
p = joint_parent[i]
parent_rot = R.from_quat(joint_orientations[p])
joint_positions[i] = joint_positions[p] + parent_rot.apply(joint_offset[i])

if joint_name[i].endswith("_end"):
    joint_orientations[i] = joint_orientations[p]
else:
    local_rot = R.from_euler("XYZ", frame[cursor:cursor + 3], degrees=True)
    cursor += 3
    joint_orientations[i] = (parent_rot * local_rot).as_quat()
```

`R.from_quat()` 把四元数数组转为旋转对象，`.as_quat()` 把旋转对象转回数组。两边使用的分量顺序都是 `(x, y, z, w)`。如果采用前面保存 `world_rot` 的写法，可直接使用 `world_rot[p]` 做这些运算。参见 [SciPy Rotation 文档](https://docs.scipy.org/doc/scipy-1.9.1/reference/generated/scipy.spatial.transform.Rotation.html)。

可以先用两关节的小例子推导并验证：根在 $(1,2,3)$，绕 $Z$ 轴正转 $90^\circ$，子偏移为 $(1,0,0)$，则子位置为 $(1,3,3)$。给子关节再加一个局部旋转，子位置保持 $(1,3,3)$，它的子节点位置会随之变化。另一项检查是每条骨段的 $\lVert x_i-x_{p(i)}\rVert$ 始终等于 $\lVert d_i\rVert$。用 `np.allclose` 检查浮点结果，再看 `part2_one_pose` 和 `part2_animation`。

## 任务一 Part 3：把 A-Pose 动作转换到 T-Pose

这两个文件的关节名集合一致，出现顺序不同。例如右腿在 A-Pose 文件里先于躯干，在 T-Pose 文件里排在躯干之后。先分别建立通道字典，再查源关节的列、写目标关节的列。使用 A 文件的帧数和根运动，以及 T 文件的骨架和目标列顺序。两批关节的数量刚好相同，仍应显式区分它们的列顺序。

**坐标基的变化。** 肩膀下垂体现在 [A_pose_run.bvh](../data/A_pose_run.bvh) 的手臂 `OFFSET` 内。例如左肘相对左肩的偏移，在 T 中约为 $(0.245,0,0)$，在 A 中约为 $(0.173,-0.173,0)$。定义 $B_i$ 为把关节 $i$ 的 T 坐标表示换到 A 坐标表示的固定旋转。两副骨架对应的偏移近似满足 $d_i^A=B_{p(i)}d_i^T$。用 T 骨架复现 A 的世界骨段方向时，可令 $Q_i^T=Q_i^A B_i$。将此式代入 FK 的旋转递推：

$$
L_i^T=(Q_{p(i)}^T)^{-1}Q_i^T
=(B_{p(i)})^{-1}L_i^A B_i.
$$

对这对课程文件，可取左肩及其后代的 $B$ 为 $R_z(-45^\circ)$，右肩及其后代为 $R_z(45^\circ)$，其他关节为单位旋转。于是肩部用 $L^A B$，肘和腕用 $B^{-1}L^A B$。末端只贡献偏移。对每个有旋转列的关节，可把形状 `(N, 3)` 的欧拉角一次交给 SciPy，合成后转回 `XYZ` 角度写入目标列。欧拉角在奇异位形附近有多种等价写法，验证时比较姿态。

**自检**：先令所有源旋转为单位旋转，检查 T 骨架的手臂是否还原出 A 骨架的下垂方向。再给肘加一个非零转角，分别跑 A 骨架原动作和 T 骨架转换后的 FK，比较按名字对齐的世界关节位置。两副骨架的偏移仅有小数舍入误差，适合用容差比较。

## 任务一 Part 4：重定向任意 BVH（选做）

- **解析外部数据。** 保留每个节点声明的 `CHANNELS` 顺序。对旋转列按实际轴序解释，平移按轴名放回对应分量。先用一小段动作验证坐标轴（朝上、朝前、左右手约定）、长度单位和 `Frame Time`。若 $S$ 将源坐标分量换成目标坐标分量，位置和偏移用 $Sv$ 再乘长度换算系数，旋转矩阵用 $SRS^{-1}$。
- **建立对应关系。** 用字典记录“目标关节 → 源关节”。核对父子拓扑，有些骨骼会多出脊椎、手指或扭转关节。多段映射到单段时，按路径合成局部旋转；单段映射到多段时，可先选一段承载主旋转，再按需要分配剩余旋转。对缺少对应关系的目标关节先保留静止姿态或沿用父节点的运动。
- **对齐静止姿态与比例。** 同拓扑部分可以复用 Part 3 的坐标基转换。一般情况下，一根骨段向量只约束它的指向，绕自身轴的扭转还需要第二个参考方向（例如另一根骨段）或显式约定。骨长不同就保留目标骨长，可按身高或腿长比例调整根位移，再用 IK 修正脚掌接触和手部落点。先检查单帧、再检查走路时的脚滑和方向。

可用本地两个 BVH 先测试“同骨架但顺序不同”，再试 [LaFAN1 数据集](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)。

## 任务二 Part 1：固定一点，让手到达目标

### 找出固定点和受影响的分支

`MetaData.root_joint` 和 `end_joint` 在当前代码中存的是**关节名**。`get_path_from_root_to_end()` 返回四项 `path, path_name, path1, path2`。`path` 按“固定点 → 最近公共祖先 → 末端”排列。`path1` 保留末端往祖先方向的那一段（不含公共祖先），`path2` 从固定点到公共祖先（包含公共祖先）。简单测试固定 `RootJoint`，困难测试固定 `lToeJoint_end`，两者的目标节点都是 `lWrist_end`。

**用 `list.index()` 查关节索引。** `self.joint_name.index(self.end_joint)` 在关节名列表里查找末端关节名，返回第一个匹配项的整数索引。索引从 `0` 开始，找不到时会抛出 `ValueError`。

```python
joint_name = ["RootJoint", "lWrist", "lWrist_end"]
end_joint = "lWrist_end"
end_id = joint_name.index(end_joint)  # 2
path1 = [end_id]                     # [2]
```

在 `MetaData` 中，`path1 = [self.joint_name.index(self.end_joint)]` 用末端索引初始化路径。接着，`self.joint_parent[path1[-1]]` 通过路径最后一个关节的索引查出它的父关节。只要父索引不是 `-1`，就把它追加到路径，继续沿骨架向上查找。

脚到手的路径先逆着原 BVH 父子方向走，再顺着方向走。计算时可以把固定点作为遍历起点，保留原始父子关系以确定每条边的变换方向。给定世界姿态，可以恢复原树的边变换：

$$
L_i = Q_{p(i)}^{-1}Q_i,\qquad d_i = Q_{p(i)}^{-1}(x_i-x_{p(i)}).
$$

原树父到子的递推为 $(Q_i,x_i)=(Q_pL_i,x_p+Q_pd_i)$。如果已知子节点，反推父节点可用 $Q_p=Q_iL_i^{-1}$ 和 $x_p=x_i-Q_pd_i$。这样能固定脚的世界变换，同时更新骨盆、手臂及随动分支。按反向边做增量时，可绕原子关节的位置转动父侧整棵活动子树。顺向边则绕子关节的位置转动子侧子树。固定点上的旋转是否开放，可根据任务约束单独决定。

### 用 CCD 练习单关节旋转

循环坐标下降（CCD）每次选一个旋转支点，从靠近手的关节逐个向固定点处理。设支点为 $c$、当前手位置为 $s$、目标为 $t$，计算 $u=s-c$、$v=t-c$。单位旋转轴来自叉积 $u\times v$，转角用：

$$
\theta=\operatorname{atan2}(\lVert u\times v\rVert,\ u\cdot v).
$$

Python 中对应 `np.cross`、`np.dot`、`np.linalg.norm` 和 `np.arctan2`。把单位轴乘以弧度后传给 `R.from_rotvec`，得到世界空间增量 $\Delta Q$。对支点所带动的所有节点 $j$，应用 $x'_j=c+\Delta Q(x_j-c)$ 和 $Q'_j=\Delta Q Q_j$，下一次迭代使用更新后的姿态。点向量过短时跳过该关节；两向量近乎同向时无需转动，反向时选择与 $u$ 垂直的稳定轴做 $180^\circ$ 转动。

每轮计算 `np.linalg.norm(t - s)`。可达目标按说明检查误差是否在 `0.01` 内，并设迭代次数上限。目标到固定点的距离超过整条链的骨长之和时一定不可达，关节活动限制也可能缩小可达范围。可限制每步转角，保留误差最小的姿态。实时测试传入的是上一帧求出的姿态，可用作下一次求解的初值。

### 用雅可比转置法求解 Part 1

#### 确定旋转支点和活动侧

`joint_positions` 和 `joint_orientations` 已经保存了当前姿态的**世界位置和世界四元数**。可以直接维护这两组数据，以绕世界 X、Y、Z 轴的小旋转作为优化变量。每个可动支点有三个增量分量，单位是弧度，无需将四元数拆成欧拉角。

`path` 按**固定点 → 手末端**排列。遍历相邻节点 `(u, v)`，查原骨架的 `joint_parent`，将原父、子节点分别记为 $p,c$。不论这条边在 `path` 中朝哪个方向走，旋转支点都是**原子关节 $c$ 的当前位置**。从树上暂时去掉这条边，包含 `v` 的连通部分就是活动侧，它包含手和需要一起转动的旁支。可以用原骨架的父子索引建立邻接表，在求解前收集每条边的活动节点列表。`End Site` 没有独立旋转自由度，其连接边不作为优化变量。

| 沿 IK 路径经过的边 | 世界支点 | 活动侧 |
| --- | --- | --- |
| `lShoulder → lElbow`，沿原骨架从父到子 | 左肘的位置 | 左肘、左腕和手末端一起转动 |
| `lHip → RootJoint`，沿原骨架从子到父 | 左髋的位置 | 腰部和手所在的一侧一起转动，左髋及通向固定脚的一侧保持原位 |

`simple` 固定腰部，路径全是原骨架的正向边。`hard` 路径从左脚趾末端沿反向边到腰部，再沿正向边到手。两者都保留原来的 `joint_parent`，只根据路径选择活动侧。如果用原骨架的局部旋转重算 FK，沿子到父才用 $Q_p=Q_cL_c^{-1}$ 和 $x_p=x_c-Q_p d_c$。直接更新世界姿态时，两个方向使用相同的世界增量。

#### 从末端位移推到角度增量

设手的当前世界位置为 $s$，目标位置为 $t$，第 $i$ 个支点的世界位置为 $c_i$。**每个关节都用自己的支点和同一个手末端**，即 $r_i=s-c_i$。绕世界单位轴 $a$ 转 $\varepsilon$ 弧度时，手绕支点运动，有

$$
s(\varepsilon)=c_i+\operatorname{Rot}(a,\varepsilon)r_i,\qquad
\left.\frac{\partial s}{\partial\varepsilon}\right|_{\varepsilon=0}=a\times r_i.
$$

$a\times r_i$ 是**正转一点时手的位移导数**。按世界 X、Y、Z 轴排成三列，得到一个支点的 $3\times3$ 雅可比分块 $J_i$。$K$ 个支点的分块横向拼接，得到 $J=[J_1\ \cdots\ J_K]\in\mathbb{R}^{3\times3K}$。每行对应手的一个位置分量，每列对应一个绕世界轴转动的自由度。

令误差 $e=t-s$，损失为 $E=\tfrac12\|s-t\|^2$。链式法则给出

$$
\frac{\partial E}{\partial\theta_j}=(s-t)\cdot J_{:,j},
\qquad -\nabla_\theta E=J^\mathsf{T}e,
\qquad \Delta\theta=\alpha J^\mathsf{T}e.
$$

和 $e$ 做点积是为了判断该轴引起的手部位移是否朝向目标。点积为正就应正转，为负就应反转，为零说明该轴对缩小误差没有一阶效果。例如手在支点的世界 $+X$ 方向时，绕 $+Z$ 正转会让手往 $+Y$ 移动。目标在手的上方就应正转，在下方就应反转。两种情况下 $J$ 的这一列相同。

`alpha` 是学习率，控制每轮实际转多少。对单个支点，三个点积也可以用 $\alpha(r_i\times e)$ 一次算出。完整雅可比转置法用**同一份当前姿态**计算所有增量：

```python
axes = np.eye(3)
hand_pos = joint_positions[end_id]
jac = np.column_stack([
    np.cross(axes, hand_pos - joint_positions[pivot_id]).T
    for pivot_id, _ in updates
])
error = target_pos - hand_pos
deltas = (alpha * (jac.T @ error)).reshape(-1, 3)
```

这里 `updates` 按 `path` 顺序保存每个可动支点的 `(pivot_id, moving_ids)`。也可以逐个算 `delta_i` 再统一应用，结果与拼接雅可比相同。如果算完一个支点就立刻更新，下一个支点会用到新的手位置和误差，这属于**逐关节梯度下降**。两种计算顺序分别类似 Jacobi 和 Gauss–Seidel 更新。雅可比矩阵（Jacobian）在两种方法中都可以用来算梯度。

#### 应用增量并检查收敛

算完本轮所有增量后，按 `path` 从固定点到手依次应用。增量沿用本轮预先算好的值。每次都重新读取**此刻的支点位置**，因为之前应用的增量可能已经移动了它。对活动侧的每个节点，用 $\Delta R=\operatorname{RotVec}(\delta)$ 更新世界位置和朝向：

$$
x'=c_i+\Delta R(x-c_i),\qquad Q'=\Delta R\,Q.
$$

```python
from scipy.spatial.transform import Rotation as R

for (pivot_id, moving_ids), delta in zip(updates, deltas):
    pivot = joint_positions[pivot_id].copy()
    delta_rot = R.from_rotvec(delta)
    joint_positions[moving_ids] = pivot + delta_rot.apply(
        joint_positions[moving_ids] - pivot
    )
    old_rot = R.from_quat(joint_orientations[moving_ids])
    joint_orientations[moving_ids] = (delta_rot * old_rot).as_quat()
```

这里 `moving_ids` 用索引列表或一维整数数组。位置绕支点转，世界朝向左乘同一个增量，四元数仍按 `(x, y, z, w)` 保存。`hard` 的腿部反向段也直接用 `delta_rot`。每轮完成后重新测量 `np.linalg.norm(target_pos - joint_positions[end_id])`。如果误差反而变大，可恢复本轮之前的姿态，将 `alpha` 减半重试。达到 `0.01` 的距离要求或迭代上限后，返回世界位置和四元数，交给 Viewer 显示。

#### 可选：阻尼最小二乘

也可以保留雅可比和姿态更新代码，把计算增量的步骤换成阻尼最小二乘。它在线性近似下缩小末端误差，同时惩罚过大的角度增量。对单手用 `np.linalg.solve` 解三维线性系统，再按支点拆分增量。参见 [Buss 的雅可比 IK 推导](https://mathweb.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf)。

```python
# jac: (3, D), error: (3,), damping: 正数
rows = jac.shape[0]
system = jac @ jac.T + damping**2 * np.eye(rows)
delta = jac.T @ np.linalg.solve(system, error)
```

**自检**：先用 `part1_simple`，再切到 `part1_hard`。可以对某一轴施加很小的正负角度，用两次手位置的差除以角度差，核对雅可比中该轴的一列。单独更新 `lHip`–`RootJoint` 这条边时，左脚应保持原位，腰和手应一起移动。检查每条骨段长度、末端误差和四元数范数，再用 `part1_animation` 检查交互时的稳定性。

## 任务二 Part 2：在 BVH 动作上修正手的位置

每一帧先用 FK 算出 BVH 的世界姿态。调用器将固定点设为 `lShoulder`，目标末端设为 `lWrist`。构造目标时使用 BVH 的 `RootJoint` 和该帧的朝向。函数注释中“相对于根节点前进方向的 XZ 偏移”意味着角色转身时，水平目标也跟随转身。

以本课程 $+Z$ 朝前的约定为例，先用根朝向旋转局部前向量 $(0,0,1)$，投影到 $XZ$ 平面后归一化，得到水平前向 $f$。用 $u=(0,1,0)$ 作为世界向上，令 $r=u\times f$ 为水平局部 $+X$ 方向。用 $f$ 和 $r$ 合成偏移：

$$
t = x_{\mathrm{root}} + \mathrm{relative\_x}\ r + \mathrm{relative\_z}\ f,\qquad t_y=\mathrm{target\_height}.
$$

若前向投影几乎为零，可以沿用上一帧有效的水平朝向，或用局部 $+X$ 的水平投影建立朝向。绝对高度直接写入世界 $Y$。可用根朝向为单位旋转和根绕 $Y$ 轴转 $90^\circ$ 的两帧手算验证方向。

在该帧的肩、肘、腕链上求解，保持肩原点固定，可旋转肩与肘来推动手腕。绕腕本身旋转只改变其朝向和后代，腕原点停在原处。手部末端随腕一起更新，链外的躯干和腿沿用这帧 BVH。检查转弯帧的相对水平偏移、腕的绝对高度和链外各点的世界姿态。

## 任务二 Part 3：同时求解两只手（选做）

示例仍固定左脚。`MetaData.end_joint` 只预填了 `lWrist_end`，右侧需要另取 `rWrist_end` 并找出从固定点到右手的路径。两条链共享腿部和躯干的控制量，因此调整一侧也可能带动另一侧。

把误差和雅可比按手拼在一起，共享自由度沿用同一列。某个自由度只影响一只手时，另一只手对应的列块填零：

$$
e=\begin{bmatrix}t_L-s_L\\ t_R-s_R\end{bmatrix},\qquad
J=\begin{bmatrix}J_L\\J_R\end{bmatrix}\in\mathbb R^{6\times D}.
$$

Python 可以用 `np.concatenate([e_left, e_right])` 和 `np.vstack([jac_left, jac_right])`。将拼接结果交给 Part 1 的阻尼求解，`np.eye(rows)` 会得到 $6\times6$ 单位矩阵。若两手需不同权重，可以用 $\sqrt{w_L}$ 和 $\sqrt{w_R}$ 分别缩放对应的三行误差和雅可比。先从等权开始，分别记录两手距离，可达时检查它们是否都低于 `0.01`。也可以交替做单手 CCD，每轮重新测量两手误差，并限制共享关节的步长，观察是否相互拉扯。

## Python 语法：读取 BVH、记录树和查找关节

### 逐行读文件和拆字段（任务一 Part 1）

`with open(...) as f` 会在代码块结束时关闭文件。`for line in f` 每次读取一行。`continue` 跳过本轮，`break` 结束循环。

**`line.split()` 如何处理空格？** 不传分隔符时，`split()` 按空白切分，返回字符串列表。开头和结尾的空白会被忽略，中间连续的空格或制表符会被视为一个分隔符，因此无需先调用 `strip()`。`line.lstrip()` 只去掉开头的空白，返回的仍是字符串。

```python
line = "    OFFSET   0.100000  -0.051395   0.000000\n"
fields = line.split()  # ['OFFSET', '0.100000', '-0.051395', '0.000000']
line.lstrip()          # 'OFFSET   0.100000  -0.051395   0.000000\n'
"    {".split()        # ['{']
"    }".split()        # ['}']
" \t\n".split()        # []
```

解析 `OFFSET` 时，可以用 `fields[0]` 判断关键字，再用 `fields[1:4]` 取出三个数值字段，交给 `float()` 转换。花括号切分后仍在列表中，可以用于判断层级。空白行返回 `[]`，所以先用 `if not fields: continue`，再访问 `fields[0]`。

**用切片识别 `End Site`。** `tokens[:2]` 等同于 `tokens[0:2]`，从索引 0 开始，到索引 2 之前结束，因此取的是索引 0 和 1。如果列表不足两个元素，切片只返回已有元素，和 `["End", "Site"]` 比较会得到 `False`。

```python
tokens = "    End Site".split()
tokens[:2] == ["End", "Site"]  # True
["}"][:2] == ["End", "Site"]   # False
```

```python
def read_offsets(bvh_path):
    offsets = []
    with open(bvh_path, "r", encoding="utf-8") as f:
        for line in f:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "MOTION":
                break
            if fields[0] == "OFFSET":
                offsets.append([float(value) for value in fields[1:4]])
    return offsets
```

这段例子只提取偏移。读取完整骨架时，还需要用栈跟踪每条 `OFFSET` 所属的节点。参见 [文件读取](https://docs.python.org/3/tutorial/inputoutput.html#reading-and-writing-files)和 [字符串拆分](https://docs.python.org/3/library/stdtypes.html#str.split)。

### 用 Python 列表当栈（任务一 Part 1）

`stack = []` 创建一个空列表，可以直接当作栈使用。栈遵循**后进先出**，最后入栈的元素最先出栈。

| 操作 | 写法 | 含义 |
| --- | --- | --- |
| 创建空栈 | `stack = []` | 初始没有元素 |
| 入栈 | `stack.append(value)` | 将元素加到列表末尾，也就是栈顶 |
| 查看栈顶 | `stack[-1]` | 读取栈顶元素，列表保持原样 |
| 出栈 | `value = stack.pop()` | 移除并返回栈顶元素 |
| 判断是否为空 | `if not stack:` | 栈为空时进入此分支 |

在 `walk60.bvh` 中，栈保存当前尚未闭合的节点索引。读到新节点声明时，先用 `stack[-1] if stack else -1` 得到父索引，再把新节点入栈。读到 `OFFSET` 时，栈顶是该偏移所属的节点。读到对应的 `}` 时，弹出栈顶。

```python
stack = []
stack.append(0)    # 读到 ROOT RootJoint，栈为 [0]
parent = stack[-1] # 读到 JOINT lHip，先记下父索引 0
stack.append(1)    # 再把 lHip 入栈，栈为 [0, 1]
# lHip 的子节点都已出栈，接下来读到 lHip 自己的 }。
closed = stack.pop()  # closed 为 1，栈恢复为 [0]
```

空列表上调用 `stack[-1]` 或 `stack.pop()` 会抛出 `IndexError`。另外，根节点的父索引 `-1` 只表示没有父节点，用它访问关节列表会取到最后一个关节。参见 [Python 官方教程：列表用作栈](https://docs.python.org/3/tutorial/datastructures.html#using-lists-as-stacks)。

### 遍历、解包与通道映射（任务一 Part 1、3 和任务二）

| 写法 | 在 Lab 1 中的用途 |
| --- | --- |
| `for i, name in enumerate(joint_name):` | 同时取得关节索引和名字 |
| `name_to_idx = {name: i for i, name in enumerate(joint_name)}` | 按名字查询索引，如 `name_to_idx["lWrist"]` |
| `for i, (name, parent) in enumerate(zip(joint_name, joint_parent)):` | 同时遍历两个列表。先确认列表等长，`zip` 会在最短输入结束时停止 |
| `groups["lElbow"] = slice(start, start + 3)` | 保存左肘的三列。用 `motion[:, groups["lElbow"]]` 读取所有帧 |
| `path, path_names, path1, path2 = meta_data.get_path_from_root_to_end()` | 将方法返回的四项分别赋给变量 |
| `for joint_id in reversed(path[:-1]):` | 从末端附近向固定点倒序遍历，跳过末端。每次更新前仍需判断支点和受影响的分支 |

`a[start:stop]` 包含 `start`，到 `stop` 前结束。源、目标 BVH 各建一份列映射，通道游标按声明的列数递增。必需的关节可用 `mapping[name]` 查询，找不到会抛出 `KeyError`。外部数据的可选关节可用 `mapping.get(name)`，缺项时判断结果是否为 `None`。参见 [Python 字典与遍历](https://docs.python.org/3/tutorial/datastructures.html#dictionaries)。

## NumPy 语法：数组形状、批处理和数值检查

| 写法 | 用途与形状 |
| --- | --- |
| `offset = np.asarray(offsets, dtype=np.float64)` | 将偏移列表转成 `(M, 3)` 浮点数组 |
| `pos = np.zeros((M, 3))`、`quat = np.zeros((M, 4))` | 预分配 FK 输出。全零四元数只是占位，每一行都应写入有效旋转 |
| `frame = motion[frame_id]`、`angles = motion[:, cols]` | 整数取一行会去掉帧轴，切片取三列保留 `(N, 3)` |
| `pos[ids]`、`pos[ids] = updated` | 用索引列表取出或写回一组关节。取出的数组是副本，直接赋给原数组才能写回 |
| `X * Y`、`X @ Y`、`X.T` | 逐元素乘、矩阵乘、转置。`.T` 会反转所有轴，批量矩阵只交换最后两轴可用 `swapaxes(-1, -2)` |
| `np.dot(u, v)`、`np.cross(u, v)` | 对两个 `(3,)` 向量得到标量点积或 `(3,)` 叉积 |
| `np.linalg.norm(vectors, axis=-1)` | 沿最后一轴算长度，例如把 `(M, 3)` 化为 `(M,)` |
| `np.stack([left, right], axis=0)`、`np.concatenate([left, right], axis=0)` | 两个 `(3,)` 向量分别拼成 `(2, 3)` 和 `(6,)` |
| `np.isfinite(out).all()`、`np.allclose(actual, expected, atol=1e-6, rtol=0)` | 检查输出是否全为有限值，以及是否满足指定的绝对误差容差 |

### 从列表转换为 NumPy 数组（任务一 Part 1）

`part1_calculate_T_pose` 的类型要求针对返回值。可以把模板中的 `None` 换成空列表，用 `append()` 逐项收集数据。`joint_name` 和 `joint_parent` 直接返回列表，`joint_offset` 在返回前用 `np.asarray(..., dtype=float)` 转成浮点数组。

```python
import numpy as np

joint_name = []
joint_parent = []
joint_offset = []

# 以 walk60.bvh 的根节点和 lHip 为例。
joint_name.append("RootJoint")
joint_parent.append(-1)
joint_offset.append([0.0, 0.0, 0.0])

joint_name.append("lHip")
joint_parent.append(0)
joint_offset.append([0.100000, -0.051395, 0.000000])

joint_offset = np.asarray(joint_offset, dtype=float)
assert joint_offset.shape == (len(joint_name), 3)  # 此处为 (2, 3)
# 在函数中返回 joint_name, joint_parent, joint_offset
```

外层列表每项对应一个关节，内层列表依次保存 `x`、`y`、`z`，所以有 `M` 个关节时形状是 `(M, 3)`。用 `append([x, y, z])` 加入整行，转换前确认每个关节都有三个偏移值。参见 [NumPy `asarray` 文档](https://numpy.org/doc/1.23/reference/generated/numpy.asarray.html)。

### 广播与批量归一化

广播可以直接从一组关节位置 `(K, 3)` 里减去一个支点 `(3,)`。批量归一化时，保留长度数组的最后一维，让每行除以自己的长度。

```python
import numpy as np

points = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 0.0], [1.0, 1.0, 0.0]])
pivot = np.array([1.0, 1.0, 0.0])
vectors = points - pivot
lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)  # (3, 1)
directions = np.divide(
    vectors, lengths, out=np.zeros_like(vectors), where=lengths > 1e-8,
)
assert np.allclose(directions, [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
```

过短向量的方向留为零，CCD 中可以据此跳过本次支点更新。普通切片如 `motion[:, 3:6]` 与原数组共享内存，单独编辑时先 `.copy()`。参见 [NumPy 索引与切片](https://numpy.org/doc/1.23/user/basics.indexing.html)、[广播](https://numpy.org/doc/1.23/user/basics.broadcasting.html)和 [线性代数](https://numpy.org/doc/1.23/reference/routines.linalg.html)。

## SciPy 语法：旋转构造、组合和转换

| 写法 | 用途 |
| --- | --- |
| `R.identity()` | 构造单位旋转，例如无旋转通道的末端 |
| `R.from_euler("XYZ", angles, degrees=True)` | 从 BVH 欧拉角构造旋转，支持 `(3,)` 或 `(N, 3)` 输入 |
| `R.from_quat(quat)`、`R.from_matrix(matrix)` | 读四元数 `(x, y, z, w)` 或旋转矩阵 |
| `R.from_rotvec(axis * angle_rad)` | 用单位轴和弧度角构造旋转，例如 CCD 中的一步 |
| `parent * local`、`world_delta * current` | 分别组合父子旋转、施加世界坐标系下的增量 |
| `parent.inv().apply(child_pos - parent_pos)` | 将世界位移变回父关节局部坐标 |
| `rot.as_quat()`、`rot.as_matrix()`、`rot.as_euler("XYZ", degrees=True)` | 分别输出给作业接口、用于矩阵运算、写回 BVH 动作列 |
| `(expected.inv() * actual).magnitude()` | 比较两个旋转的相对转角，单位为弧度 |

**欧拉角的单位。** 参数名是 `degrees`。对 `R.from_euler()`，`degrees=True` 按度解释输入，默认的 `degrees=False` 按弧度解释输入。`walk60.bvh` 的旋转通道单位是度，可以直接传入读出的角度并设 `degrees=True`。对 `as_euler()`，`degrees=True` 则让输出使用度，适合写回 BVH。

```python
import numpy as np
from scipy.spatial.transform import Rotation as R

rot_deg = R.from_euler("XYZ", [0, 0, 90], degrees=True)
rot_rad = R.from_euler("XYZ", [0, 0, np.pi / 2])  # 默认按弧度
assert np.allclose(rot_deg.as_matrix(), rot_rad.as_matrix())
assert np.allclose(rot_deg.as_quat(), [0, 0, np.sqrt(0.5), np.sqrt(0.5)])
```

**单位旋转和单位矩阵。** `R.identity()` 返回 SciPy 的 `Rotation` 对象。用 `.as_matrix()` 可得到与 `np.eye(3)` 相同的 $3\times3$ 单位矩阵，用 `.as_quat()` 可得到 `[0, 0, 0, 1]`。组合两个 `Rotation` 对象用 `*`，组合两个旋转矩阵用 `@`。四元数数组上的 `*` 是逐元素相乘。末端点继承父朝向时，直接复制父四元数即可。

```python
identity = R.identity()
identity_matrix = np.eye(3)
assert np.allclose(identity.as_matrix(), identity_matrix)
assert np.allclose(identity.as_quat(), [0, 0, 0, 1])
assert np.allclose((rot_deg * identity).as_matrix(), rot_deg.as_matrix())
assert np.allclose(rot_deg.as_matrix() @ identity_matrix, rot_deg.as_matrix())
```

下面用两帧局部旋转验证组合顺序。`R.apply` 接受单个向量 `(3,)` 或一组向量 `(N, 3)`，也可将一组旋转分别施加到同一个向量。

```python
import numpy as np
from scipy.spatial.transform import Rotation as R

parent = R.from_euler("Z", 90, degrees=True)
local = R.from_euler("XYZ", [[0, 0, 0], [0, 0, 90]], degrees=True)
world = parent * local
directions = world.apply([1.0, 0.0, 0.0])
assert world.as_quat().shape == (2, 4)
assert np.allclose(directions, [[0, 1, 0], [-1, 0, 0]], atol=1e-12)
```

多帧重定向可以把整个 `motion[:, cols]` 传给 `R.from_euler`，转回欧拉角后结果仍是 `(N, 3)`。参见 [SciPy 1.9.1 Rotation API](https://docs.scipy.org/doc/scipy-1.9.1/reference/generated/scipy.spatial.transform.Rotation.html)。


## PyTorch 基础：从可微 FK 得到梯度和雅可比

当前 [uv 配置](../pyproject.toml) 已提供 NumPy 和 SciPy。上面的 FK、CCD 和解析雅可比可以直接用它们完成。PyTorch 是练习可微 IK 的可选工具，若采用它，课程 README 的依赖版本限制同样适用。

- **张量与维度。** 用浮点张量表示关节参数和目标，统一 `dtype` 和 `device`。`torch.stack` 增加一个维度，适合把计算得到的标量拼成位置；`torch.cat` 沿已有维度拼接，可把两只手的 `(3,)` 位置拼成 `(6,)`。批量 FK 时可约定局部旋转矩阵为 `(N, M, 3, 3)`，用 `@` 组合父子旋转。
- **计算图和链式法则。** 将待调整的角度张量设为 `requires_grad=True`，用 `torch.sin`、`torch.cos`、`@` 等运算一路构造末端 $s(\theta)$。标量目标 $\tfrac12\lVert s-t\rVert^2$ 对关节角的梯度为 $J^\mathsf{T}(s-t)$。`loss.backward()` 把梯度累加到叶子张量的 `.grad`；循环调用前先清零。`torch.autograd.functional.jacobian(f, theta)` 则直接返回向量函数的各个偏导，可配合前面的阻尼更新。
- **求解循环。** 使用梯度下降时，在 `torch.no_grad()` 中更新待优化参数。使用雅可比方法时，每步先重新计算姿态和雅可比，再解线性系统。保持从角度到末端的整条路径都由 PyTorch 运算构成。SciPy 转换、`detach()`、`item()` 和转 NumPy 可放在读入常量或计算结束后。送回作业接口时，用 `tensor.detach().cpu().numpy()` 转回数组。

下面的二维两连杆例子有两个转角自由度，长度均为 1。第二段的世界角度是两个局部角度之和，因此能直接看到**父关节如何影响下游**。在三维作业里，把角度相加换成旋转矩阵组合，把每条边的二维向量换成三维偏移。

```python
import torch

def endpoint(theta):
    a, b = theta.unbind()
    return torch.stack((
        torch.cos(a) + torch.cos(a + b),
        torch.sin(a) + torch.sin(a + b),
    ))

theta = torch.tensor([0.3, -0.6], dtype=torch.float64, requires_grad=True)
target = theta.new_tensor([1.4, 0.5])
error = endpoint(theta) - target
loss = 0.5 * (error @ error)
loss.backward()

jac = torch.autograd.functional.jacobian(endpoint, theta)
assert jac.shape == (2, 2)
assert torch.allclose(theta.grad, jac.T @ error.detach())
```

检查偏导时，也可以给某个角度加减很小的弧度 $h$，用中心差分 $(s(\theta+h e_j)-s(\theta-h e_j))/(2h)$ 核对雅可比的第 $j$ 列，其中 $e_j$ 是第 $j$ 个参数方向的单位向量。两段完全伸直时，雅可比可能秩不足，这也是实践中要加阻尼和限制步长的原因。参见 [PyTorch 自动求导教程](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)和 [雅可比 API](https://docs.pytorch.org/docs/stable/generated/torch.autograd.functional.jacobian.html)。

### 张量语法速查

| 写法 | 在可微 FK / IK 中的用途 |
| --- | --- |
| `torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)` | 新建可优化的浮点张量，作为计算图中接收梯度的叶子 |
| `torch.as_tensor(offsets, dtype=theta.dtype, device=theta.device)` | 将骨架偏移转为与角度一致的类型与设备。转换已有数组时尽可能复用存储 |
| `theta.new_tensor([0.5, 1.0])`、`torch.zeros_like(theta)` | 按现有参数的类型和设备建立常量或同形状的零张量 |
| `torch.stack((x, y, z), dim=-1)` | 把从关节角算出的三个分量拼成位置向量，保留梯度路径 |
| `torch.cat((left, right), dim=-1)` | 把两个 `(..., 3)` 末端位置拼成 `(..., 6)` |
| `(rot @ offset.unsqueeze(-1)).squeeze(-1)` | 给向量添加尾部轴，做批量矩阵乘后去掉该轴 |
| `torch.linalg.vector_norm(error, dim=-1)`、`error.square().sum()` | 分别计算末端距离和平方误差和。后者是可直接调用 `backward()` 的标量 |
| `theta.grad = None`、`with torch.no_grad():` | 分别清除上一步累积的梯度、在更新参数时暂停记录计算图 |
| `tensor.detach().cpu().numpy()` | 把最终结果交回 NumPy 接口。需要独立编辑数组时再加 `.copy()` |

`torch.tensor([x, y, z])` 适合从普通数值构造常量。如果 `x`、`y`、`z` 已经由角度张量算出，用 `torch.stack` 保留它们到参数的求导路径。逐关节计算时，可以先把中间张量收集到 Python 列表，最后再 `stack`。参见 [PyTorch 张量教程](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)、[as_tensor](https://docs.pytorch.org/docs/stable/generated/torch.as_tensor.html)和 [no_grad](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html)。

延续上面的两连杆例子，可以手动更新角度。每轮重新从 `theta` 计算末端位置，清除旧梯度后再反向传播。`loss.item()` 可在日志里读取标量值。

```python
learning_rate = 0.1
for _ in range(10):
    theta.grad = None
    error = endpoint(theta) - target
    loss = 0.5 * error.square().sum()
    loss.backward()
    with torch.no_grad():
        theta -= learning_rate * theta.grad

with torch.no_grad():
    final_error = torch.linalg.vector_norm(endpoint(theta) - target).item()
```
