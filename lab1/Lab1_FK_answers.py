import numpy as np
from scipy.spatial.transform import Rotation as R

def load_motion_data(bvh_file_path):
    """part2 辅助函数，读取bvh文件"""
    with open(bvh_file_path, 'r') as f:
        lines = f.readlines()
        for i in range(len(lines)):
            if lines[i].startswith('Frame Time'):
                break
        motion_data = []
        for line in lines[i+1:]:
            data = [float(x) for x in line.split()]
            if len(data) == 0:
                break
            motion_data.append(np.array(data).reshape(1,-1))
        motion_data = np.concatenate(motion_data, axis=0)
    return motion_data



def part1_calculate_T_pose(bvh_file_path):
    """请填写以下内容
    输入： bvh 文件路径
    输出:
        joint_name: List[str]，字符串列表，包含着所有关节的名字
        joint_parent: List[int]，整数列表，包含着所有关节的父关节的索引,根节点的父关节索引为-1
        joint_offset: np.ndarray，形状为(M, 3)的numpy数组，包含着所有关节的偏移量

    Tips:
        joint_name顺序应该和bvh一致
    """
    # Initialize the output variables.
    joint_name = []
    joint_parent = []
    joint_offset = []
    
    # Read the bvh file and extract the joint information.
    with open(bvh_file_path, 'r', encoding='utf-8') as f:
        # Use a stack to keep track of the parent joints.
        stack = []
        
        # Read the file line by line. 
        for line in f:
            tokens = line.split()
            if (tokens[0] == "MOTION"):
                break
            elif (tokens[0] == "ROOT" or tokens[0] == "JOINT" or tokens[:2] == ["End", "Site"]):
                if tokens[0] == "JOINT":
                    name = tokens[1]
                elif tokens[:2] == ["End", "Site"]:
                    name = joint_name[stack[-1]] + "_end"
                else:
                    name = "RootJoint"
                    
                parent_index = stack[-1] if stack else -1
                joint_parent.append(parent_index)
                joint_name.append(name)
                stack.append(len(joint_name) - 1)
            elif (tokens[0] == "OFFSET"):
                joint_offset.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
            elif (tokens[0] == "}"):
                stack.pop()
            else: # HIERARCHY
                continue
    
    joint_offset = np.array(joint_offset)
    return joint_name, joint_parent, joint_offset


def part2_forward_kinematics(joint_name, joint_parent, joint_offset, motion_data, frame_id):
    """请填写以下内容
    输入: part1 获得的关节名字，父节点列表，偏移量列表
        motion_data: np.ndarray，形状为(N,X)的numpy数组，其中N为帧数，X为Channel数
        frame_id: int，需要返回的帧的索引
    输出:
        joint_positions: np.ndarray，形状为(M, 3)的numpy数组，包含着所有关节的全局位置
        joint_orientations: np.ndarray，形状为(M, 4)的numpy数组，包含着所有关节的全局旋转(四元数)
    Tips:
        1. joint_orientations的四元数顺序为(x, y, z, w)
        2. from_euler时注意使用大写的XYZ
    """
    # The total number of Root + Joints + End Sites
    num = len(joint_name)
    
    joint_positions = np.zeros((num, 3))
    joint_orientations = np.zeros((num, 4))
    
    # index for traversing motion_data
    cursor = 0
    
    for n in range(num):
        parent_node = joint_parent[n]
        
        if joint_name[n] == "RootJoint":
            # For Root
            joint_positions[n] = motion_data[frame_id, cursor:cursor+3] + joint_offset[n]
            orientation_matrix = R.from_euler('XYZ', motion_data[frame_id, cursor+3:cursor+6], degrees=True)
            joint_orientations[n] = orientation_matrix.as_quat()
            cursor += 6
        
        elif joint_name[n].endswith("_end"):
            # For End Sites
            joint_positions[n] = joint_positions[parent_node] + R.from_quat(joint_orientations[parent_node]).apply(joint_offset[n])
            orientations_matrix = R.from_quat(joint_orientations[parent_node]) * R.identity()
            joint_orientations[n] = orientations_matrix.as_quat()
                 
        else:
            # For Joints
            joint_positions[n] = joint_positions[parent_node] + R.from_quat(joint_orientations[parent_node]).apply(joint_offset[n])
            local_rotation = R.from_euler('XYZ', motion_data[frame_id, cursor:cursor+3], degrees=True)
            orientation_matrix = R.from_quat(joint_orientations[parent_node]) * local_rotation   
            joint_orientations[n] = orientation_matrix.as_quat()
            cursor += 3
            
    return joint_positions, joint_orientations


def part3_retarget_func(T_pose_bvh_path, A_pose_bvh_path):
    """
    将 A-pose的bvh重定向到T-pose上
    输入: 两个bvh文件的路径
    输出: 
        motion_data: np.ndarray，形状为(N,X)的numpy数组，其中N为帧数，X为Channel数。retarget后的运动数据
    Tips:
        两个bvh的joint name顺序可能不一致哦(
        as_euler时也需要大写的XYZ
    """
    T_name, T_parent, T_offset = part1_calculate_T_pose(T_pose_bvh_path)
    A_name, A_parent, A_offset = part1_calculate_T_pose(A_pose_bvh_path)
    
    assert len(T_name) == len(A_name)
    
    # save the mapping between name and corresponding column index in motion_data
    # RootJoint always has 6 channels from column 0 to 5
    def get_joint_mapping(joint_name):
        mapping = {"RootJoint": slice(3, 6)}
        cursor = 6
        
        for name in enumerate(joint_name):
            if name == "End Site":
                continue
            mapping[name] = slice(cursor, cursor + 3)
            cursor += 3
        
        return mapping
    T_mapping = get_joint_mapping(T_name)
    A_mapping = get_joint_mapping(A_name)
    
    A_motion_data = load_motion_data(A_pose_bvh_path)
    motion_data = np.zeros_like(A_motion_data)
    
    identity = R.identity()
    basis_overrides = {
        "LShoulder": R.from_euler('Z', -45, degrees=True),
        "RShoulder": R.from_euler('Z', 45, degrees=True)
    }
    basis = []  
    for name, parent in zip(T_name, T_parent):
        if name not in A_mapping:
            raise ValueError(f"Joint {name} not found in A-pose bvh file.")
        inherited = identity if parent == -1 else basis[parent]
        basis.append(inherited * basis_overrides.get(name, identity))
        
    
    return motion_data
