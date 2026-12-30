"""Step 1: retarget LaFAN1 BVH files to the simulated humanoid.

    python preprocessing/retarget_lafan1.py --bvh_dir PATH/TO/lafan1

Writes poselib motions to assets/motions/LaFAN1_Loco/{train,test}. The retargeting settings follow
Hybrid Latent Prior (https://github.com/jinseokbae/hybrid_latent_prior, MIT License).
"""

import argparse
from pathlib import Path

import isaacgym  # noqa: F401  (must be imported before torch)
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from isaacgymenvs.tasks.amp.poselib.poselib.core.rotation3d import (
    quat_from_angle_axis,
    quat_inverse,
    quat_mul,
    quat_rotate,
)
from isaacgymenvs.tasks.amp.poselib.poselib.skeleton.skeleton3d import SkeletonMotion, SkeletonState, SkeletonTree
from isaacgymenvs.tasks.amp.poselib.project_joints import project_joints

ROOT = Path(__file__).resolve().parents[1]
TEST_SUBJECT = "subject5"
LOCOMOTION = ("walk", "run", "sprint")
BVH_SCALE = 0.01  # LaFAN1 is stored in centimeters
ROOT_HEIGHT_OFFSET = 0.05

JOINT_MAPPING = {
    "Hips": "pelvis",
    "LeftUpLeg": "left_thigh",
    "LeftLeg": "left_shin",
    "LeftFoot": "left_foot",
    "RightUpLeg": "right_thigh",
    "RightLeg": "right_shin",
    "RightFoot": "right_foot",
    "Spine": "torso",
    "Neck": "head",
    "LeftArm": "left_upper_arm",
    "LeftForeArm": "left_lower_arm",
    "LeftHand": "left_hand",
    "RightArm": "right_upper_arm",
    "RightForeArm": "right_lower_arm",
    "RightHand": "right_hand",
}

# columns: humanoid x (forward), y (left), z (up) axes in the local frame of the BVH joint
SPINE_AXES = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
LEG_AXES = [[0, 0, -1], [1, 0, 0], [0, -1, 0]]
ARM_AXES = [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]
HIP_AXES = [[-0.15454, 0, 0.98799], [0.98799, 0, 0.15454], [0, 1, 0]]  # the pelvis is tilted by 8.89 degrees
AXES = {
    "Hips": HIP_AXES,
    "Spine": SPINE_AXES,
    "Neck": SPINE_AXES,
    "UpLeg": LEG_AXES,
    "Leg": LEG_AXES,
    "Foot": LEG_AXES,
    "Arm": ARM_AXES,
    "ForeArm": ARM_AXES,
    "Hand": ARM_AXES,
}


def axis_rotation(degrees, axis):
    return quat_from_angle_axis(torch.tensor([degrees]), torch.tensor(axis), degree=True)


def rotate_joint(rotation, index, degrees, axis):
    """Apply a rotation on the left of one joint of a (..., J, 4) quaternion tensor."""
    rotation[..., index, :] = quat_mul(axis_rotation(degrees, axis).to(rotation.dtype), rotation[..., index, :])


def read_bvh(path):
    """Read joint names, parents, offsets, root positions, local rotations (xyzw) and fps from a BVH file."""
    names, parents, offsets, channels = [], [], [], []
    stack, in_end_site = [], False
    with open(path) as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] in ("ROOT", "JOINT"):
                parents.append(stack[-1] if stack else -1)
                stack.append(len(names))
                names.append(tokens[1])
            elif tokens[0] == "End":
                in_end_site = True
            elif tokens[0] == "OFFSET" and not in_end_site:
                offsets.append([float(v) for v in tokens[1:4]])
            elif tokens[0] == "CHANNELS":
                channels.append(tokens[2:])
            elif tokens[0] == "}":
                if in_end_site:
                    in_end_site = False
                else:
                    stack.pop()
            elif tokens[0] == "Frame":  # "Frame Time: x"
                fps = round(1 / float(tokens[2]))
                break
        data = np.loadtxt(f, ndmin=2)

    root_position, rotations, start = None, [], 0
    for joint, joint_channels in enumerate(channels):
        values = data[:, start : start + len(joint_channels)]
        start += len(joint_channels)
        rotation_ids = [i for i, c in enumerate(joint_channels) if c.endswith("rotation")]
        order = "".join(joint_channels[i][0] for i in rotation_ids)
        rotations.append(Rotation.from_euler(order, values[:, rotation_ids], degrees=True).as_quat())
        if joint == 0:
            root_position = values[:, [joint_channels.index(f"{axis}position") for axis in "XYZ"]]
    return names, parents, np.array(offsets), root_position, np.stack(rotations, axis=1), fps


def load_source_motion(path):
    names, parents, offsets, root_position, rotations, fps = read_bvh(path)
    offsets = offsets * BVH_SCALE
    offsets[0] = 0  # the root offset is not part of the skeleton
    root_position = torch.from_numpy(root_position * BVH_SCALE)
    rotations = torch.from_numpy(rotations)

    # use the first frame as the rest orientation of the feet
    for side in ("Left", "Right"):
        foot = names.index(f"{side}Foot")
        rest = rotations[0, foot].clone()
        rotations[:, foot] = quat_mul(quat_inverse(rest), rotations[:, foot])
        toe = names.index(f"{side}Toe")
        offsets[toe] = quat_rotate(rest, torch.from_numpy(offsets[toe])).numpy()

    # y-up to z-up
    for degrees, axis in ((90.0, [1.0, 0.0, 0.0]), (90.0, [0.0, 0.0, 1.0])):
        rotate_joint(rotations, 0, degrees, axis)
        root_position = quat_rotate(axis_rotation(degrees, axis).to(root_position.dtype), root_position)

    tree = SkeletonTree(names, torch.tensor(parents), torch.from_numpy(offsets))
    state = SkeletonState.from_rotation_and_root_translation(tree, r=rotations, t=root_position, is_local=True)
    return SkeletonMotion.from_skeleton_state(state, fps=fps)


def source_tpose(tree, target_tpose):
    """T-pose of the BVH skeleton.

    The LaFAN1 rest pose is not a T-pose (every bone points along its local x axis), so the T-pose is given by the
    rotation between the axes of each BVH joint and those of the matching humanoid joint.
    """
    rotations = target_tpose.global_rotation[target_tpose.skeleton_tree.index("pelvis")].repeat(len(tree), 1)
    for source, target in JOINT_MAPPING.items():
        axes = torch.from_numpy(Rotation.from_matrix(AXES[source.replace("Left", "").replace("Right", "")]).as_quat())
        target_rotation = target_tpose.global_rotation[target_tpose.skeleton_tree.index(target)]
        rotations[tree.index(source)] = quat_mul(target_rotation, quat_inverse(axes.to(target_rotation.dtype)))
    return SkeletonState.from_rotation_and_root_translation(tree, rotations, torch.zeros(3), is_local=False)


def humanoid_tpose():
    tree = SkeletonTree.from_mjcf(str(ROOT / "assets/mjcf/amp_humanoid.xml"))
    pose = SkeletonState.zero_pose(tree)
    rotate_joint(pose.local_rotation, tree.index("left_upper_arm"), 90.0, [1.0, 0.0, 0.0])
    rotate_joint(pose.local_rotation, tree.index("right_upper_arm"), -90.0, [1.0, 0.0, 0.0])
    pose.root_translation[..., 2] += 0.9
    return pose


def with_root_translation(motion, root_translation):
    state = SkeletonState.from_rotation_and_root_translation(
        motion.skeleton_tree, motion.local_rotation, root_translation, is_local=True
    )
    return SkeletonMotion.from_skeleton_state(state, fps=motion.fps)


def retarget(source, target_tpose):
    motion = source.retarget_to_by_tpose(
        joint_mapping=JOINT_MAPPING,
        source_tpose=source_tpose(source.skeleton_tree, target_tpose),
        target_tpose=target_tpose,
        rotation_to_target_skeleton=torch.tensor([0.0, 0.0, 0.0, 1.0]),
        scale_to_target_skeleton=1.0,
    )
    motion = project_joints(motion)  # elbows and knees have a single degree of freedom

    # put the lowest joint of the sequence ROOT_HEIGHT_OFFSET above the ground
    root_translation = motion.root_translation.clone()
    root_translation[:, 2] += ROOT_HEIGHT_OFFSET - motion.global_translation[..., 2].min()
    return with_root_translation(motion, root_translation)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bvh_dir", type=Path, required=True, help="folder with the extracted LaFAN1 .bvh files")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/motions/LaFAN1_Loco")
    args = parser.parse_args()

    files = sorted(p for p in args.bvh_dir.rglob("*.bvh") if p.name.startswith(LOCOMOTION))
    if not files:
        raise FileNotFoundError(f"No LaFAN1 locomotion .bvh files in {args.bvh_dir}")

    target_tpose = humanoid_tpose()
    for path in tqdm(files):
        split = "test" if path.stem.endswith(TEST_SUBJECT) else "train"
        output = args.output / split / f"{path.stem}.npy"
        output.parent.mkdir(parents=True, exist_ok=True)
        retarget(load_source_motion(path), target_tpose).to_file(str(output))


if __name__ == "__main__":
    main()
