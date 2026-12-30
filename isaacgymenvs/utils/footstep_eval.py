import numpy as np
import torch

from collections import defaultdict

def compute_footstep_metrics(estim_footstep, goal_footstep):
    """compute evaluation metrics related to footstep

    Args:
        estim_footstep (np.array): footstep tensor generated from the simulator
        goal_footstep (np.array): goal footstep tensor
    Returns:
        dict["step_num"]: difference of total footstep count in the episode
        dict["step_dist"]: distance between i-th footstep
    """
    metrics = defaultdict(list)

    for idx in range(len(estim_footstep)):
        estim_step_index = np.where(estim_footstep[idx] > 0)[0]
        goal_step_index = np.where(goal_footstep[idx] > 0)[0]

        estim_step_num = len(estim_step_index)
        goal_step_num = len(goal_step_index)
        step_num_diff = abs(estim_step_num - goal_step_num)

        min_step_num = min(estim_step_num, goal_step_num)
        step_distance = abs(estim_step_index[:min_step_num] - goal_step_index[:min_step_num]).mean()

        metrics["step_num"].append(step_num_diff)
        metrics["step_dist"].append(step_distance)
    
    metrics = {k:np.array(v) for k, v in metrics.items()}
    
    return metrics