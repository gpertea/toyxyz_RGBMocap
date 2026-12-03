"""Save the Fast SAM decoder results from a single FlowHMR feature pass."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .motion_fps import ORIGINAL, saved_mode, saved_rate


FILENAME = 'flow_mhr.npz'

BODY_FIELDS = {
    'pred_joint_coords': 'joint_coords_local_opencv',
    'joint_global_rots': 'joint_global_rotations_mhr',
    'global_rot': 'global_rotation_euler_mhr',
    'body_pose': 'body_pose_mhr',
    'hand': 'body_hand_pose_mhr_unfused',
    'shape': 'shape_mhr',
    'scale': 'scale_mhr',
    'mhr_model_params': 'model_params_mhr',
}
RIGHT_HAND = [41, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29,
              36, 35, 34, 33, 40, 39, 38, 37]
HAND_EVIDENCE = ('hand_keypoints_2d', 'hand_keypoints_camera', 'hand_pose_right_head_mhr')


def decoder_fields(output, hand=False):
    """Copy just the final layer fields while the decoder buffers are live."""
    pose = output[1][-1]

    def cpu(name):
        tensor = pose[name]
        return tensor.detach().float().cpu().numpy().copy()

    translation = cpu('pred_cam_t')
    fields = {
        'keypoints_2d': cpu('pred_keypoints_2d'),
        'keypoints_camera': cpu('pred_keypoints_3d') + translation[:, None],
        'pred_cam_t': translation,
    }
    if hand:
        fields['local_pose'] = cpu('hand')
    else:
        fields.update({key: cpu(name) for name, key in BODY_FIELDS.items()})
    return fields


def pack_batch(body_fields, hand_fields, hand_boxes, k, width, height):
    """Pair the mirrored-left and right predictions with their actual source crops."""
    n = len(body_fields['pred_cam_t'])
    boxes = np.asarray(hand_boxes, dtype=np.float32)
    if n == 0 or boxes.shape != (n, 2, 4):
        raise ValueError('Expected one left and one right source box for each body')
    if any(len(a) != n or not np.isfinite(a).all() for a in body_fields.values()):
        raise ValueError('Incomplete or non-finite Fast SAM body results')
    if any(len(a) != 2 * n for a in hand_fields.values()):
        raise ValueError('Expected dense hand decoder results in left, then right batches')
    dims = np.array([width, height])
    size = boxes[..., 2:] - boxes[..., :2]
    clipped = np.clip(boxes[..., 2:], 0, dims) - np.clip(boxes[..., :2], 0, dims)
    area = clipped.prod(axis=-1) / np.maximum(size.prod(axis=-1), 1)
    crop_valid = (np.isfinite(boxes).all(axis=-1) & (size.min(axis=-1) > 2)
                  & (clipped.min(axis=-1) >= 4) & (area >= 0.1))
    center = (boxes[..., 2:] + boxes[..., :2]) * 0.5
    ## the hand pipeline pads by 0.9, expands to aspect 0.75, then makes a square
    extent = 0.9 * np.maximum(size[..., :1] / 0.75, size[..., 1:])
    visible = np.clip(center + extent / 2, 0, dims) - np.clip(center - extent / 2, 0, dims)
    crop_fraction = visible.prod(axis=-1) / np.maximum(extent[..., 0] ** 2, 1)

    def pair(array):
        return np.stack((array[:n], array[n:]), axis=1)

    pixels = pair(hand_fields['keypoints_2d'][:, RIGHT_HAND])
    camera = pair(hand_fields['keypoints_camera'][:, RIGHT_HAND])
    local = pair(hand_fields['local_pose'][:, -54:])
    pixels[:, 0, :, 0] = width - 1 - pixels[:, 0, :, 0]
    ## both heads predict a right hand. Back-project the unmirrored left pixels
    ## at the measured depths, including when the principal point is off-center.
    homogeneous = np.concatenate((pixels[:, 0], np.ones_like(pixels[:, 0, :, :1])), axis=-1)
    camera[:, 0] = (homogeneous @ np.linalg.inv(k).T) * camera[:, 0, :, 2:]
    valid = (crop_valid & np.isfinite(pixels).all(axis=(-1, -2))
             & np.isfinite(camera).all(axis=(-1, -2)) & (camera[..., 2].min(axis=-1) > 0.05)
             & np.isfinite(local).all(axis=-1))
    return dict(body_fields, hand_sampled=np.ones(n, dtype=bool), hand_crop_valid=crop_valid,
                hand_effective_crop_in_image_fraction=crop_fraction.astype(np.float32),
                hand_valid=valid, hand_boxes_original_xyxy=boxes.copy(), hand_keypoints_2d=pixels,
                hand_keypoints_camera=camera, hand_pose_right_head_mhr=local)


def write_export(project, state, records, k, observed):
    """Publish one complete take atomically. Coordinates use the working image grid."""
    from sam_3d_body.metadata.mhr70 import pose_info

    project = Path(project).resolve()
    n = state['frames']
    observed = np.asarray(observed, dtype=bool)
    if not records or observed.shape != (n,):
        raise ValueError('Missing MHR batches or tracking mask')
    data = {key: np.concatenate([row[key] for row in records]) for key in records[0]}
    if any(len(value) != n for value in data.values()):
        raise ValueError('MHR batch count differs from the prepared video frame count')
    data['hand_valid'] &= observed[:, None]
    for key in HAND_EVIDENCE:
        data[key][~data['hand_valid']] = np.nan
    rate = saved_rate(state)
    mode = saved_mode(state)
    work = np.arange(n, dtype=np.int64)
    times = float(state['start']) + work / float(rate)
    if mode == ORIGINAL:
        offset = 0.0
        if state.get('workspace_root'):
            metadata = project / state['workspace_root'] / 'project.json'
            offset = float(json.loads(metadata.read_text(encoding='utf-8')).get('time_offset', 0.0))
        data['source_frame'] = round((float(state['start']) - offset) * rate) + work
    names = pose_info['original_keypoint_info']
    data.update(schema_version=1, keypoint_names=np.asarray([names[i] for i in range(len(names))]),
                keypoint_format='mhr70_body_head_unfused', camera_intrinsics=np.asarray(k),
                camera_space='opencv_right_down_forward_meters_per_frame_camera',
                camera_mode=state.get('camera', 'static'), profile='flowhmr_fast_sam_dense',
                image_size=[state['width'], state['height']], source_sha256=state['source_sha256'],
                project_path=str(project), fps_mode=mode, fps_num=rate.numerator, fps_den=rate.denominator,
                work_frame=work, source_time_seconds=times, body_observed=observed,
                hand_boxes_from_same_take=True, hand_side=['left', 'right'],
                hand_format='independent_sam_hand_head_mediapipe_order',
                hand_valid_policy='sampled, observed body, usable crop, finite pose, positive depth')
    with tempfile.NamedTemporaryFile(dir=project, suffix='.npz', delete=False) as temp:
        path = Path(temp.name)
    try:
        np.savez_compressed(path, **data)
        output = project / FILENAME
        os.replace(path, output)
        return output
    finally:
        path.unlink(missing_ok=True)
