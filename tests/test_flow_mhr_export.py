import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mocap.flow_mhr_export import FILENAME, HAND_EVIDENCE, pack_batch, write_export


class FlowMhrExportTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[100, 0, 45], [0, 120, 60], [0, 0, 1]], np.float32)
        self.body = {'pred_cam_t': np.zeros((2, 3), np.float32)}
        points = np.ones((4, 70, 2), np.float32)
        points[..., 0] *= np.arange(4, dtype=np.float32)[:, None] * 10 + 20
        self.hands = {'keypoints_2d': points, 'keypoints_camera': np.ones((4, 70, 3), np.float32),
                      'local_pose': np.zeros((4, 108), np.float32)}
        self.boxes = np.tile(np.array([10, 10, 30, 30], np.float32), (2, 2, 1))
        self.boxes[0, 1] = [-30, 0, -10, 20]

    def pack(self):
        return pack_batch(self.body, self.hands, self.boxes, self.k, 100, 150)

    def test_pairs_and_unmirrors_left_in_original_camera(self):
        values = self.pack()
        np.testing.assert_equal(values['hand_keypoints_2d'][:, :, 0, 0], [[79, 40], [69, 50]])
        np.testing.assert_allclose(values['hand_keypoints_camera'][:, 0, 0, 0], [.34, .24])
        np.testing.assert_equal(values['hand_crop_valid'], [[True, False], [True, True]])
        self.assertEqual(values['hand_effective_crop_in_image_fraction'][0, 1], 0)
        np.testing.assert_equal(values['hand_boxes_original_xyxy'], self.boxes)

    def test_rejects_sparse_or_invalid_samples(self):
        self.hands['local_pose'][0, -1] = np.nan
        self.hands['keypoints_camera'][1, 41, 2] = 0
        np.testing.assert_equal(self.pack()['hand_valid'], [[False, False], [False, True]])
        self.hands['local_pose'] = self.hands['local_pose'][:-1]
        with self.assertRaises(ValueError):
            self.pack()

    def test_publishes_complete_take_atomically_and_masks_missing_body(self):
        metadata = SimpleNamespace(pose_info={'original_keypoint_info': {0: 'nose'}})
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {'sam_3d_body.metadata.mhr70': metadata}):
            take = Path(root) / 'take'
            take.mkdir()
            (Path(root) / 'project.json').write_text(json.dumps({'time_offset': 10}))
            state = dict(start=11, source_sha256='source', frames=2, fps_mode='original', workspace_root='..',
                         fps_num=24, fps_den=1, width=100, height=150)
            record = self.pack()
            target = write_export(take, state, [record], self.k, [True, False])
            self.assertEqual(target, take / FILENAME)
            with np.load(target, allow_pickle=False) as data:
                np.testing.assert_equal(data['source_frame'], [24, 25])
                np.testing.assert_allclose(data['source_time_seconds'], [1, 1 + 1/24])
                np.testing.assert_equal(data['hand_valid'], [[True, False], [False, False]])
                for key in HAND_EVIDENCE:
                    self.assertTrue(np.isnan(data[key][~data['hand_valid']]).all())
                self.assertEqual(str(data['project_path']), str(take))
            previous = target.read_bytes()
            with self.assertRaises(ValueError):
                write_export(take, dict(state, frames=4), [record], self.k, [True] * 4)
            self.assertEqual(previous, target.read_bytes())
            with patch('mocap.flow_mhr_export.np.savez_compressed', side_effect=OSError('no space')):
                with self.assertRaises(OSError):
                    write_export(take, state, [record], self.k, [True] * 2)
            self.assertEqual(list(take.iterdir()), [target])
            self.assertEqual(previous, target.read_bytes())

    def test_resampled_time_has_no_exact_source_frame(self):
        metadata = SimpleNamespace(pose_info={'original_keypoint_info': {0: 'nose'}})
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {'sam_3d_body.metadata.mhr70': metadata}):
            take = Path(root) / 'take'
            take.mkdir()
            (Path(root) / 'project.json').write_text(json.dumps({'time_offset': 10}))
            state = dict(start=10.5, source_sha256='source', frames=2, workspace_root='..',
                         fps=30, width=100, height=150)
            output = write_export(take, state, [self.pack()], self.k, [True, True])
            with np.load(output, allow_pickle=False) as data:
                self.assertNotIn('source_frame', data)
                np.testing.assert_allclose(data['source_time_seconds'], [.5, .5 + 1/30])
