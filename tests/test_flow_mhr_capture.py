from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mocap import cli_workflows
from mocap.cli import parser
from mocap.flow_sam import acceleration_options
from mocap.flow_sam_batch import extract_bounded


class MhrCaptureTests(unittest.TestCase):
    def test_cli_opt_in_is_explicit_and_keeps_saved_hand_stride(self):
        parse = parser()
        regular = parse.parse_args(['reconstruct', 'video.mp4', '--model', 'flowhmr'])
        native = parse.parse_args(['reconstruct', 'video.mp4', '--model', 'flowhmr', '--export-mhr'])
        original = parse.parse_args([
            'reconstruct', 'video.mp4', '--model', 'flowhmr', '--no-fast-sam', '--export-mhr',
        ])
        with patch.object(cli_workflows, 'saved', return_value=None):
            _, _, default_options = cli_workflows.stage_settings(regular, {}, corrected=False)
            _, _, export_options = cli_workflows.stage_settings(native, {}, corrected=False)
            with self.assertRaisesRegex(ValueError, 'requires Fast SAM'):
                cli_workflows.stage_settings(original, {}, corrected=False)
        self.assertNotIn('export_mhr', default_options)
        self.assertEqual(export_options, {**default_options, 'export_mhr': True})
        self.assertTrue(acceleration_options(Path('.'), {'flow_options': default_options})['sam_hand_stride4'])
        self.assertFalse(acceleration_options(Path('.'), {'flow_options': export_options})['sam_hand_stride4'])
        with patch.object(cli_workflows, 'resource_safety', return_value=True):
            self.assertEqual(cli_workflows.environment('auto', flow=default_options)['RGB_MOCAP_FLOW_EXPORT_MHR'], '0')
            self.assertEqual(cli_workflows.environment('auto', flow=export_options)['RGB_MOCAP_FLOW_EXPORT_MHR'], '1')

    def test_cli_reports_only_requested_successful_mhr_output(self):
        args = parser().parse_args(['reconstruct', 'video.mp4', '--model', 'flowhmr', '--export-mhr'])
        with TemporaryDirectory() as directory:
            project = Path(directory)
            with self.assertRaisesRegex(cli_workflows.WorkerError, 'was not saved'):
                cli_workflows.reconstruction_result(args, project)
            path = project / 'flow_mhr.npz'
            path.touch()
            self.assertEqual(cli_workflows.reconstruction_result(args, project)['mhr_track'], str(path))
            args.export_mhr = False
            self.assertNotIn('mhr_track', cli_workflows.reconstruction_result(args, project))

    def test_failed_sub_batch_does_not_publish_partial_mhr_boxes_or_geometry(self):
        calls = []

        def extract(_extractor, images, boxes, _k, *, hand_boxes, mhr_records, **_settings):
            calls.append(tuple(images))
            hand_boxes.append(np.full((len(images), 2, 4), boxes[0, 0], dtype=np.float32))
            mhr_records.append({'frame': tuple(images)})
            if len(images) > 1:
                raise torch.cuda.OutOfMemoryError('simulated retry')
            return torch.zeros((1, 3072)), []

        mhr_records, hand_boxes = [], []
        with patch('mocap.flow_fast_sam.extract_batch', side_effect=extract):
            values, _, limit = extract_bounded(
                None, [5, 6], np.array([[5, 0, 0, 0], [6, 0, 0, 0]]), None,
                gpu_crops=False, placement=False, limit=2, emit=lambda *_a, **_kw: None,
                hand_boxes=hand_boxes, mhr_records=mhr_records,
            )
        self.assertEqual(calls, [(5, 6), (5,), (6,)])
        self.assertEqual(values.shape, (2, 3072))
        self.assertEqual(limit, 1)
        self.assertEqual(mhr_records, [{'frame': (5,)}, {'frame': (6,)}])
        self.assertEqual([int(box[0, 0, 0]) for box in hand_boxes], [5, 6])


if __name__ == '__main__':
    unittest.main()
