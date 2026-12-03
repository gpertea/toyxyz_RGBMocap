from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mocap import cli_workflows as workflows
from mocap.cli import parser
from mocap.motion_fps import ORIGINAL
from mocap.project_workspace import model_project, read
from mocap.video import prepare


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'Needs ffmpeg and ffprobe')
class CliFpsModeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for target in ('saved', 'missing_models'):
            patcher = patch.object(workflows, target, return_value=[] if target == 'missing_models' else None)
            patcher.start()
            self.addCleanup(patcher.stop)

    def video(self, rate, name='input.mp4'):
        path = self.folder / name
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc=size=96x64:rate={rate}',
                        '-t', '1.2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-y', str(path)],
                       check=True, capture_output=True)
        return path

    def run_cli(self, *options, dry_run=True):
        args = parser().parse_args(['reconstruct', *map(str, options), *(['--dry-run'] if dry_run else [])])
        return workflows.reconstruct(args, lambda line: None)

    def test_option_is_unset_unless_given(self):
        self.assertIsNone(parser().parse_args(['reconstruct', 'x.mp4']).fps_mode)
        self.assertEqual(parser().parse_args(['reconstruct', 'x.mp4', '--fps-mode', 'original']).fps_mode, ORIGINAL)
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            parser().parse_args(['reconstruct', 'x.mp4', '--fps-mode', '24'])

    def test_new_project_plan_and_prepare_job(self):
        source = self.video(24)
        project = self.folder / 'new'
        for options, mode in (((), 'default'), (('--fps-mode', 'original'), ORIGINAL)):
            with self.subTest(mode=mode):
                plan = self.run_cli(source, '--model', 'flowhmr', '--project', project, '--no-rife', *options)
                self.assertEqual(plan['fps_mode'], mode)
                self.assertFalse(project.exists())
                with patch.object(workflows, 'run_jobs', return_value=project) as run:
                    self.run_cli(source, '--model', 'flowhmr', '--project', project, *options, dry_run=False)
                prepare_args = run.call_args.args[0][0][1]
                self.assertEqual('--fps-mode' in prepare_args, mode == ORIGINAL)
                if mode == ORIGINAL:
                    self.assertEqual(prepare_args[prepare_args.index('--fps-mode') + 1], ORIGINAL)
                self.assertNotIn('--rife-interpolation', prepare_args)

    def test_unsupported_model_rate_and_rife_fail_in_dry_run(self):
        source = self.video(24)
        cases = ((('--model', 'gvhmr'), 'not available'),
                 (('--model', 'prompthmr'), 'desktop app'),
                 (('--model', 'exmr', '--rife'), '--rife applies'))
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                self.run_cli(source, '--fps-mode', 'original', *options)
        fast = self.video(150, 'fast.mp4')
        with self.assertRaisesRegex(ValueError, 'up to 120 fps'):
            self.run_cli(fast, '--model', 'exmr', '--fps-mode', 'original')
        self.assertEqual(self.run_cli(fast, '--model', 'exmr')['fps_mode'], 'default')

    def test_saved_mode_reopens_and_explicit_mode_selects_its_result(self):
        source = self.video(24)
        root = self.folder / 'workspace'
        legacy = prepare(source, 0, 1, 'exmr', root)
        native = prepare(source, 0, 1, 'exmr', root, fps_mode=ORIGINAL)
        self.assertEqual(read(root)['models']['exmr']['fps_mode'], ORIGINAL)
        self.assertEqual(self.run_cli(source, '--model', 'exmr', '--project', root)['fps_mode'], ORIGINAL)
        for mode, project in (('default', legacy), (ORIGINAL, native)):
            with self.subTest(mode=mode):
                _, settings, _ = workflows.requested_workspace(root, source, 'exmr', mode)
                self.assertEqual(settings.get('fps_mode', 'default'), mode)
                self.assertEqual(settings['frames'], 30 if mode == 'default' else 24)
                self.assertEqual(model_project(root, 'exmr', fps_mode=mode), project)
                plan = self.run_cli(source, '--model', 'exmr', '--project', root, '--fps-mode', mode)
                self.assertEqual(plan['fps_mode'], mode)
        with self.assertRaisesRegex(ValueError, '--rife applies'):
            self.run_cli(source, '--model', 'exmr', '--project', root, '--rife')
        self.assertEqual(self.run_cli(source, '--model', 'exmr', '--project', root, '--rife',
                                      '--fps-mode', 'default')['fps_mode'], 'default')


if __name__ == '__main__':
    unittest.main()
