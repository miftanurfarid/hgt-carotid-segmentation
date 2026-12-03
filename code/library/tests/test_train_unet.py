"""Run with .venv/bin/python code/library/tests/test_train_unet.py."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / 'code/scripts/train_unet.py'
CONFIG = ROOT / 'code/configs/cubs2/scenario_hybrid_uniform.yaml'


class PaperTrainingTest(unittest.TestCase):
    def test_smoke_runs_five_folds_without_using_paper_holdout(self):
        with TemporaryDirectory() as scratch:
            output = Path(scratch) / 'smoke'
            command = [sys.executable, '-B', str(SCRIPT), '--config', str(CONFIG),
                       '--output-dir', str(output), '--smoke-test']
            rejected = subprocess.run(command + ['--check-only'], capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('not allowed with argument', rejected.stderr)
            self.assertFalse(output.exists())

            result = subprocess.run(command, cwd=scratch, capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            run = json.loads((output / 'run_config.json').read_text())
            self.assertEqual(run['mode'], 'smoke')
            self.assertEqual(run['training']['epochs'], 1)
            self.assertEqual(run['training']['loss_function'], 'hybrid_patch_dice')
            roi = json.loads((ROOT / 'data/cubs2/MASKS_HYBRID_UNIFORM/roi_map.json').read_text())
            order = torch.randperm(500, generator=torch.Generator().manual_seed(42)).tolist()
            names = sorted(roi)
            self.assertEqual(run['smoke_image_ids'], [names[i] for i in order[:15]])
            metrics = json.loads((output / 'metrics.json').read_text())
            self.assertEqual(len(metrics['cv_fold_dice']), 5)
            self.assertTrue(math.isfinite(metrics['test_dice_mean']))
            for fold in range(1, 6):
                self.assertTrue((output / f'{CONFIG.stem}_Fold{fold}_Best.pth').is_file())
                self.assertTrue((output / f'{CONFIG.stem}_Fold{fold}_metrics.png').is_file())

    def test_all_scenarios_preflight_without_creating_output(self):
        with TemporaryDirectory() as scratch:
            for config in sorted(CONFIG.parent.glob('*.yaml')):
                output = Path(scratch) / config.stem
                result = subprocess.run(
                    [sys.executable, '-B', str(SCRIPT), '--config', str(config),
                     '--output-dir', str(output), '--check-only'], cwd=scratch,
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('hybrid_patch_dice', result.stdout)
                self.assertIn('500', result.stdout)
                self.assertFalse(output.exists())

    def test_custom_data_missing_manual_reference_is_rejected(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            data = root / 'data'
            target = data / 'cubs2/MASKS_HYBRID_UNIFORM'
            target.mkdir(parents=True)
            source = ROOT / 'data/cubs2/MASKS_HYBRID_UNIFORM/roi_map.json'
            (target / source.name).symlink_to(source)
            (data / 'cubs2/CF').symlink_to(ROOT / 'data/cubs2/CF')
            output = root / 'output'
            result = subprocess.run(
                [sys.executable, '-B', str(SCRIPT), '--config', str(CONFIG),
                 '--data-dir', str(data), '--output-dir', str(output)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('MASKS_PCHIP_MAN_A1', result.stderr)
            self.assertFalse(output.exists())

    def test_paper_loss_reaches_engine(self):
        self.assertTrue(SCRIPT.is_file(), 'Missing CUBS2 training entrypoint')
        spec = importlib.util.spec_from_file_location('train_unet', SCRIPT)
        assert spec is not None and spec.loader is not None
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        import engine
        train_one_epoch = engine.train_one_epoch

        class LossProbe(Exception):
            pass

        def probe(model, loader, criterion, optimizer, device, **kwargs):
            logits = torch.zeros((1, 1, 16, 32), device=device)
            target = torch.ones_like(logits)
            target[..., 16:] = 0
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            # Empty second patch is the worst patch; its soft Dice is ~0.
            torch.testing.assert_close(criterion(logits, target), 0.5 * bce + 0.5)
            self.assertEqual(criterion.patch_size, 16)
            # Exercise one real update without a full epoch or any checkpoint write.
            torch.set_num_threads(1)
            batch_loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(loader.dataset, range(4)), batch_size=4,
            )
            loss = train_one_epoch(model, batch_loader, criterion, optimizer, device, **kwargs)
            self.assertTrue(math.isfinite(loss))
            raise LossProbe

        with TemporaryDirectory() as scratch, patch.object(engine, 'train_one_epoch', probe):
            output = Path(scratch) / 'new-run'
            with self.assertRaises(LossProbe):
                runner.main(['--config', str(CONFIG), '--output-dir', str(output)])
            self.assertTrue(output.is_dir())
            (output / 'sentinel').write_text('keep')
            with self.assertRaises(SystemExit):
                runner.main(['--config', str(CONFIG), '--output-dir', str(output)])
            self.assertEqual((output / 'sentinel').read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
