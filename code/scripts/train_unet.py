"""Train one CUBS2 U-Net scenario using the loss described in the ICVEE paper."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/library'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='CUBS2 scenario YAML')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data',
                        help='Directory containing cubs2/; use /content/data for staged Colab data')
    parser.add_argument('--output-dir', type=Path, required=True, help='New run directory (must not exist)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='Validate inputs without starting training')
    mode.add_argument('--smoke-test', action='store_true',
                      help='Train one epoch per fold on 15 development images, not paper results')
    args = parser.parse_args(argv)

    import torch
    import yaml
    from dataset import CarotidDataset
    from engine import run_kfold_training
    from transform import get_train_transforms, get_val_transforms
    from utils import set_global_seed

    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT / 'models') or output.exists():
        parser.error(f'Output must be a new directory outside legacy models/: {output}')

    try:
        cfg = yaml.safe_load(args.config.read_text())
        model = cfg['model']
        gt = cfg['dataset']
        training = {key: cfg['training'][key] for key in ('batch_size', 'lr', 'epochs', 'patience', 'k_folds')}
        if (model['name'].lower() != 'unet' or model['input_size'] != [256, 256]
                or gt['name'] != 'cubs2' or gt['split_ratios'] != [0.7, 0.3]
                or gt.get('augmentations', []) or training != dict(
                    batch_size=4, lr=0.0001, epochs=50, patience=10, k_folds=5)):
            raise ValueError('Expected the CUBS2 U-Net protocol: 256×256, split 70/30, 5 folds, '
                             'batch size 4, lr 0.0001, 50 epochs, patience 10, and no augmentation.')
        data = args.data_dir.resolve() / 'cubs2'
        masks = data / gt['masks_folder']
        reference = data / 'MASKS_PCHIP_MAN_A1'
        if gt.get('ref_masks_folder', reference.name) != reference.name:
            raise ValueError('Manual-A1 is required as the common MAE reference.')
        roi = json.loads((masks / 'roi_map.json').read_text())
        ref_roi = json.loads((reference / 'roi_map.json').read_text())
        if len(ref_roi) != 500 or roi != ref_roi:
            raise ValueError('Expected 500 matching image IDs and Manual-A1 ROI coordinates.')
        dataset = CarotidDataset(
            path_images=data / gt['images_subfolder'], path_labels=data / gt['labels_subfolder'],
            path_masks=masks, path_ref_masks=reference, path_cf=data / gt['cf_subfolder'],
            target_size=(256, 256),
        )
        if len(dataset) != 500:
            raise ValueError(f'Expected 500 CUBS2 images, got {len(dataset)}.')
        for name in roi:
            for path in (masks / f'{name}_image.png', masks / f'{name}_mask.png', reference / f'{name}_mask.png'):
                if not path.is_file():
                    raise FileNotFoundError(path)
            cf = dataset.cf_map[name]
            if cf is None or not math.isfinite(cf) or cf <= 0:
                raise ValueError(f'Missing or invalid calibration factor for {name}.')
    except (OSError, KeyError, TypeError, AttributeError, ValueError, yaml.YAMLError) as exc:
        parser.error(f'{args.config}: {exc}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    training.update(yaml_filename=args.config.stem, device=device, model_name=model['name'],
                    split_ratios=gt['split_ratios'], augmentations=[],
                    loss_function='hybrid_patch_dice', optimizer='adam',
                    num_workers=2 if 'google.colab' in sys.modules else 4)
    print(f'{masks.name}: {len(dataset)} images, {device}; loss: hybrid_patch_dice '
          '(0.5 BCE + 0.5 patch-wise Dice, 16×16); seed: 42')
    if args.check_only:
        return

    smoke_image_ids = []
    if args.smoke_test:
        # Match the engine's seed-42 permutation; take only from the development pool.
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))[:15]
        dataset.image_files = [dataset.image_files[i] for i in indices.tolist()]
        smoke_image_ids = [path.stem for path in dataset.image_files]
        training.update(epochs=1, num_workers=0)
        print('SMOKE TEST: 15 development images, 1 epoch per fold. Not paper results.')

    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))
    with (output / 'run_config.json').open('w') as file:
        json.dump(dict(config=cfg, training=training, seed=42, data_dir=str(data),
                       mode='smoke' if args.smoke_test else 'full', smoke_image_ids=smoke_image_ids), file, indent=2)
    set_global_seed(42)
    metrics = run_kfold_training(dataset, dict(training, path_models=output),
                                 train_transform=get_train_transforms(256),
                                 val_transform=get_val_transforms(256))
    with (output / 'metrics.json').open('w') as file:
        metrics['mode'] = 'smoke' if args.smoke_test else 'full'
        json.dump(metrics, file, indent=2)


if __name__ == '__main__':
    main()
