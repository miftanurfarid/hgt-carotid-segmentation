# File: code/library/config.py

from pathlib import Path
import torch
import yaml

def load_config(yaml_path):
    """Load a YAML configuration and resolve paths relative to the repository root."""
    
    # Read the configuration from YAML.
    with open(yaml_path, 'r') as file:
        config = yaml.safe_load(file)

    config['yaml_filename'] = Path(yaml_path).stem
        
    # Use 'cubs1' if the YAML configuration does not specify a dataset name.
    dataset_name = config.get('dataset', {}).get('name', 'cubs1')
        
    # Use the checkout that contains this module, not the kernel's working directory.
    base_dir = Path(__file__).resolve().parents[2]
    data_dir = base_dir / "data"
    config['training'].setdefault('num_workers', 4)

    # Build the paths dictionary. YAML can override subdirectories for the CUBS2 layout.
    ds_cfg            = config.get('dataset', {})
    images_subfolder  = ds_cfg.get('images_subfolder',  'IMAGES')
    labels_subfolder  = ds_cfg.get('labels_subfolder',  'SEGMENTATIONS/Manual-A1')
    masks_folder      = ds_cfg.get('masks_folder',      'MASKS_PCHIP_MAN_A1')
    ref_masks_folder  = ds_cfg.get('ref_masks_folder',  None)   # None = within-GT (Manual-A1 baseline)
    cf_subfolder      = ds_cfg.get('cf_subfolder',      'CF')

    config['paths'] = {
        'images':     data_dir / dataset_name / images_subfolder,
        'labels':     data_dir / dataset_name / labels_subfolder,
        'masks':      data_dir / dataset_name / masks_folder,
        'ref_masks':  (data_dir / dataset_name / ref_masks_folder) if ref_masks_folder else None,
        'cf':         (data_dir / dataset_name / cf_subfolder) if cf_subfolder else None,
        'models':     base_dir / "models",
    }
    
    # Create the models directory if it does not exist.
    config['paths']['models'].mkdir(parents=True, exist_ok=True)
    
    # Use CUDA if available; otherwise use the CPU.
    config['device'] = "cuda" if torch.cuda.is_available() else "cpu"
    
    return config