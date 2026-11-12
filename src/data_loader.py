"""
data_loader.py
Universal Hyperspectral Dataset Loader
Supports:
  - Indian Pines (IP)
  - Pavia University (PU)
  - Salinas (SA)
"""

import os
import numpy as np
import scipy.io as sio

INDIAN_PINES_CLASSES = [
    'Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn',
    'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed',
    'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
    'Soybean-clean', 'Wheat', 'Woods', 'Buildings-Grass-Trees-Drives',
    'Stone-Steel-Towers'
]

PAVIA_UNIVERSITY_CLASSES = [
    'Asphalt', 'Meadows', 'Gravel', 'Trees',
    'Painted metal sheets', 'Bare Soil', 'Bitumen',
    'Self-Blocking Bricks', 'Shadows'
]

SALINAS_CLASSES = [
    'Brocoli_green_weeds_1', 'Brocoli_green_weeds_2', 'Fallow',
    'Fallow_rough_plow', 'Fallow_smooth', 'Stubble', 'Celery',
    'Grapes_untrained', 'Soil_vinyard_develop', 'Corn_senesced_green_weeds',
    'Lettuce_romaine_4wk', 'Lettuce_romaine_5wk', 'Lettuce_romaine_6wk',
    'Lettuce_romaine_7wk', 'Vinyard_untrained', 'Vinyard_vertical_trellis'
]

def get_dataset_metadata(dataset_name):
    norm_name = dataset_name.lower().strip()
    if norm_name in ['ip', 'indian_pines', 'indianpines']:
        return 'indian_pines', INDIAN_PINES_CLASSES
    elif norm_name in ['pu', 'pavia_uni', 'paviau', 'pavia']:
        return 'pavia_uni', PAVIA_UNIVERSITY_CLASSES
    elif norm_name in ['sa', 'salinas']:
        return 'salinas', SALINAS_CLASSES
    else:
        raise ValueError(f"Unknown dataset name: '{dataset_name}'. Must be 'IP', 'PU', or 'SA'.")

def load_dataset(dataset_name='indian_pines', base_dir='dataset'):
    """
    Loads hyperspectral data cube and ground truth.
    Returns:
        X (np.ndarray): H x W x Bands
        y (np.ndarray): H x W (0 = unlabeled)
        class_names (list): list of strings
        norm_name (str): normalized dataset identifier
    """
    norm_name, class_names = get_dataset_metadata(dataset_name)
    
    # Candidate directory resolution
    candidates = [
        os.path.join(base_dir, norm_name),
        os.path.join(".", base_dir, norm_name),
        os.path.join("..", base_dir, norm_name),
        base_dir
    ]
    
    target_dir = None
    for c in candidates:
        if os.path.exists(c):
            target_dir = c
            break
            
    if target_dir is None:
        target_dir = os.path.join(base_dir, norm_name)
        
    print(f"Loading '{norm_name}' from: {os.path.abspath(target_dir)}")
    
    if norm_name == 'indian_pines':
        mat_x = os.path.join(target_dir, 'Indian_pines_corrected.mat')
        mat_y = os.path.join(target_dir, 'Indian_pines_gt.mat')
        if os.path.exists(mat_x) and os.path.exists(mat_y):
            X = sio.loadmat(mat_x)['indian_pines_corrected']
            y = sio.loadmat(mat_y)['indian_pines_gt']
        else:
            # Fallback to npy
            X = np.load(os.path.join(target_dir, 'indianpinearray_corrected.npy'))
            y = np.load(os.path.join(target_dir, 'IPgt.npy'))
            
    elif norm_name == 'pavia_uni':
        mat_x = os.path.join(target_dir, 'PaviaU.mat')
        mat_y = os.path.join(target_dir, 'PaviaU_gt.mat')
        if os.path.exists(mat_x) and os.path.exists(mat_y):
            X = sio.loadmat(mat_x)['paviaU']
            y = sio.loadmat(mat_y)['paviaU_gt']
        else:
            npy_x = os.path.join(target_dir, 'PaviaU.npy')
            npy_y = os.path.join(target_dir, 'PaviaU_gt.npy')
            if os.path.exists(npy_x):
                X = np.load(npy_x)
                y = np.load(npy_y)
            else:
                mat_alt = os.path.join(target_dir, 'Pavia.mat')
                mat_alt_gt = os.path.join(target_dir, 'Pavia_gt.mat')
                X = sio.loadmat(mat_alt)['pavia']
                y = sio.loadmat(mat_alt_gt)['pavia_gt']
                
    elif norm_name == 'salinas':
        mat_x = os.path.join(target_dir, 'Salinas_corrected.mat')
        mat_y = os.path.join(target_dir, 'Salinas_gt.mat')
        if os.path.exists(mat_x) and os.path.exists(mat_y):
            X = sio.loadmat(mat_x)['salinas_corrected']
            y = sio.loadmat(mat_y)['salinas_gt']
        else:
            X = np.load(os.path.join(target_dir, 'salinas_corrected.npy'))
            y = np.load(os.path.join(target_dir, 'salinas_gt.npy'))
            
    return X.astype(np.float32), y.astype(int), class_names, norm_name

