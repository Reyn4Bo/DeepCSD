import os
import subprocess
import numpy as np
from utils.sh_utils import load_nifti, save_nifti


def run_tractography(fodf_path, mask_path, output_tck, n_streamlines=10000000,
                     seed_image=None, algorithm='iFOD2'):
    """Run MRtrix3 probabilistic tractography."""
    cmd = [
        'tckgen', fodf_path, output_tck,
        '-algorithm', algorithm,
        '-select', str(n_streamlines),
        '-mask', mask_path,
        '-backtrack',
        '-force'
    ]
    if seed_image:
        cmd.extend(['-seed_image', seed_image])
    subprocess.run(cmd, check=True)
    return output_tck


def tck_to_connectome(tck_path, atlas_path, output_csv, symmetric=True):
    """Convert tractogram to connectome using MRtrix3."""
    cmd = [
        'tck2connectome', tck_path, atlas_path, output_csv,
        '-force'
    ]
    if symmetric:
        cmd.append('-symmetric')
    subprocess.run(cmd, check=True)

    connectome = np.loadtxt(output_csv, delimiter=' ')
    return connectome


def generate_5tt_mask(t1_path, output_path):
    """Generate five-tissue-type mask from T1."""
    cmd = ['5ttgen', 'fsl', t1_path, output_path, '-force']
    subprocess.run(cmd, check=True)
    return output_path


def run_freesurfer_parcellation(t1_path, subject_id, subjects_dir):
    """Run FreeSurfer recon-all for parcellation."""
    cmd = [
        'recon-all', '-i', t1_path, '-s', subject_id,
        '-sd', subjects_dir, '-all'
    ]
    subprocess.run(cmd, check=True)


def full_pipeline(fodf_path, t1_path, mask_path, atlas_path, output_dir,
                  n_streamlines=10000000):
    """Full pipeline: fODF -> tractography -> connectome."""
    os.makedirs(output_dir, exist_ok=True)

    tck_path = os.path.join(output_dir, 'tractogram.tck')
    connectome_path = os.path.join(output_dir, 'connectome.csv')

    run_tractography(fodf_path, mask_path, tck_path, n_streamlines=n_streamlines)
    connectome = tck_to_connectome(tck_path, atlas_path, connectome_path)

    return connectome
