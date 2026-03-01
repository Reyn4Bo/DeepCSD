import numpy as np
from dipy.reconst.shm import real_sh_tournier as real_sh_tournier07
from dipy.reconst.shm import sph_harm_ind_list
from dipy.core.sphere import Sphere
from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel, auto_response_ssst
from dipy.core.gradients import gradient_table
import nibabel as nib


def get_sh_order_and_ncoeffs(sh_order=8):
    n_coeffs = int((sh_order + 1) * (sh_order + 2) / 2)
    return sh_order, n_coeffs


def dwi_to_sh(dwi_data, gtab, sh_order=8, basis_type='tournier07'):
    from dipy.reconst.shm import SphHarmFit, SphHarmModel
    model = SphHarmModel(gtab, sh_order=sh_order, basis_type=basis_type)
    fit = model.fit(dwi_data)
    return fit.shm_coeff


def compute_csd(dwi_data, gtab, sh_order=8, mask=None):
    response, ratio = auto_response_ssst(gtab, dwi_data, roi_radii=10, fa_thr=0.7)
    csd_model = ConstrainedSphericalDeconvModel(gtab, response, sh_order=sh_order)
    if mask is not None:
        csd_fit = csd_model.fit(dwi_data, mask=mask)
    else:
        csd_fit = csd_model.fit(dwi_data)
    return csd_fit.shm_coeff, response


def sh_to_odf(sh_coeffs, sphere, sh_order=8, basis_type='tournier07'):
    from dipy.reconst.shm import sh_to_sf
    odf = sh_to_sf(sh_coeffs, sphere, sh_order=sh_order, basis_type=basis_type)
    return odf


def load_nifti(filepath):
    img = nib.load(filepath)
    return img.get_fdata(), img.affine, img.header


def save_nifti(data, affine, filepath):
    img = nib.Nifti1Image(data, affine)
    nib.save(img, filepath)


def validate_bvec_distribution(bvecs, min_condition=5.0):
    if bvecs.shape[0] < 6:
        return False
    btb = bvecs.T @ bvecs
    cond = np.linalg.cond(btb)
    return cond < min_condition * 100
