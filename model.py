import numpy as np

def extract_features(cube):
    """
    Extract simple spectral summary features from an H x W x B hyperspectral cube.
    Returns mean, standard deviation and selected percentiles for every band.
    """
    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3:
        raise ValueError("Cube must have shape (height, width, bands).")
    pixels = cube.reshape(-1, cube.shape[-1])
    band_mean = np.mean(pixels, axis=0)
    band_std = np.std(pixels, axis=0)
    p10 = np.percentile(pixels, 10, axis=0)
    p90 = np.percentile(pixels, 90, axis=0)
    return np.concatenate([band_mean, band_std, p10, p90]).astype(np.float32)
