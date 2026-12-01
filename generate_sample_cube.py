from pathlib import Path
import numpy as np
from train import make_demo_cube

out = Path("sample_data")
out.mkdir(exist_ok=True)
cube = make_demo_cube("Healthy", np.random.default_rng(7), h=64, w=64, bands=24)
np.save(out / "sample_hyperspectral_cube.npy", cube)
print("Created sample_data/sample_hyperspectral_cube.npy with shape", cube.shape)
