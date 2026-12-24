import os
import numpy as np
from PIL import Image

rng = np.random.default_rng(42)

for split, count in [("train_pool", 25), ("test_set", 10)]:
    for cp in ["valve_cap", "fuel_flap"]:
        for label, base_color in [("ok", [40, 180, 90]), ("not_ok", [200, 50, 50])]:
            folder = os.path.join("data/raw", split, cp, label)
            os.makedirs(folder, exist_ok=True)
            for i in range(count):
                noise = rng.integers(-30, 30, size=(224, 224, 3))
                img_arr = np.clip(np.array(base_color) + noise, 0, 255).astype(np.uint8)
                Image.fromarray(img_arr).save(os.path.join(folder, f"img_{i:03d}.jpg"))

print("Dummy images created! Testing baseline script...")