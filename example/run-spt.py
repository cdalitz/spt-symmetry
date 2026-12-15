from pathlib import Path
import sys
sys.path.insert(0, "..")  # where the SPT source files are located

from symmetry.detection import render_heatmap
from symmetry.preprocessing import image_preprocess_with_offset

image_path = Path("car1_1.png")

resimg, result = render_heatmap(
    image_path,
    offset_step=4,
    alpha=0.5,
    square_only=True,
)

resimg.savefig("result.png")

_, cut_x, cut_y = image_preprocess_with_offset(image_path)
print("Center (cropped):", (result.pixel_x, result.pixel_y))
print("Center (original):", (result.pixel_x + cut_x, result.pixel_y + cut_y))
print("Radii (patches):", (result.rx, result.ry))
print("Score map shape:", tuple(result.score_display.shape))
print("Maximum score:", result.score_display.max().item())
