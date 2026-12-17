import sys
from pathlib import Path

sys.path.insert(0, "..")

from symmetry.detection import find_symmetry_point, _save_and_close
from symmetry.extraction import PATCH_SIZE
from symmetry.visualization import render_symmetry_heatmap


image_path = Path("car1_1.png")
output_path = Path("result.png")
offset_step = 4

# Detect the strongest point symmetry once.
result = find_symmetry_point(
    image_path,
    offset_step=offset_step,
    alpha=0.5,          # Weighting parameter for symmetry scoring.
    square_only=True,  # Restrict the search to square regions (rx == ry).
)

# Convert the detected maximum from cropped pixels to map indices [row, column].
row = result.pixel_y // offset_step
col = result.pixel_x // offset_step
score = result.score_display[row, col].item()

# The detector stores row and column radii in patches, in that order.
rx = result.ry * PATCH_SIZE  # horizontal
ry = result.rx * PATCH_SIZE  # vertical

print(f"Maximum score S: {score}")
print(f"Grid position (x, y): ({col}, {row})")
print(f"Rx = {rx} px, Ry = {ry} px")
print(f"Center (Result): ({result.pixel_x}, {result.pixel_y})")

# Reuse the detection for the overlay. The renderer expects radii in patches.
fig = render_symmetry_heatmap(
    result.image, result.score_display, result.pixel_x, result.pixel_y,
    result.rx, result.ry, PATCH_SIZE,
)
_save_and_close(fig, output_path)

