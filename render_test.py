"""Unit tests for media optimization helpers in render.py."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image

import render


class TestRenderOptimization(unittest.TestCase):
  """Tests PNG palette optimization and GIF saving helpers."""

  def test_optimize_png_reduces_size_and_preserves_dimensions(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "chart.png"
      img = Image.new("RGBA", (400, 300), (240, 240, 240, 255))
      for x in range(50, 350):
        for y in range(50, 250):
          if (x + y) % 10 == 0:
            img.putpixel((x, y), (30, 120, 200, 255))
      img.save(path, format="PNG")
      before_size = path.stat().st_size

      render.optimize_png(str(path), quantize_colors=256)

      after_size = path.stat().st_size
      self.assertLessEqual(after_size, before_size)
      with Image.open(path) as optimized:
        self.assertEqual(optimized.size, (400, 300))
        self.assertEqual(optimized.mode, "P")

  def test_save_optimized_gif_writes_multi_frame_gif(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "anim.gif"
      frames = [
          Image.new("RGB", (64, 64), (20 * i, 40 * i, 60 * i))
          for i in range(1, 4)
      ]
      render.save_optimized_gif(frames, str(path), duration=50, loop=0)
      self.assertTrue(path.exists())
      self.assertGreater(path.stat().st_size, 0)
      with Image.open(path) as gif:
        self.assertEqual(gif.size, (64, 64))
        self.assertEqual(getattr(gif, "n_frames", 1), 3)


if __name__ == "__main__":
  unittest.main()
