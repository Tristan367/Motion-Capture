"""Write printable ChArUco calibration boards that match Pose2Sim's detector.

Pose2Sim builds its board as CharucoBoard((W+1, H+1)) from `corners_nb = [H, W]`
internal corners, markers at 0.75 x the square, DICT_5X5_50, non-legacy layout.
Print at 100% scale (no "fit to page"), then MEASURE one square with a ruler and
put that number in mm into Config.toml `square_size`: printers scale a little.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORNERS = (4, 7)  # [H, W] internal corners, Pose2Sim's default
PAPERS_MM = {"letter": (279.4, 215.9), "a4": (297.0, 210.0), "a3": (420.0, 297.0), "poster24x36": (914.4, 609.6)}
DPI = 300


def build(square_mm: float) -> cv2.aruco.CharucoBoard:
    board = cv2.aruco.CharucoBoard((CORNERS[1] + 1, CORNERS[0] + 1), square_mm / 1000, square_mm * 0.75 / 1000,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50))
    board.setLegacyPattern(False)
    return board


def render(paper: str, out_dir: Path) -> Path:
    page_w, page_h = PAPERS_MM[paper]
    cols, rows = CORNERS[1] + 1, CORNERS[0] + 1
    margin = 12.0
    square = int(min((page_w - 2 * margin) / cols, (page_h - 2 * margin) / rows))  # whole mm, easy to measure
    board = build(square)
    px = lambda mm: int(round(mm / 25.4 * DPI))
    img = board.generateImage((px(square * cols), px(square * rows)), marginSize=0, borderBits=1)
    page = np.full((px(page_h), px(page_w)), 255, np.uint8)
    y0, x0 = (page.shape[0] - img.shape[0]) // 2, (page.shape[1] - img.shape[1]) // 2
    page[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    label = f"Pose2Sim ChArUco  corners_nb=[{CORNERS[0]},{CORNERS[1]}]  DICT_5X5  square={square} mm (measure it!)  print at 100%"
    cv2.putText(page, label, (x0, y0 + img.shape[0] + px(7)), cv2.FONT_HERSHEY_SIMPLEX, DPI / 300 * 1.1, 0, 2, cv2.LINE_AA)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"charuco_{paper}_{square}mm.png"
    cv2.imwrite(str(png), page)
    from PIL import Image
    Image.open(png).save(png.with_suffix(".pdf"), resolution=DPI)
    return png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", nargs="*", default=["letter", "poster24x36"], choices=sorted(PAPERS_MM))
    ap.add_argument("--out", type=Path, default=ROOT / "calibration_boards")
    args = ap.parse_args()
    for paper in args.papers:
        print(render(paper, args.out))


if __name__ == "__main__":
    main()
