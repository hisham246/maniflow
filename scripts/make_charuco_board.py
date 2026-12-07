"""Generate a printable ChArUco board for hand-eye calibration.

Default: 7 x 5 squares, 35 mm squares, 26 mm markers, DICT_5X5_100,
on A4 landscape at 600 dpi. The PDF carries its DPI, so print it at
100% / "actual size" (no "fit to page") and measure a square afterwards.

Example:
    python scripts/make_charuco_board.py --out scripts/charuco_7x5_35mm_A4.pdf
    python scripts/make_charuco_board.py --paper A3 --square-mm 50 --marker-mm 37 \
        --out scripts/charuco_7x5_50mm_A3.pdf
"""

import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER_MM = {'A4': (297, 210), 'A3': (420, 297)}  # landscape (w, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--squares-x', type=int, default=7)
    ap.add_argument('--squares-y', type=int, default=5)
    ap.add_argument('--square-mm', type=float, default=35.0)
    ap.add_argument('--marker-mm', type=float, default=26.0)
    ap.add_argument('--dict', default='DICT_5X5_100')
    ap.add_argument('--paper', default='A4', choices=PAPER_MM)
    ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    px_per_mm = args.dpi / 25.4
    board_w_mm = args.squares_x * args.square_mm
    board_h_mm = args.squares_y * args.square_mm
    paper_w_mm, paper_h_mm = PAPER_MM[args.paper]
    if board_w_mm > paper_w_mm - 10 or board_h_mm > paper_h_mm - 10:
        raise SystemExit(f'board {board_w_mm}x{board_h_mm} mm does not fit {args.paper} '
                         f'with 5 mm printer margins')

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    board = cv2.aruco.CharucoBoard((args.squares_x, args.squares_y),
                                   args.square_mm / 1000.0, args.marker_mm / 1000.0, dictionary)
    board_img = board.generateImage((round(board_w_mm * px_per_mm), round(board_h_mm * px_per_mm)),
                                    marginSize=0, borderBits=1)

    page = np.full((round(paper_h_mm * px_per_mm), round(paper_w_mm * px_per_mm)), 255, np.uint8)
    y0 = (page.shape[0] - board_img.shape[0]) // 2
    x0 = (page.shape[1] - board_img.shape[1]) // 2
    page[y0:y0 + board_img.shape[0], x0:x0 + board_img.shape[1]] = board_img

    img = Image.fromarray(page)
    label = (f'ChArUco {args.squares_x}x{args.squares_y} | square {args.square_mm:g} mm | '
             f'marker {args.marker_mm:g} mm | {args.dict} | print at 100%, verify square size')
    ImageDraw.Draw(img).text((x0, y0 + board_img.shape[0] + round(2 * px_per_mm)), label, fill=0,
                              font=ImageFont.load_default(size=round(3 * px_per_mm)))
    img = img.convert('1')  # bilevel: crisp edges, no JPEG needed in the PDF
    if args.out.lower().endswith('.pdf'):
        img.save(args.out, resolution=args.dpi)
    else:
        img.save(args.out, dpi=(args.dpi, args.dpi))
    print(f'wrote {args.out}: {label}')


if __name__ == '__main__':
    main()
