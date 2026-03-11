## Automatic Score Calculator for Qwirkle Connect

> Home assignment given during the Concepts and Applications in Computer Vision (CAVA) course

---

![](./documentatie/qw.png)

### Overview

This project implements an automatic score calculator for the board game **Qwirkle Connect**. Given a sequence of images of the board (one per move),the system:

1. Extracts the game board from each photograph
2. Detects which squares received new pieces in the current round
3. Classifies each new piece by **shape** and **color**
4. Computes the **total score** for the round according to Qwirkle Connect rules

The solution is built with Python and OpenCV and runs without any machine-learning models, as it relies entirely on classical computer vision techniques: image differencing, morphological operations, template matching, and HSV color comparison.

---

### Pipeline

#### 1. Board Extraction (`get_board.py`)

The first step is locating the physical game board within the photograph and warping it to a standardized, top-down view.

**Steps:**

- Convert to grayscale, then sharpen the image by computing a linear combination of a median-blurred image and a Gaussian-blurred image (with the Gaussian having a negative weight), effectively suppressing low-frequency content and enhancing edges.
- Apply a binary threshold, then **dilation** to connect edge pixels, followed by **erosion** to suppress noise.
- Run **Canny edge detection** on the binary image and find contours. For each contour, locate four candidate corner pixels and compute the area of the quadrilateral they form. The closed contour with the maximum area is considered the game board.
- Crop and resize the board to a fixed resolution (2048 × 2048 pixels). A border equal to half a cell width is added around the board to ensure no piece is clipped.

| Initial (grayscale) | Sharpened | After Morphology |
|---|---|---|
| ![Initial image](./documentatie/initial_img.jpg) | ![Sharpened](./documentatie/img_sharp.jpg) | ![After morphology](./documentatie/img_eroded.jpg) |

| Canny Edges | Detected Corners | Extracted Board |
|---|---|---|
| ![Canny](./documentatie/img_canny.jpg) | ![Corners](./documentatie/img_colturi.jpg) | ![Board](./documentatie/img_board.jpg) |

---

#### 2. Grid Construction

Each extracted board is logically divided into a **16 × 16 grid** of cells. Horizontal and vertical line pairs define the boundaries of each cell. This grid is used for all subsequent spatial lookups.

![Board with grid overlay](./documentatie/lines.jpg)

---

#### 3. Template Preparation (`extract_templates.py`)

Before processing game images, templates were manually extracted from auxiliary images using the board-extraction function. Each template represents one of the **36 piece types** (6 shapes × 6 colors: Blue, Green, Orange, Red, White, Yellow).

![Piece templates](./documentatie/templates.jpg)

**Shapes:** Circle (1), Cross/Clover (2), Diamond (3), Square (4), 4-pointed Star (5), 8-pointed Star (6)  
**Colors:** Blue (B), Green (G), Orange (O), Red (R), White (W), Yellow (Y)

---

#### 4. Piece Location Detection (`piece_location.py`)

Since images are numbered in move order, the **absolute difference** between two consecutive standardized boards highlights the cells where pieces were added. After computing the difference image, **erosion** and a **binary threshold** are applied to remove low-intensity noise caused by imperfect board alignment.


Then, a condition filters out edge artifacts that bleed into only one margin of a cell, making sure that the cell truly contains a new piece.

---

### 5. Shape & Color Detection (`match_color.py`, `piece_location.py`)

For each detected cell, a padded crop is extracted, extending beyond the cell boundary to ensure the full piece is captured regardless of slight misalignment.
![](./documentatie/piesa_template_matching.jpg)

For **shape detection**, template matching between the padded crop and each of the 6 shape templates is used. 

![](./documentatie/piesa_color.jpg)

For **color detection**, the a HSV color space approach was chosen, comparing the Hue and Saturation with those of the templates.

---

### 6. Score Calculation (`compute_score.py`)

The Qwirkle Connect board has 4 quadrants, each with pre-placed pieces arranged on either the main or secondary diagonal. To determine which diagonal is occupied in each quadrant, the system examines the top-left cell of each quadrant: template matching is applied against a "2-point bonus" tile. A high correlation indicates the main diagonal is *empty* (the "2" tile is visible), while a low correlation indicates a piece is present there (main diagonal occupied).

---


