import cv2 as cv
import numpy as np
import os

board_size = 2048  # dimensiunea tablei
template_dim = board_size//16  # dimensiunea unui careu
offset = template_dim//2  # cat mai iau din imagine in jurul tablei pe fiecare latura


class Board:
    def __init__(self, pieces_on_lines, pieces_on_columns, bonus_one, bonus_two):
        self.pieces_on_lines = pieces_on_lines
        self.pieces_on_columns = pieces_on_columns
        self.bonus_one = bonus_one
        self.bonus_two = bonus_two

def show_image(name, image):
    scale_factor = 0.2
    image = cv.resize(image, (0, 0), fx=scale_factor, fy=scale_factor)
    cv.imshow(name, image)
    cv.waitKey(0)
    cv.destroyAllWindows()


def extract_edges(image):
    image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # show_image("Initial image", image)
    image_medi_blur = cv.medianBlur(image, ksize=7)
    # show_image("image_medi_blur image", image_medi_blur)
    image_gauss_blur = cv.GaussianBlur(image_medi_blur, (0, 0), 7)
    # show_image("image_gauss_blur image", image_gauss_blur)
    image_sharpened = cv.addWeighted(image_medi_blur, 1.2, image_gauss_blur, -1.0, 20)
    # show_image("Sharpened image", image_sharpened)
    _, thresh = cv.threshold(image_sharpened, 30, 255, cv.THRESH_BINARY_INV)
    # show_image("Thresholded image 1", thresh)

    ker3 = np.ones((9, 9), np.uint8)
    image_thresh = cv.dilate(thresh, ker3)
    # show_image("After dilation", image_thresh)

    ker3 = np.ones((7, 7), np.uint8)
    image_thresh = cv.erode(image_thresh, ker3)

    # show_image("After erosion", image_thresh)

    edges = cv.Canny(image_thresh, 50, 300)
    # show_image("Edges", edges)
    return edges


def get_board(original_image):
    edges = extract_edges(original_image)

    contours, _ = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    second_copy = original_image.copy()
    cv.drawContours(second_copy, contours, -1, (255, 0, 0), 3)
    # show_image("Contours", second_copy)
    # print(contours)
    max_area = 0
    top_left, top_right, bottom_left, bottom_right = None, None, None, None

    for i in range(len(contours)):
        if len(contours[i]) > 3:
            contur = contours[i].squeeze()
            # print(contur)
            # print("-------------------")
            possible_top_left = None
            possible_bottom_right = None
            for pt in contur:
                if possible_top_left is None or pt[0] + pt[1] < possible_top_left[0] + possible_top_left[1]:
                    possible_top_left = pt
                if possible_bottom_right is None or pt[0] + pt[1] > possible_bottom_right[0] + possible_bottom_right[1]:
                    possible_bottom_right = pt

            diff = np.diff(contur, axis=1)  # (y-x) pentru fiecare punct din contur
            # print("DIFFS:")
            # print(diff)
            possible_top_right = contur[np.argmin(diff)]  # x mare, y mic => diff minim
            possible_bottom_left = contur[np.argmax(diff)]  # x mic, y mare => diff maxim

            current_area = cv.contourArea(np.array([[possible_top_left], [possible_top_right],
                                                    [possible_bottom_right], [possible_bottom_left]]))
            # print("Area: " + str(current_area))
            if current_area > max_area:
                max_area = current_area
                top_left = possible_top_left
                top_right = possible_top_right
                bottom_left = possible_bottom_left
                bottom_right = possible_bottom_right
            # print("Max area: " + str(max_area))

    width, height = board_size + template_dim,  board_size + template_dim

    cop_img = original_image.copy()
    cv.circle(cop_img, tuple(top_left), 30, (0, 255, 0), -1)
    cv.circle(cop_img, tuple(top_right), 30, (255, 0, 0), -1)
    cv.circle(cop_img, tuple(bottom_right), 30, (255, 255, 0), -1)
    cv.circle(cop_img, tuple(bottom_left), 30, (0, 0, 255), -1)
    # print("===================")
    # print(top_left, top_right, bottom_left, bottom_right)
    # show_image("Corners", cop_img)

    # extind imaginea extrasa cu cate jumatate de "piesa" la stanga si la dreapta, dar si deasupra si dedesubtul tablei

    top_left[0] -= offset
    top_left[1] -= offset

    top_right[0] += offset
    top_right[1] -= offset

    bottom_right[0] += offset
    bottom_right[1] += offset

    bottom_left[0] -= offset
    bottom_left[1] += offset

    src = np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")
    dest = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype="float32")

    Mat = cv.getPerspectiveTransform(src, dest)
    result = cv.warpPerspective(original_image, Mat, (width, height))
    
    return result


def add_lines():
    lines_horiz = []
    lines_vert = []
    for i in range(offset, board_size+offset+1, board_size//16):
        l1 = [(offset, i), (board_size+offset-1, i)]
        lines_horiz.append(l1)
        l2 = [(i, offset), (i, board_size+offset-1)]
        lines_vert.append(l2)

    return lines_horiz, lines_vert


def draw_lines(lines_horiz, lines_vert, img):
    for line in lines_vert:
        cv.line(img, line[0], line[1], (255, 0, 255), 3)
    for line in lines_horiz:
        cv.line(img, line[0], line[1], (0, 255, 255), 3)
    return img


def run_all():
    files = os.listdir("../antrenare")
    for file in files:
        if file[-3:] == 'jpg':
            img = cv.imread("../antrenare/" + file)
            res = get_board(img)
            # show_image("Board", res)


def run_one(filename):
    file = cv.imread(filename)
    res = get_board(file)
    H, V = add_lines()
    # show_image("Board", res)
    return res

# run_one("imagini_auxiliare/06.jpg")
