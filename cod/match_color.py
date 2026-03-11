from get_board import cv, np, os, show_image, template_dim

"""
def match_color(patch_rgb, shape_id=None):
    temp = cv.cvtColor(patch_rgb, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(temp, 55, 255, cv.THRESH_BINARY)

    thresh = cv.erode(thresh, kernel=np.ones((3, 3), np.uint8))
    thresh = cv.medianBlur(thresh, ksize=5)
    mask = cv.cvtColor(thresh, cv.COLOR_GRAY2BGR)
    # show_image("m", mask)
    patch_rgb = cv.bitwise_and(patch_rgb, mask)
    # elimin luminozitatea
    patch_rgb = np.clip(cv.addWeighted(patch_rgb, 1, np.zeros(patch_rgb.shape, patch_rgb.dtype), 0, -10), 0, 255)

    central_pix = patch_rgb[template_dim//2, template_dim//2]
    red_pix = cv.imread(f"templates/color/{shape_id}R.jpg")[template_dim//2, template_dim//2]
    orange_pix = cv.imread(f"templates/color/{shape_id}O.jpg")[template_dim//2, template_dim//2]

    red_dist = np.mean(cv.absdiff(central_pix, red_pix))
    orange_dist = np.mean(cv.absdiff(central_pix, orange_pix))

    # daca distanta pana la rosu este mai mare, atunci o fac mai deschisa:
    if red_dist > orange_dist:
        patch_rgb = cv.addWeighted(patch_rgb, 1, np.zeros(patch_rgb.shape, patch_rgb.dtype), 0, 20)

    show_image("patch", patch_rgb)

    min_diff = np.inf
    all_templates = os.listdir("templates/color")
    for template_name in all_templates:
        if template_name[0] == shape_id:
            template = cv.imread("templates/color/" + template_name)
            diff = cv.absdiff(patch_rgb, template)
            show_image("diff", diff)
            diff_mean = np.mean(diff)
            if diff_mean < min_diff:
                min_diff = diff_mean
                color_id = template_name[1]

    print(f'Best color match: {color_id}')
    return color_id
"""


def match_color_2(patch_rgb, shape_id=None):
    # elimin fundalul
    temp = cv.cvtColor(patch_rgb, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(temp, 58, 255, cv.THRESH_BINARY)
    mask_bw = thresh
    thresh = cv.erode(thresh, kernel=np.ones((3, 3), np.uint8))
    thresh = cv.medianBlur(thresh, ksize=5)
    mask = cv.cvtColor(thresh, cv.COLOR_GRAY2BGR)
    # show_image("m", mask)
    patch_rgb = cv.bitwise_and(patch_rgb, mask)
    # show_image("m", patch_rgb)
    patch_hsv = cv.cvtColor(patch_rgb, cv.COLOR_BGR2HSV)

    patch_h, patch_s, patch_v = patch_hsv[:, :, 0], patch_hsv[:, :, 1], patch_hsv[:, :, 2]
    hsv_mask = (mask_bw == 255) & (patch_v > 50)

    mean_h = np.mean(patch_h[hsv_mask])
    mean_s = np.mean(patch_s[hsv_mask])

    min_diff = np.inf
    color_id = None
    all_templates = os.listdir("../templates/color")
    for template_name in all_templates:
        if template_name[0] == shape_id:
            template = cv.imread("../templates/color/" + template_name)

            template_gray = cv.cvtColor(template, cv.COLOR_BGR2GRAY)
            _, template_mask = cv.threshold(template_gray, 10, 255, cv.THRESH_BINARY)

            template_hsv = cv.cvtColor(template, cv.COLOR_BGR2HSV)
            template_h = np.mean(template_hsv[:, :, 0][template_mask == 255])
            template_s = np.mean(template_hsv[:, :, 1][template_mask == 255])

            dh = min(abs(mean_h - template_h), 180 - abs(mean_h - template_h))
            ds = abs(mean_s - template_s)

            diff = 4 * dh + 0.5 * ds

            if diff < min_diff:
                min_diff = diff
                color_id = template_name[1]

    # print(f'Best color match: {color_id}')
    return color_id

