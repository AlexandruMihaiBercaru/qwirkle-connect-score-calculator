from get_board import *
from match_color import match_color_2
from compute_score import get_starting_configuration, get_round_score


def find_piece_locations(prev_image=None, curr_image=None):
    """
    :param prev_image
    :param curr_image
    :return: intoarce locatiile pieselor nou plasate la fiecare runda,
    sub forma unei liste de tupluri
    """
    locations = []
    loc = []
    mean_thresh = 30
    prev_board = get_board(prev_image)
    curr_board = get_board(curr_image)

    lines_horiz, lines_vert = add_lines()
    board_copy = np.copy(curr_board)
    # board_with_lines = draw_lines(lines_horiz, lines_vert, board_copy)
    # show_image("lined current board", board_with_lines)

    prev_board = cv.cvtColor(prev_board, cv.COLOR_BGR2GRAY)
    curr_board = cv.cvtColor(curr_board, cv.COLOR_BGR2GRAY)

    diff_board = cv.absdiff(prev_board, curr_board)

    # show_image("Previous", prev_board)
    # show_image("New", curr_board)
    # show_image("Diff", diff_board)

    diff_board = cv.erode(diff_board, kernel=np.ones((9, 9), np.uint8))
    _, diff_board = cv.threshold(diff_board, 40, 255, cv.THRESH_BINARY)

    # show_image("Diff", diff_board)

    for i in range(len(lines_horiz) - 1):
        for j in range(len(lines_vert) - 1):
            w_min = lines_vert[j][0][0]
            w_max = lines_vert[j + 1][1][0]
            h_min = lines_horiz[i][0][1]
            h_max = lines_horiz[i + 1][1][1]
            current_patch = np.copy(diff_board[h_min:h_max, w_min:w_max])


            top_margin = current_patch[:64, :].copy()
            bottom_margin = current_patch[-64:, :].copy()
            left_margin = current_patch[:, :64].copy()
            right_margin = current_patch[:, -64:].copy()

            mean_top_margin = np.mean(top_margin)
            mean_bottom_margin = np.mean(bottom_margin)
            mean_left_margin = np.mean(left_margin)
            mean_right_margin = np.mean(right_margin)

            if mean_top_margin > 0 and mean_bottom_margin > 0 and mean_left_margin > 0 and mean_right_margin > 0:
                patch_mean = np.mean(current_patch)

                # daca media pixelilor este mai mare decat pragul, atunci consider ca a fost adaugata o piesa aici
                if patch_mean > mean_thresh:
                    locations.append((i + 1, chr(j + 65)))
                    loc.append((i, j))
    return locations, loc, board_copy


# folosita pentru a vizualiza regiunea din tabla in care am adaugat piese
def extract_region(locations, board):
    # locations -> lista de perechi (linie, coloana) (corespunzatoare parcurgerii grid-ului)
    lines = set([l[0] for l in locations])
    columns = set([l[1] for l in locations])

    if len(lines) == 1:  # dispuse pe linie
        vertical_padding, horizontal_padding = template_dim // 4, template_dim // 2
        line = lines.pop()
        hmin = template_dim * line + offset - vertical_padding
        hmax = template_dim * (line+1) + offset + vertical_padding
        wmin = template_dim * min(columns) + offset - horizontal_padding
        wmax = template_dim * (max(columns) + 1) + offset + horizontal_padding

    elif len(columns) == 1:  # piese dispuse pe o coloana
        vertical_padding, horizontal_padding = template_dim // 2, template_dim // 4
        column = columns.pop()
        hmin = template_dim * min(lines) + offset - vertical_padding
        hmax = template_dim * (max(lines) + 1) + offset + vertical_padding
        wmin = template_dim * column + offset - horizontal_padding
        wmax = template_dim * (column+1) + offset + horizontal_padding

    pieces_zone = board[hmin:hmax, wmin:wmax].copy()
    # show_image("New pieces", pieces_zone)
    return pieces_zone


def run_detections(in_folder_name, out_folder_name):
    for joc in range(1, 6):

        img_name = in_folder_name + str(joc) + "_00.jpg"
        img_start = cv.imread(img_name)
        board_start = get_board(img_start)

        board_details_before = get_starting_configuration(board_start)

        for mutare in range(1, 21):

            prev_img_name = str(joc) + "_" + ("0" + str(mutare - 1) if mutare - 1 <= 9 else str(mutare - 1)) + ".jpg"
            curr_img_name = str(joc) + "_" + ("0" + str(mutare) if mutare <= 9 else str(mutare)) + ".jpg"
            # print(prev_img_name, curr_img_name)
            previous_image = cv.imread(in_folder_name + prev_img_name)
            current_image = cv.imread(in_folder_name + curr_img_name)

            # PASUL 1: determin locatiile de pe tabla unde s-au adaugat piesele
            locations_formatted, locations_grid, board = find_piece_locations(previous_image, current_image)

            # PASUL 2: calculez scorul rundei (nu am nevoie de forma si/sau culoare)
            board_details_after, score = get_round_score(board_details_before, locations_grid)
            board_details_before = board_details_after

            board_copy = cv.cvtColor(board, cv.COLOR_BGR2GRAY)
            _, thresh = cv.threshold(board_copy, 60, 255, cv.THRESH_BINARY)
            thresh = cv.erode(thresh, kernel=np.ones((3, 3), np.uint8))
            board_binary = cv.medianBlur(thresh, ksize=5)

            lin = set([l[0] for l in locations_grid])
            col = set([l[1] for l in locations_grid])
            if len(lin) == 1:  # dispuse pe linie
                vertical_padding, horizontal_padding = template_dim // 3, template_dim // 2
            elif len(col) == 1:  # piese dispuse pe o coloana
                vertical_padding, horizontal_padding = template_dim // 2, template_dim // 3

            pieces = []
            pieces_rgb = []
            shape_and_color = []

            # PASUL 3: pentru fiecare piesa, aplic template matching pentru forme

            for l in locations_grid:
                i, j = l[0], l[1]
                hmin = offset + i * template_dim - vertical_padding
                hmax = offset + (i + 1) * template_dim + vertical_padding
                wmin = offset + j * template_dim - horizontal_padding
                wmax = offset + (j + 1) * template_dim + horizontal_padding

                piece_rgb = board[hmin:hmax, wmin:wmax].copy()
                piece = board_binary[hmin:hmax, wmin:wmax].copy()
                # show_image("new_piece", piece)
                pieces.append(piece)
                pieces_rgb.append(piece_rgb)

            for idx, piece in enumerate(pieces):
                max_values = []
                max_locations = []
                for k in range(1, 7):  # iau template-urile pentru forma
                    template = cv.imread("../templates/binary/" + str(k) + ".jpg", cv.IMREAD_GRAYSCALE)

                    res = cv.matchTemplate(piece, template, cv.TM_CCOEFF_NORMED)
                    min_val, max_val, min_loc, max_loc = cv.minMaxLoc(res)
                    max_values.append(max_val)
                    max_locations.append(max_loc)

                max_values = np.array(max_values)
                best_fit, shape = np.max(max_values), np.argmax(max_values) + 1

                location = max_locations[shape-1]
                current_rbg_piece = pieces_rgb[idx]
                square = current_rbg_piece[location[1]:location[1]+template_dim, location[0]:location[0]+template_dim]

                # show_image("piesa square", square)

                # PASUL 4: detectia culorii pentru fiecare piesa
                color = match_color_2(square, str(shape))
                shape_and_color.append(str(shape)+color)

            '''
            locations_formatted: lista cu pozitiile pieselor
            shape_and_color: lista cu forma si culoarea detectate
            score: scorul rundei
            '''
            if not os.path.exists(out_folder_name):
                os.makedirs(out_folder_name)
            nume_fisier = str(joc) + "_" + ("0" + str(mutare) if mutare <= 9 else str(mutare)) + ".txt"
            file = open(out_folder_name + nume_fisier, 'w')
            for idx in range(len(locations_formatted)):
                lin, col = str(locations_formatted[idx][0]), str(locations_formatted[idx][1])
                file.write(lin + col + " " + shape_and_color[idx] + "\n")
            file.write(str(score))
            file.close()

            print(f'Finished writing file: {nume_fisier}')


