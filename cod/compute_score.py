from get_board import board_size, template_dim, offset, cv, np, show_image, Board


def match_corner_piece(corner_piece, template):
    res = cv.matchTemplate(corner_piece, template, cv.TM_CCOEFF_NORMED)
    maxi_corr = np.max(res)
    if maxi_corr < 0.5:  # corelatie mica => nu se potriveste template-ul in patch => diagonala principala are piese
        return 1
    else:
        return -1


def get_diagonals(board):
    board = cv.cvtColor(board, cv.COLOR_BGR2GRAY)
    padding = template_dim // 4
    # show_image("board", board)
    diagonals = []
    two_pts_template = cv.imread("../templates/two_points.jpg", cv.IMREAD_GRAYSCALE)
    two_pts_template = cv.resize(two_pts_template, (template_dim, template_dim))
    # show_image("temp", two_pts_template)

    top_left_patch = board[offset + template_dim - padding: offset + 2 * template_dim + padding,
                     offset + template_dim - padding: offset + 2 * template_dim + padding]
    diagonals.append(match_corner_piece(top_left_patch, two_pts_template))
    # show_image("1", top_left_patch)

    top_right_patch = board[offset + template_dim - padding: offset + 2 * template_dim + padding,
                      offset + 9 * template_dim - padding: offset + 10 * template_dim + padding]
    diagonals.append(match_corner_piece(top_right_patch, two_pts_template))
    # show_image("2", top_right_patch)

    bottom_left_patch = board[offset + 9 * template_dim - padding: offset + 10 * template_dim + padding,
                        offset + template_dim - padding: offset + 2 * template_dim + padding]
    diagonals.append(match_corner_piece(bottom_left_patch, two_pts_template))
    # show_image("3", bottom_left_patch)

    bottom_right_patch = board[offset + 9 * template_dim - padding: offset + 10 * template_dim + padding,
                         offset + 9 * template_dim - padding: offset + 10 * template_dim + padding]
    diagonals.append(match_corner_piece(bottom_right_patch, two_pts_template))
    # show_image("4", bottom_right_patch)
    return diagonals


def get_starting_configuration(initial_board):
    plus_one = []
    plus_two = []
    pieces_on_line = {k: [] for k in range(16)}
    pieces_on_columns = {k: [] for k in range(16)}
    top_left, top_right, bottom_left, bottom_right = get_diagonals(initial_board)

    for lin in range(1, 7):
        for col in range(1, 7):
            if top_left == 1:  # diagonala principala are piese
                if lin == col:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin == col-1 or lin == col+1:
                    plus_one.append((lin, col))
                if lin == col-5 or lin == col+5:
                    plus_two.append((lin, col))
            else:
                if lin+col == 7:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin+col in [6, 8]:
                    plus_one.append((lin, col))
                if lin == col and lin in [1, 6]:
                    plus_two.append((lin, col))

    for lin in range(1, 7):
        for col in range(9, 15):
            if top_right == 1:
                if lin == col-8:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin == col-9 or lin == col-7:
                    plus_one.append((lin, col))
                if lin+col == 15 and lin in [1, 6]:
                    plus_two.append((lin, col))
            else:
                if lin+col == 15:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin+col in [14, 16]:
                    plus_one.append((lin, col))
                if lin == col-8 and lin in [1, 6]: # (1,9) si (6,14)
                    plus_two.append((lin, col))

    for lin in range(9, 15):
        for col in range(1, 7):
            if bottom_left == 1:
                if lin == col + 8:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin == col + 7 or lin == col + 9:
                    plus_one.append((lin, col))
                if lin + col == 15 and lin in [9, 14]: # (9,6) si (14,1)
                    plus_two.append((lin, col))
            else:
                if lin + col == 15:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin + col in [14, 16]:
                    plus_one.append((lin, col))
                if lin == col + 8 and col in [1, 6]: # (9,1) si (14,6)
                    plus_two.append((lin, col))

    for lin in range(9, 15):
        for col in range(9, 15):
            if bottom_right == 1:
                if lin == col:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin == col-1 or lin == col+1:
                    plus_one.append((lin, col))
                if lin == col-5 or lin == col+5:
                    plus_two.append((lin, col))
            else:
                if lin + col == 23:
                    pieces_on_line[lin].append([col])
                    pieces_on_columns[col].append([lin])
                if lin + col in [22, 24]:
                    plus_one.append((lin, col))
                if lin == col and lin in [9, 14]:
                    plus_two.append((lin, col))

    # print(pieces_on_line)
    # print(pieces_on_columns)
    # print(plus_one)
    # print(plus_two)

    starting_board = Board(pieces_on_line, pieces_on_columns, plus_one, plus_two)
    return starting_board


def get_round_score(current_board: Board, positions):
    score = 0
    lines_to_check = set()
    columns_to_check = set()
    # print(f'All positions: {positions}')

    for pos in positions:
        if pos in current_board.bonus_one:
            score += 1
        if pos in current_board.bonus_two:
            score += 2

        lin, col = pos
        lines_to_check.add(lin)
        columns_to_check.add(col)

        pieces_on_column = current_board.pieces_on_columns[col]
        pieces_on_line = current_board.pieces_on_lines[lin]

        if lin not in sum(pieces_on_column, []):
            pieces_on_column.append([lin])
        pieces_on_column.sort(key=lambda x: x[0])

        # print(f'Pe coloana {col}: {pieces_on_column}')

        i = 0
        while i < len(pieces_on_column)-1:
            if max(pieces_on_column[i]) == min(pieces_on_column[i+1])-1:
                new_list = pieces_on_column[i] + pieces_on_column[i+1]
                pieces_on_column.pop(i)
                pieces_on_column.pop(i)
                pieces_on_column.insert(i, new_list)
                i -= 1
            i += 1

        if col not in sum(pieces_on_line, []):
            pieces_on_line.append([col])
        pieces_on_line.sort(key=lambda x: x[0])

        # print(f'Pe linia {lin}: {pieces_on_line}')

        i = 0
        while i < len(pieces_on_line)-1:
            if max(pieces_on_line[i]) == min(pieces_on_line[i+1])-1:
                new_list = pieces_on_line[i] + pieces_on_line[i+1]
                pieces_on_line.pop(i)
                pieces_on_line.pop(i)
                pieces_on_line.insert(i, new_list)
                i -= 1
            i += 1

        current_board.pieces_on_columns[col] = pieces_on_column
        current_board.pieces_on_lines[lin] = pieces_on_line

    lines_to_check = list(lines_to_check)
    columns_to_check = list(columns_to_check)

    for L in lines_to_check:
        pieces_on_line = current_board.pieces_on_lines[L]
        for secv in pieces_on_line:
            if len(secv) >= 2 and any(piece in columns_to_check for piece in secv):
                # print(f'punctez pe linia {L} secventa {secv} cu {len(secv)} puncte')
                score += len(secv)
                if len(secv) == 6:  # QUIRKLE!
                    score += 6
                break
    for C in columns_to_check:
        pieces_on_column = current_board.pieces_on_columns[C]
        for secv in pieces_on_column:
            if len(secv) >= 2 and any(piece in lines_to_check for piece in secv):
                # print(f'punctez pe coloana {C} secventa {secv} cu {len(secv)} puncte')
                score += len(secv)
                if len(secv) == 6:  # QUIRKLE!
                    score += 6
                break

    return current_board, score


