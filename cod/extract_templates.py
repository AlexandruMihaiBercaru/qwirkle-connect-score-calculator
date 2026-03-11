from get_board import *
'''
    Pentru extragerea template-urilor, am segmentat tabla dintr-o imagine din folderul imagini_auxiliare
    care continea toate piesele de joc, pe care am salvat-o pentru a putea selecta (manual) subimagini 
    Dupa ce am salvat imagini cu fiecare piesa, le-am procesat pentru a le aduce la o dimensiune standard si a elimina 
    eventualul zgomot.
'''

def save_board_with_pieces():
    board_image = cv.imread('../imagini_auxiliare/08.jpg')

    board = get_board(board_image)
    # show_image("Templates", board)
    lines_horizontal, lines_vertical = add_lines()
    lined_board = draw_lines(lines_horizontal, lines_vertical, board)
    # show_image("Board v.2", lined_board)
    # cv.imwrite("Board", board)

# save_board_with_pieces()


files = os.listdir("../templates/first_extractions/")

for file_name in files:
    if file_name[-3:] == 'jpg':
        img = cv.imread("../templates/first_extractions/" + file_name)
        img_nou = cv.resize(img, (template_dim, template_dim))

        temp = cv.cvtColor(img_nou, cv.COLOR_BGR2GRAY)
        _, thresh = cv.threshold(temp, 62, 255, cv.THRESH_BINARY)

        thresh = cv.erode(thresh, kernel=np.ones((3, 3), np.uint8))
        thresh = cv.medianBlur(thresh, ksize=5)
        mask = cv.cvtColor(thresh, cv.COLOR_GRAY2BGR)
        # show_image("m", mask)

        template = cv.bitwise_and(img_nou, mask)
        # show_image("t", template)

        brightness = 10
        # fac mai intunecate template-urile rosii si mai deschise pe cele portocalii
        if file_name[1] == 'R':
            template = np.clip(cv.addWeighted(template, 1, np.zeros(template.shape, template.dtype), 0, -brightness),
                               0, 255)

        if file_name[1] == 'O':
            template = cv.addWeighted(template, 1, np.zeros(template.shape, template.dtype), 0, brightness)
        cv.imwrite("../templates/color/" + file_name, template)

        '''
        iau un set de 6 piese de aceeasi culoare (in acest caz, albastre), pe care le transform in binar pentru
        a le putea folosi la template matching
        '''
        if file_name[1] == 'B':
            grayscale_template = cv.cvtColor(template, cv.COLOR_BGR2GRAY)
            # show_image("template gri", grayscale_template)

            _, binary_template = cv.threshold(grayscale_template, 30, 255, cv.THRESH_BINARY)
            cv.imwrite("../templates/binary/" + file_name[0] + ".jpg", binary_template)
            # show_image("template gri", grayscale_template)
