Librariile necesare pentru rularea solutiei:

numpy==2.2.6
opencv_python==4.12.0.88

Directorul 'cod' contine toate script-urile cu codul sursa elaborat pentru rezolvarea temei.
Pentru task-ul principal (detectia pieselor si calcularea scorului in scenariul cu tabla de joc), se va rula script-ul
'run_project.py'.
Script-ul contine apelul functiei 'run_detections(input_folder_name, output_folder_name)', unde:
    - input_folder_name: string cu calea catre directorul care contine imaginile de test;
    - output_folder_name: string cu calea catre directorul in care se vor genera toate fisierele .txt,
     ce vor contine detectiile obtinute in urma rularii solutiei
    (Daca acel folder nu exista pe masina dvs., va fi creat la prima rulare).

Directorul 'cod' ar trebui sa se afle la acelasi nivel al sistemului de fisiere cu directoarele 'antrenare/', 'testare/' si 'templates/'.
