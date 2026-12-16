# MATLAB laboratory works

Each lab is in its own folder. Run the scripts from inside their folder in MATLAB, because they read data and images by relative file name.

| Folder | Contents |
|--------|----------|
| lab1/ | Perceptron classifier that separates apples from pears by colour and roundness. `LAB1.m` trains on `Data.txt`; `IS_lab_1_template.m` is the lab template. `spalva_color.m` computes colour and `apvalumas_roundness.m` computes roundness from the apple and pear images. |
| lab2/ | `Lab2.m`: multilayer perceptron (MLP) function approximation with 6 tanh hidden neurons, trained by backpropagation. |
| lab3/ | `Lab3.m`: RBF network function approximation with two manually chosen Gaussian basis functions. |
| lab4/ | `Lab4.m`: handwritten letter recognition with an RBF classifier (`newrb`). `extract_letter_features.m` segments letters from the image and extracts features; the PNG files are the images it reads. |
| matlab_workspace.mat | Saved MATLAB workspace. |
