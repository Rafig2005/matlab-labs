close all
clear all
clc
%% read the image with hand-written characters
file_name = 'train_data.png';
train_features = extract_letter_features(file_name, 8);
%% Development of character recognizer
% take the features from cell-type variable and save into a matrix-type variable
P = cell2mat(train_features);
% create the matrices of correct answers for each line (number of matrices = number of symbol lines)
T = [eye(11), eye(11), eye(11), eye(11), eye(11), eye(11), eye(11), eye(11)];
% create an RBF network for classification with 8 neurons, and sigma = 1
net = newrb(P,T,0,1,8);

%% Test of the network (recognizer)
% estimate output of the network for unknown symbols (row, that were not used during training)
P2 = P(:,12:22);
Y2 = sim(net, P2);
% find which neural network output gives maximum value
[a2, b2] = max(Y2);
%% Visualize result
% calculate the total number of symbols in the row
num_letters = size(P2,2);
% we will save the result in variable 'answer'
answer = [];
for k = 1:num_letters
    switch b2(k)
        case 1
            % the symbol here should be the same as written first symbol in your image
            answer = [answer, 'A'];
        case 2
            answer = [answer, 'B'];
        case 3
            answer = [answer, 'C'];
        case 4
            answer = [answer, 'D'];
        case 5
            answer = [answer, 'E'];
        case 6
            answer = [answer, 'F'];
        case 7
            answer = [answer, 'G'];
        case 8
            answer = [answer, 'H'];
        case 9
            answer = [answer, 'I'];
        case 10
            answer = [answer, 'J'];
        case 11
            answer = [answer, 'K'];
    end
end
% show the result in command window
disp(answer)
% % figure(7), text(0.1,0.5,answer,'FontSize',38)
%% Extract features of the test image
file_name = 'test_kada.png';
test_features = extract_letter_features(file_name, 1);

%% Perform letter/symbol recognition
% features from cell-variable are stored to matrix-variable
P2 = cell2mat(test_features);
% estimating neuran network output for newly estimated features
Y2 = sim(net, P2);
% searching which output gives maximum value
[a2, b2] = max(Y2);
%% Visualization of result
% calculating number of symbols - number of columns
num_letters = size(P2,2);
% we will save the result in variable 'answer'
answer = [];
for k = 1:num_letters
    switch b2(k)
        case 1
            answer = [answer, 'A'];
        case 2
            answer = [answer, 'B'];
        case 3
            answer = [answer, 'C'];
        case 4
            answer = [answer, 'D'];
        case 5
            answer = [answer, 'E'];
        case 6
            answer = [answer, 'F'];
        case 7
            answer = [answer, 'G'];
        case 8
            answer = [answer, 'H'];
        case 9
            answer = [answer, 'I'];
        case 10
            answer = [answer, 'J'];
        case 11
            answer = [answer, 'K'];
    end
end
% show the result in command window
% disp(answer)
figure(8), text(0.1,0.5,answer,'FontSize',38), axis off
%% extract features for next/another test image
file_name = 'test_fikcija.png';
test_features = extract_letter_features(file_name, 1);

%% Perform letter/symbol recognition
% features from cell-variable are moved to a matrix-variable
P2 = cell2mat(test_features);
% estimate the network output for unknown features
Y2 = sim(net, P2);
% find which network output gives the maximum value
[a2, b2] = max(Y2);
%% Visualize result
% calculate the total number of symbols - number of columns of P2
num_letters = size(P2,2);
% we will save the result in variable 'answer'
answer = [];
for k = 1:num_letters
    switch b2(k)
        case 1
            answer = [answer, 'A'];
        case 2
            answer = [answer, 'B'];
        case 3
            answer = [answer, 'C'];
        case 4
            answer = [answer, 'D'];
        case 5
            answer = [answer, 'E'];
        case 6
            answer = [answer, 'F'];
        case 7
            answer = [answer, 'G'];
        case 8
            answer = [answer, 'H'];
        case 9
            answer = [answer, 'I'];
        case 10
            answer = [answer, 'J'];
        case 11
            answer = [answer, 'K'];
    end
end
% show the result in command window
% disp(answer)
figure(9), text(0.1,0.5,answer,'FontSize',38), axis off