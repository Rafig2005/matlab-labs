clear; clc; close all;
rng(7);

%% Training data
x = 0.1:1/22:1;
d = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x))/2;

%% Hidden layer weights
w11_1 = randn(1);
w21_1 = randn(1);
w31_1 = randn(1);
w41_1 = randn(1);
w51_1 = randn(1);
w61_1 = randn(1);

% Hidden layer biases
b1_1 = randn(1);
b2_1 = randn(1);
b3_1 = randn(1);
b4_1 = randn(1);
b5_1 = randn(1);
b6_1 = randn(1);

%% Output layer weights
w11_2 = 0.3*randn(1);
w12_2 = 0.3*randn(1);
w13_2 = 0.3*randn(1);
w14_2 = 0.3*randn(1);
w15_2 = 0.3*randn(1);
w16_2 = 0.3*randn(1);

% Output layer bias
b1_2 = 0;

%% Training parameters
eta = 0.2;
maxEpochs = 100000;
loss = zeros(1,maxEpochs);

%% Training loop
for epoch = 1:maxEpochs
    for i = 1:length(x)

        % Weighted sum of hidden neurons
        v1_1 = w11_1*x(i) + b1_1;
        v2_1 = w21_1*x(i) + b2_1;
        v3_1 = w31_1*x(i) + b3_1;
        v4_1 = w41_1*x(i) + b4_1;
        v5_1 = w51_1*x(i) + b5_1;
        v6_1 = w61_1*x(i) + b6_1;

        % Activation function of hidden layer
        y1_1 = tanh(v1_1);
        y2_1 = tanh(v2_1);
        y3_1 = tanh(v3_1);
        y4_1 = tanh(v4_1);
        y5_1 = tanh(v5_1);
        y6_1 = tanh(v6_1);

        % Output layer
        v1_2 = w11_2*y1_1 + w12_2*y2_1 + ...
               w13_2*y3_1 + w14_2*y4_1 + ...
               w15_2*y5_1 + w16_2*y6_1 + b1_2;

        % Linear activation function
        y1_2 = v1_2;

        % Network output
        y = y1_2;

        % Error
        e = d(i) - y;

        % Backpropagation
        delta1_2 = e;

        delta1_1 = (1-y1_1^2)*delta1_2*w11_2;
        delta2_1 = (1-y2_1^2)*delta1_2*w12_2;
        delta3_1 = (1-y3_1^2)*delta1_2*w13_2;
        delta4_1 = (1-y4_1^2)*delta1_2*w14_2;
        delta5_1 = (1-y5_1^2)*delta1_2*w15_2;
        delta6_1 = (1-y6_1^2)*delta1_2*w16_2;

        % Update output layer weights
        w11_2 = w11_2 + eta*delta1_2*y1_1;
        w12_2 = w12_2 + eta*delta1_2*y2_1;
        w13_2 = w13_2 + eta*delta1_2*y3_1;
        w14_2 = w14_2 + eta*delta1_2*y4_1;
        w15_2 = w15_2 + eta*delta1_2*y5_1;
        w16_2 = w16_2 + eta*delta1_2*y6_1;

        % Update output layer bias
        b1_2 = b1_2 + eta*delta1_2;

        % Update hidden layer weights
        w11_1 = w11_1 + eta*delta1_1*x(i);
        w21_1 = w21_1 + eta*delta2_1*x(i);
        w31_1 = w31_1 + eta*delta3_1*x(i);
        w41_1 = w41_1 + eta*delta4_1*x(i);
        w51_1 = w51_1 + eta*delta5_1*x(i);
        w61_1 = w61_1 + eta*delta6_1*x(i);

        % Update hidden layer biases
        b1_1 = b1_1 + eta*delta1_1;
        b2_1 = b2_1 + eta*delta2_1;
        b3_1 = b3_1 + eta*delta3_1;
        b4_1 = b4_1 + eta*delta4_1;
        b5_1 = b5_1 + eta*delta5_1;
        b6_1 = b6_1 + eta*delta6_1;

    end

    % Predictions after each epoch
    prediction = ...
        w11_2*tanh(w11_1*x+b1_1) + ...
        w12_2*tanh(w21_1*x+b2_1) + ...
        w13_2*tanh(w31_1*x+b3_1) + ...
        w14_2*tanh(w41_1*x+b4_1) + ...
        w15_2*tanh(w51_1*x+b5_1) + ...
        w16_2*tanh(w61_1*x+b6_1) + b1_2;

    % Mean squared error
    loss(epoch) = mean((d-prediction).^2);

    % Stopping condition
    if loss(epoch) <= 1e-4
        break;
    end
end

%% Training results
loss = loss(1:epoch);
fprintf('Epochs: %d\n', epoch);
fprintf('Training MSE: %.8f\n', loss(end));

%% Test the trained network
xTest = linspace(0.1,1,201);
dTest = (1 + 0.6*sin(2*pi*xTest/0.7) + ...
         0.3*sin(2*pi*xTest))/2;

y_new = zeros(1,length(xTest));

for i = 1:length(xTest)

    % Weighted sum
    v1_1 = w11_1*xTest(i) + b1_1;
    v2_1 = w21_1*xTest(i) + b2_1;
    v3_1 = w31_1*xTest(i) + b3_1;
    v4_1 = w41_1*xTest(i) + b4_1;
    v5_1 = w51_1*xTest(i) + b5_1;
    v6_1 = w61_1*xTest(i) + b6_1;

    % Activation function of hidden layer
    y1_1 = tanh(v1_1);
    y2_1 = tanh(v2_1);
    y3_1 = tanh(v3_1);
    y4_1 = tanh(v4_1);
    y5_1 = tanh(v5_1);
    y6_1 = tanh(v6_1);

    % Output layer
    v1_2 = w11_2*y1_1 + w12_2*y2_1 + ...
           w13_2*y3_1 + w14_2*y4_1 + ...
           w15_2*y5_1 + w16_2*y6_1 + b1_2;

    y1_2 = v1_2;

    % Network prediction
    y_new(i) = y1_2;
end

fprintf('Dense-grid MSE: %.8f\n', ...
    mean((dTest-y_new).^2));

%% Function approximation
figure;
plot(xTest,dTest,'b-');
hold on;
plot(xTest,y_new,'r--');
plot(x,d,'ko');
grid on;

xlabel('x');
ylabel('y');
title('MLP Function approximation');
legend('Target','MLP prediction','Training samples');

%% Training error
figure;
semilogy(1:epoch,loss);
grid on;

xlabel('Epoch');
ylabel('MSE');
title('Training error');