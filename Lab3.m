clear; clc; close all;

%% Training data (20 examples)
x = 0.1:1/22:1;
d = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x))/2;

%% Hidden layer: two Gaussian RBFs, chosen manually
% F = exp(-(x-c)^2/(2*r^2))
c1 = 0.2;   r1 = 0.15;     
c2 = 0.9;   r2 = 0.15;     

%% Output layer parameters (to be trained)
w1 = rand(1);
w2 = rand(1);
w0 = rand(1);

%% Training parameters
eta = 0.05;
maxEpochs = 4500;
loss = zeros(1,maxEpochs);

%% Training loop (perceptron / delta rule, update after every example)
for epoch = 1:maxEpochs
    for i = 1:length(x)

        % Outputs of RBF neurons
        F1 = exp(-(x(i)-c1)^2/(2*r1^2));
        F2 = exp(-(x(i)-c2)^2/(2*r2^2));

        % Output neuron (linear activation)
        y = w1*F1 + w2*F2 + w0;

        % Error
        e = d(i) - y;

        % Update output layer parameters
        w1 = w1 + eta*e*F1;
        w2 = w2 + eta*e*F2;
        w0 = w0 + eta*e;
    end

    % Mean squared error after each epoch
    F1all = exp(-(x-c1).^2/(2*r1^2));
    F2all = exp(-(x-c2).^2/(2*r2^2));
    prediction = w1*F1all + w2*F2all + w0;
    loss(epoch) = mean((d-prediction).^2);
end

%% Training results
fprintf('w1 = %.4f\nw2 = %.4f\nw0 = %.4f\n', w1, w2, w0);
fprintf('Training MSE: %.8f\n', loss(end));

%% Test on a dense grid
xTest = linspace(0.1,1,201);
dTest = (1 + 0.6*sin(2*pi*xTest/0.7) + ...
         0.3*sin(2*pi*xTest))/2;

y_new = zeros(1,length(xTest));
for i = 1:length(xTest)
    F1 = exp(-(xTest(i)-c1)^2/(2*r1^2));
    F2 = exp(-(xTest(i)-c2)^2/(2*r2^2));
    y_new(i) = w1*F1 + w2*F2 + w0;
end
fprintf('Dense-grid MSE: %.8f\n', mean((dTest-y_new).^2));

%% Function approximation
figure;
plot(xTest,dTest,'b-');
hold on;
plot(xTest,y_new,'r--');
plot(x,d,'ko');
grid on;
xlabel('x'); ylabel('y');
title('RBF network: function approximation');
legend('Target','RBF prediction','Training samples');

%% Gaussian basis functions
figure;
plot(xTest, exp(-(xTest-c1).^2/(2*r1^2)), 'm-', ...
     xTest, exp(-(xTest-c2).^2/(2*r2^2)), 'g-');
grid on;
xlabel('x'); ylabel('F');
title('The two radial basis functions');
legend('F1 (c1, r1)','F2 (c2, r2)');

%% Training error
figure;
semilogy(1:maxEpochs,loss);
grid on;
xlabel('Epoch'); ylabel('MSE');
title('Training error');