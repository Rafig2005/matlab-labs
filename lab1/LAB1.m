clear; clc; close all;

% Data.txt rows: colour, roundness, desired output (apple = 1, pear = -1)
Data = load('Data.txt');
x1 = Data(:,1)';
x2 = Data(:,2)';
d  = Data(:,3)';

% training set as in the template: 3 apples + 2 pears
train = [1 2 3 10 11];
test  = setdiff(1:length(d), train);

% random start
w1 = randn(1);
w2 = randn(1);
b  = randn(1);
eta = 0.1;

% training
for epoch = 1:1000

    for k = train
        v = x1(k)*w1 + x2(k)*w2 + b;
        if v > 0
            y = 1;
        else
            y = -1;
        end
        e = d(k) - y;

        w1 = w1 + eta*e*x1(k);
        w2 = w2 + eta*e*x2(k);
        b  = b  + eta*e;
    end

    % total error on the training set with the new parameters
    E = 0;
    for k = train
        v = x1(k)*w1 + x2(k)*w2 + b;
        if v > 0
            y = 1;
        else
            y = -1;
        end
        E = E + abs(d(k) - y);
    end

    if E == 0
        break;
    end
end

fprintf('Epochs: %d, training error: %d\n', epoch, E);
fprintf('w1 = %.4f  w2 = %.4f  b = %.4f\n', w1, w2, b);

% check on objects not used for training
correct = 0;
for k = test
    v = x1(k)*w1 + x2(k)*w2 + b;
    if v > 0
        y = 1;
    else
        y = -1;
    end
    correct = correct + (y == d(k));
end
fprintf('Test accuracy: %d / %d\n', correct, length(test));

% plot with the decision line x2 = -x1*w1/w2 - b/w2
figure; hold on; grid on;
plot(x1(d==1),  x2(d==1),  'ro');
plot(x1(d==-1), x2(d==-1), 'gs');
xl = [min(x1)-0.05, max(x1)+0.05];
plot(xl, -xl*w1/w2 - b/w2, 'b-');
xlabel('x1 (colour)'); ylabel('x2 (roundness)');
legend('apples', 'pears', 'decision line');