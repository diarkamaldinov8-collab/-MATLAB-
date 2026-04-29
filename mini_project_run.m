clc; clear; close all;
rng(42); % reproducibility
data = readtable('GermanCredit.csv');
y = strcmp(data.Risk, 'Good'); % 1 = вернет
data.Risk = [];
% one-hot encoding
X = table2array(varfun(@double, data));
cv1 = cvpartition(y, 'HoldOut', 0.4);
X_train = X(training(cv1), :);
y_train = y(training(cv1));
X_temp = X(test(cv1), :);
y_temp = y(test(cv1));
cv2 = cvpartition(y_temp, 'HoldOut', 0.5);
X_val = X_temp(training(cv2), :);
y_val = y_temp(training(cv2));
X_test = X_temp(test(cv2), :);
y_test = y_temp(test(cv2));
mu = mean(X_train);
sigma = std(X_train);
X_train = (X_train - mu) ./ sigma;
X_val   = (X_val - mu) ./ sigma;
X_test  = (X_test - mu) ./ sigma;
models = struct();
models.nb = fitcnb(X_train, y_train);
models.svm = fitcsvm(X_train, y_train, 'KernelFunction','rbf','Standardize',false);
models.rf = TreeBagger(100, X_train, y_train, 'Method','classification');
model_names = fieldnames(models);
results = [];
for i = 1:length(model_names)
    name = model_names{i};
    model = models.(name);
    if strcmp(name,'rf')
        [~, scores_val] = predict(model, X_val);
        scores_val = str2double(scores_val(:,2));
    else
        [~, scores_val] = predict(model, X_val);
        scores_val = scores_val(:,2);
    end
    best_f1 = 0;
    best_thr = 0.5;

    for t = linspace(0,1,100)
        preds = scores_val >= t;

        f1 = f1score(y_val, preds);

        if f1 > best_f1
            best_f1 = f1;
            best_thr = t;
        end
    end
    if strcmp(name,'rf')
        [~, scores_test] = predict(model, X_test);
        scores_test = str2double(scores_test(:,2));
    else
        [~, scores_test] = predict(model, X_test);
        scores_test = scores_test(:,2);
    end
    preds_test = scores_test >= best_thr;

    acc = mean(preds_test == y_test);
    prec = precision_score(y_test, preds_test);
    rec = recall_score(y_test, preds_test);
    f1 = f1score(y_test, preds_test);
    [Xroc, Yroc, ~, auc] = perfcurve(y_test, scores_test, 1);
    results = [results; acc, prec, rec, f1, auc];
    % ROC
    figure;
    plot(Xroc, Yroc);
    title(['ROC - ', name]);
    figure;
    confusionchart(y_test, preds_test);
    title(['Confusion - ', name]);
end
disp('Accuracy Precision Recall F1 AUC');
disp(results);
function f1 = f1score(y_true, y_pred)
    prec = precision_score(y_true, y_pred);
    rec = recall_score(y_true, y_pred);
    f1 = 2 * (prec * rec) / (prec + rec + eps);
end
function p = precision_score(y_true, y_pred)
    tp = sum((y_true==1) & (y_pred==1));
    fp = sum((y_true==0) & (y_pred==1));
    p = tp / (tp + fp + eps);
end
function r = recall_score(y_true, y_pred)
    tp = sum((y_true==1) & (y_pred==1));
    fn = sum((y_true==1) & (y_pred==0));
    r = tp / (tp + fn + eps);
end
