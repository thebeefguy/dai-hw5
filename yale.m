clear;
clc;
X_train = []; 
train_labels = [];       
X_test = [];       
test_labels = []; 

data_path = 'CroppedYale';  % folder containing Yale subfolders
folders = dir(fullfile(data_path, 'yaleB*'));


for p = 1:numel(folders)
    folder_name = folders(p).name;
    folder_path = fullfile(data_path, folder_name);
    imgs = dir(fullfile(folder_path, '*.pgm'));
    num_imgs = numel(imgs);

    num_train = min(40, num_imgs);
    num_test  = num_imgs - num_train;

    for j = 1:num_train
        fname = fullfile(folder_path, imgs(j).name);
        im = double(imread(fname));
        X_train = [X_train, im(:)];
        train_labels = [train_labels, p];
    end
    for j = num_train+1:num_imgs
        fname = fullfile(folder_path, imgs(j).name);
        im = double(imread(fname));
        X_test = [X_test, im(:)];
        test_labels = [test_labels, p];
    end
end



n = size(X_train, 2); 
x_bar = mean(X_train, 2);
Z = (X_train - repmat(x_bar, 1, n)) / sqrt(n - 1);
L= Z'*Z;

[V, D] = eig(L);
[eigVals, sortIdx] = sort(diag(D), 'descend');
V = V(:, sortIdx);
D = diag(eigVals);

k_vals = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 170];

U = Z*V;

for i = 1:size(U, 2)
    U(:, i) = U(:, i) / norm(U(:, i));
end

A = X_train - repmat(x_bar, 1, n);    
num_tests = size(X_test, 2);
A_test = X_test - repmat(x_bar, 1, num_tests);

train_coeffs_full = U' * A;       
test_coeffs_full  = U' * A_test; 

recognition_rates1 = zeros(size(k_vals));

for ki = 1:length(k_vals)
    k = k_vals(ki);
    
    train_proj = train_coeffs_full(1:k, :);
    test_proj  = test_coeffs_full(1:k, :);
    
    correct = 0;
    for t = 1:num_tests
        tc = test_proj(:, t);                   
        diffs = train_proj - repmat(tc, 1, n);  
        d2 = sum(diffs.^2, 1);                  
        [min_val, idx_min] = min(d2);                 
        predicted_label = train_labels(idx_min);
        
        if predicted_label == test_labels(t)
            correct = correct + 1;
        end
    end
    
    recognition_rates1(ki) = correct / num_tests;

    fprintf('k = %3d  -> recognition = %5.2f%% (%d/%d)\n', ...
        k, 100*recognition_rates1(ki), correct, num_tests);
end

recognition_rates1  = recognition_rates1(:);
k_vals             = k_vals(:);

figure;
plot(k_vals, recognition_rates1 * 100, '-o', 'LineWidth', 1.5);

xlabel('k');
ylabel('Recognition Rate (%)');
title('Recognition Rate vs k (Yale)');
grid on;



k_vals_2 = [1, 2, 3, 5, 10, 15, 20, 30, 50, 60, 65, 75, 100, 150, 170];

recognition_rates2 = zeros(size(k_vals_2));
recognition_excl3 = zeros(size(k_vals_2));

for ki = 1:length(k_vals_2)
    k = k_vals_2(ki);
    
    train_proj = train_coeffs_full(1:k, :);
    test_proj  = test_coeffs_full(1:k, :);
    
    correct = 0;
    for t = 1:num_tests
        tc = test_proj(:, t);                   
        diffs = train_proj - repmat(tc, 1, n);  
        d2 = sum(diffs.^2, 1);                  
        [min_val, idx_min] = min(d2);                 
        predicted_label = train_labels(idx_min);
        
        if predicted_label == test_labels(t)
            correct = correct + 1;
        end
    end
    
    recognition_rates2(ki) = correct / num_tests;

    if k > 3
        train_proj_excl3 = train_coeffs_full(4:k, :);
        test_proj_excl3  = test_coeffs_full(4:k, :);
    else
        %what do we even do if k<3
        train_proj_excl3 = train_coeffs_full(1:k, :); 
        test_proj_excl3  = test_coeffs_full(1:k, :);
    end
    
    correct_excl3 = 0;
    for t = 1:num_tests
        tc = test_proj_excl3(:, t);
        diffs = train_proj_excl3 - repmat(tc, 1, n);
        d2 = sum(diffs.^2, 1);
        [min_val3, idx_min] = min(d2);
        predicted = train_labels(idx_min);
        if predicted == test_labels(t)
            correct_excl3 = correct_excl3 + 1;
        end
    end
    recognition_excl3(ki) = correct_excl3 / num_tests;

    fprintf('k = %3d  -> recognition = %5.2f%% (%d/%d)\n', ...
        k, 100*recognition_rates2(ki), correct, num_tests);
end

recognition_rates2  = recognition_rates2(:);
recognition_excl3  = recognition_excl3(:);
k_vals_2            = k_vals_2(:);

figure;
plot(k_vals_2, recognition_rates2 * 100, '-o', 'LineWidth', 1.5); hold on;
plot(k_vals_2, recognition_excl3 * 100, '-s', 'LineWidth', 1.5);

xlabel('Number of Eigenfaces (k)');
ylabel('Recognition Rate (%)');
title('Recognition Rate vs Number of Eigenfaces (Yale)');
legend('All Coefficients', 'Excluding Top 3', 'Location', 'best');
grid on;

%{
%reconstruction
orig_face = X_test(:, 1);
A_face = orig_face - x_bar;
alpha_full = U' * A_face;

k_show = [2, 10, 20, 50, 75, 100, 125, 150, 175];

figure;
for i = 1:9
    k = k_show(i);
    
    Uk = U(:, 1:k);
    alpha_k = alpha_full(1:k);
    
    recon_face = x_bar + Uk * alpha_k;
    
    subplot(3, 3, i);
    imshow(reshape(recon_face, 112, 92), []);  
    title(['k = ' num2str(k)]);
end

%25 top eigenfaces
figure;
for i = 1:25
    eigenface = reshape(U(:, i), size(im));
    subplot(5,5,i);
    imagesc(eigenface);
    colormap gray; axis off;
    title(sprintf('#%d', i));
end
sgtitle('Top 25 Eigenfaces (Largest Eigenvalues)');
%}