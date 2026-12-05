%Lab 1 SC4061
%Name:LAKSHITA SWETA D/O KATHIRESAN
%MATRIC NUMBER: U2423611L
%Run the program in a directory where mrt-train.jpg,book.jpg,lib-gn.jpg,lib-sp.jpg,pck-int.jpg,primate-caged.jpg are stored.


% %read in an image
% Pc = imread('mrt-train.jpg');
% P = rgb2gray(Pc);
% imshow(Pc);
% imagesc(Pc);
% imagesc(P);

%2.1 Part a and b
%2.1 Contrast Stretching Part a.
Pc = imread('mrt-train.jpg');
whos Pc
figure;
imshow(Pc);
title('Original Image in RGB');


%2.1 part b
P = rgb2gray(Pc);
whos P
figure;
imshow(P);
title('grayscale Image');

%2.1 Part c
min_intensity = min(P(:));
max_intensity = max(P(:));
fprintf('Minimum Intensity: %d\n',min_intensity);
fprintf('Maximum Intensity = %d\n',max_intensity);

%2.1 Part d and e
P_double = double(P);                         %convert gray to double for computation
min_intensity_double = double(min_intensity); %convert min intensity to double
max_intensity_double = double(max_intensity); %convert max intensity to double
P_stretched = (P_double - min_intensity_double)*(255/(max_intensity_double - min_intensity_double)); %applying contrast stretching
P2 = uint8(P_stretched);  %converting result again to uint8 format
%confirming that min and max intensities are 0 and 255 now.
min_new = min(P2(:));     
max_new = max(P2(:));
fprintf('new minimum intensity: %d\n',min_new);
fprintf('new maximum intensity: %d\n',max_new);
%displaying contrast stretching image after stretched.
figure;     
imshow(P2);
title('Grayscale Image (After Contrast Stretching)');

%2.2 Histogram Equalization
%part a
%10 bins
figure;
imhist(P, 10);
title('Histogram of Grayscale Image (10 bins)');
figure;
imhist(P, 256);      %256 bins part a
title('Histogram of Grayscale Image (256 bins)');
%part b
%histogram equalization by histeq
P3 = histeq(P,255);
%display P3 with 10 bins using imhist
figure;
imhist(P3,10); 
title('Histogram of Equalized Image(10bins)');
%display P3 with 256 bins using imhist
figure;
imhist(P3,256); 
title('Histogram of Equalized Image(256 bins)');
%display equalized grayscale Images.
figure;
imshow(P3);
title('Equalized grayscale Image');
%part c
P4 = histeq(P3,255);
figure;
imhist(P4,256);
title('Histogram of re-eqalized image of 256 bins');
figure;
imshow(P4);
title('Histogram of Re-equalized grayscale Image');
%check if equalized and Re-equalized Images are exactly the same
equal = isequal(P3,P4);
if equal
    disp('P3 and P4 are exactly the same');
else
    disp('P3 and P4 are different');
end
%subtract P3 and P4 for difference
difference = abs(double(P3) - double(P4));
figure;     %display difference
imshow(difference,[]);
title('Difference between P3 and P4');

%check when histogram equalization will converge.
%start from initial equal image 'P'.
P_current = P;
%set max iteration to avoid infinite loops
max_iterations = 100; % Set maximum iterations
iterations = 0; % Initialize iteration counter

%while loop to repeatedly equalize image until converge.
while iterations < max_iterations
    P_next = histeq(P_current,255); %re-equalize current image

    %if images are equal
    if isequal(P_current,P_next)
        disp(['converged after ' num2str(iterations)' iterations.']);
        break;
    end
    
    %update for next iteration
    P_current = P_next; % Update current image for next iteration
    iterations = iterations + 1; % Increment iteration counter

    %if loop reach max iteration
    if iterations == max_iterations
        disp('Reached the maximum number of iterations without converging.');
    end
end

%if converged then display number of iterations
if iterations < max_iterations
    disp(['Image equalization converged after ' num2str(iterations)' iterations.']);
else
    disp('Image equalization did not converge within max iterations.');
end

%2.3 Linear Spatial Filtering
%part a
%sigma = 1.0 with Gaussian filter
sigma = 1.0;
h1=fspecial('gaussian',[5 5],sigma);
h1 = h1 / sum(h1(:));
%sigma = 2.0
sigma1 = 2.0;
h2 = fspecial('gaussian',[5 5],sigma1);
h2 = h2/ sum(h2(:));
% display filters as 3D graph using mesh
figure;
mesh(h1);
title('Gaussian Filter with sigma = 1,0');
figure;
mesh(h2);
title('Gaussian Filter with sigma = 2.0');

% part b Download the image ‘lib-gn.jpg’ from NTULearn and view it. 
% Notice that this image has additive Gaussian noise. 
noisy_image_gaussian = imread('lib-gn.jpg');
%display noisy image
figure;
imshow(noisy_image_gaussian);
title('Image with Additive Gaussuan Noise');

%part c Filter the image using the linear filters that you have created
%above using the conv2 function, and display the resultant images. 
filtered_image_1 = conv2(double(noisy_image_gaussian),h1, 'same');
filtered_image_2 = conv2(double(noisy_image_gaussian), h2, "same");

%convert filtered image back to uint8(filtered_image_1);
filtered_image_1 = uint8(filtered_image_1);
filtered_image_2 = uint8(filtered_image_2);
%display filtered images
figure;
imshow(filtered_image_1);
title('Filtered image with Gaussian Filter (Sigma = 1.0)');
figure;
imshow(filtered_image_2);
title('Filtered image with Gaussian Filter (Sigma = 2.0)');

%part d Download the image ‘lib-sp.jpg’ from NTULearn and view it. 
% Notice that this image has additive speckle noise
noisy_image_speckle = imread('lib-sp.jpg');
% Display the image with additive speckle noise
figure;
imshow(noisy_image_speckle);
title('Image with speckle noise');

%part e --> Repeat step (c) above. Are the filters better at handling Gaussian 
% noise or speckle noise? conv function
filtered_image_speckle_1 = conv2(double(noisy_image_speckle),h1,'same');
filtered_image_speckle_2 = conv2(double(noisy_image_speckle),h2,'same');

%convert filtered image back to uint8
filtered_image_speckle_1 = uint8(filtered_image_speckle_1);
filtered_image_speckle_2 = uint8(filtered_image_speckle_2);
% Display filtered speckle-noise images
figure;
imshow(filtered_image_speckle_1);
title('Speckle Noise Filtered with Gaussian Filter (\sigma = 1.0)');
figure;
imshow(filtered_image_speckle_2);
title('Speckle noise filtered with Gaussian Filter(\sigma = 2.0)');

%2.4 Median Filtering
%part a
% answer: no need to define a new filter

%part b Display noisy image gaussian
noisy_image_gaussian = imread('lib-gn.jpg');
figure;
imshow(noisy_image_gaussian);
title('image with additive gaussian noise');

%part c different neighborhood sizes apply median filtering to noisy image
median_filtered_3x3_gaussian = medfilt2(noisy_image_gaussian,[3 3]);
%5x5
median_filtered_5x5_gaussian = medfilt2(noisy_image_gaussian, [5 5]);
%display images
figure;
imshow(median_filtered_5x5_gaussian);
title('Median filtered gaussian(3x3 neigbourhood)');
figure;
imshow(median_filtered_3x3_gaussian);
title('Median filtered gaussian(5x5 neigbourhood)');

%part d Display noisy image speckle
noisy_image_speckle = imread('lib-sp.jpg');

figure;
imshow(noisy_image_speckle);
title('Image with additive speckle noise');

%part e apply median filtering to speckle noisy image
median_filtered_3x3_speckle = medfilt2(noisy_image_speckle, [3 3]);
median_filtered_5x5_speckle = medfilt2(noisy_image_speckle, [5 5]);
% Display median-filtered speckle-noise images
figure;
imshow(median_filtered_3x3_speckle);
title('Speckle Noise Median Filtered (3x3)');
figure;
imshow(median_filtered_5x5_speckle);
title('Speckle Noise Median Filtered (5x5)');

%2.5 Suppressing Noise Interference patterns
% part a display image with interference patterns
interference_image = imread('pck-int.jpg');
figure;
imshow(interference_image);
title('Original image with interference patterns');

%part b compute fourier transform and power spectrum
%compute 2D fourier transform of the image
F = fft2(double(interference_image));
%compute power spectrum
S = abs(F).^2;
%shift zero frequency component to center and display power spectrum
figure;
imagesc(fftshift(S.^0.1));
colormap('default');
title('power Spectrum of interence image(with fft shift)');

%part c Re display power spectrum without fftshift and measure peaks
%display power spectrum without fftshift
figure;
imagesc(S.^0.1);
colormap('default');
title('Power spectrum of Interference Image (without fft shift)');
%axis image;
%drawnow;
%use ginput to measure coordinates of peaks manually
disp('Use ginput to select the frequency peaks (2 peaks should be selected)');
[peak_x , peak_y] = ginput(2);
%display coordinates
fprintf('Selected peak coordinates: (%.1f, %.1f) and (%.1f, %.1f)\n', ...
    peak_x(1), peak_y(1), peak_x(2), peak_y(2));

%part d set [5 5]to zero in fourier transform F
neighborhood_size = 2;
F_filtered = F;

for i = 1:length(peak_x)
    x = round(peak_x(i));
    y = round(peak_y(i));
    F_filtered(y-neighborhood_size:y+neighborhood_size,x-neighborhood_size:x+neighborhood_size) = 0;
end

S_filtered = abs(F_filtered).^2;
figure;
imagesc(fftshift(S_filtered.^0.1));
colormap('default');
title('Filtered Power Spectrum after removal of peak');

%part e Compute the inverse Fourier transform and display the resultant image
filtered_image = ifft2(F_filtered);
filtered_image = real(filtered_image);
filtered_image = uint8(filtered_image);
figure;
imshow(filtered_image);
title('Filtered Image After removing Interference');

%part f filter the primate-caged.jpg image to attempt removing cage

% loading image
primate_image = imread('primate-caged.jpg');
%check if image is RGB, convert to grayscale if needed
if size(primate_image,3) == 3
    primate_image = rgb2gray(primate_image);
end
%Display original primate image
figure;
imshow(primate_image);
title('Original Primate Caged Image');

% 2D fourier transform of grayscale image
F_primate = fft2(double(primate_image));
%power spectrum of primate_image
S_primate = abs(F_primate).^2;
%apply log scaling to power spectrum for better visibility
S_primate_log = log(1+S_primate);
%display  power spectrum using log scaling
imagesc(fftshift(S_primate_log));
colormap('default');
title('Logarithmic Power Spectrum of Primate Image (with fftshift)');
colorbar;
hold on;

%Initialize arrays to store selected points and window sizes
selected_points = [];
neighborhood_size = 2;

%Loop until user presses enter
disp('Click on points to zero out. Press Enter when done.');
while true
    [x, y, button] = ginput(1);
    if isempty(button)
        break;
    end
    selected_points = [selected_points; x,y];
    %plot selected points(cross) on power spectrum
    plot(x,y,'rx','MarkerSize',10,'LineWidth',2);

    %draw rectangle around selected points to indicate window
    rectangle('Position', [x - neighborhood_size, y - neighborhood_size, ...
        2 * neighborhood_size + 1, 2 * neighborhood_size + 1], ...
        'EdgeColor','g','LineWidth',1.5);
    %update plot immediately
    drawnow;

end

%Initialize filtered Fourier transformation
F_primate_filtered = fftshift(F_primate);
[rows,cols] = size(F_primate_filtered);

%zero out a 5x5 neighborhood around each selected points
for i = 1:size(selected_points,1)
    x = round(selected_points(i,1));
    y = round(selected_points(i,2));
    xRange = max(neighborhood_size +1, min(cols - neighborhood_size,x));
    yRange = max(neighborhood_size + 1, min(rows - neighborhood_size, y));
    F_primate_filtered(yRange - neighborhood_size:yRange + neighborhood_size, ...
        xRange - neighborhood_size:xRange + neighborhood_size) = 0;
end
%visualize modified power spectrum after zeroing out selected areas
S_primate_filtered = abs(F_primate_filtered).^2;
S_primate_filtered_log = log(1 + S_primate_filtered);
imagesc(S_primate_filtered_log);
colormap('default');
colorbar;

primate_filtered_image = ifft2(ifftshift(F_primate_filtered));
primate_filtered_image = real(primate_filtered_image);
primate_filtered_image = uint8(mat2gray(primate_filtered_image) * 255);

figure;
imshow(primate_filtered_image);
title('Primate Image After Removing Cage Interference');

%2.6 Undoing Perspective Image (after removing multiple selected areas)');
%part a displaying book
P = imread('book.jpg');
figure;
imshow(P);
title("Original Slanted Book Image");
%part b Use ginput to manually select the four corners of the book
disp('Select the four book corners.');
[X, Y] = ginput(4); % for the four corners
%define desired coordinates for the corners of an A4 sheet paper(210 mm x 297mm)
%x an Y represent corners of book in original image
%x an Y represent corners of book in corrected (frontal)image
x = [0,210,210,0]; %x -coordinates of the desired output
y = [0,0,297,297]; % y-coordinates of the desired output

%Part c  set up matrices to estimate projective transformation
A = [];
v = [];

for i = 1:4
    A = [A; X(i), Y(i), 1, 0, 0, 0, -x(i) * X(i), -x(i) * Y(i)];
    A = [A; 0, 0, 0, X(i), Y(i), 1, -y(i) * X(i), -y(i) * Y(i)];
    v = [v; x(i); y(i)];
end

%solve for the transformation parameters (u)
u = A \ v;

%convert solution vector into 3x3 projective transformation matrix U
U = reshape([u;1],3,3)';
%Verify transformation by transforming original coordinates
w = U*[X';Y'; ones(1,4)];
w = w./(ones(3,1)*w(3,:)); %normalize to get transformed points
disp('Transformed coordinates:');
disp(w);

%part d Apply projective transformation to warp image
T= maketform('projective',U'); %create projective transformation
P2 = imtransform(P,T,'XData',[0 210],'YData', [0 297]); %wrap the image
%part e display image
figure;
imshow(P2);
title('Wraped Image(Frontal View of the book)');
%Part f Pre-defining color selection and matching in warped image
P2_hsv = rgb2hsv(P2);
%define updated target color HSV range for reddish,pink and orange hues
hue_min = 0/360; %start from 0 degrees(red)
hue_max = 25 / 360;
sat_min = 30 / 100;
sat_max = 100 / 100;
val_min = 60 / 100;
val_max = 100 / 100;
% Create a mask for reddish, pink, and orange regions
color_mask = P2_hsv(:,:,1) >= hue_min & P2_hsv(:,:,1) <= hue_max & ...
             P2_hsv(:,:,2) >= sat_min & P2_hsv(:,:,2) <= sat_max & ...
             P2_hsv(:,:,3) >= val_min & P2_hsv(:,:,3) <= val_max;
%morphological operations to clean up mask(remove noise and close gaps)
color_mask_cleaned = imclose(color_mask,strel('rectangle', [10,10]));
color_mask_cleaned = imopen(color_mask_cleaned,strel('rectangle',[5,5]));
%Label connected components in mask
connected_components = bwconncomp(color_mask_cleaned);
% Measure properties of connected components like areas and bounding box
region_stats = regionprops(connected_components,'BoundingBox','Area');
%check if any regions are found
if ~isempty(region_stats)
    % Find the largest component, assuming it corresponds to the target area
    [~, largest_index] = max([region_stats.Area]);
    bounding_box = region_stats(largest_index).BoundingBox;
    %Display original warped image
    imshow(P2);
    hold on
    title('Warped Image with detected color region');

    % draw rectangle around largest detected color region;
    rectangle('Position', bounding_box, 'EdgeColor', 'g','LineWidth',2);
    red_channel  = ones(size(P2, 1),size(P2,2));
    green_channel = zeros(size(P2,1),size(P2,2));
    blue_channel = ones(size(P2,1), size(P2,2));
    %combine channels into final colored mask(purple mask)
    colored_mask = cat(3, red_channel,green_channel,blue_channel);
    %apply mask to detect region with transparency
    h_mask = imshow(colored_mask);
    set(h_mask,'AlphaData',0.3*color_mask_cleaned);
    hold off;
else
    disp('No matching color regions were detected.');
end

% 2.7 Code 2 Perceptrons
% algorithm 1 and 2

X=[-1 -1 1; -1 1 -1; 1 -1 -1; 1 1 1]; % INPUT DATA(4 SAMPLES,3 FEATURES INCLUDING BIAS)
Y = [-1;-1;1;1]; %DESIRED CLASS LABELS

%DYNAMIC LIMITS FOR PLOTS
X_MIN = min(X(:,1)) -1;           %add margin to the minimum x value
X_MAX = max(X(:,1)) + 1;          %add margin to the maximum x value
Y_MIN = min(X(:,2)) - 1;          %add margin to the minimum y value
Y_MAX = max(X(:,2)) + 1;          %add margin to the minimum y value
%initialization (classical)
W1 = rand(3,1);                   %initialize weights randomly to avoid zero initialization
alpha_1 = 0.5;                    %Learning rate
max_iter_1 = 1000;                %Maximum number of iterations
misclassifications = zeros(max_iter_1,1);   % to store number of misclassifications at each interval

% PART A Perceptron on algorithm 1(classical  training)
for iter_1 = 1:max_iter_1
    misclassified = 0;      %count number of misclassified samples
    for k = 1:size(X,1)
        if Y(k) * (W1'*X(k,:)') <= 0
            W1 = W1 + alpha_1*Y(k)*X(k, :)';   %updates rule for misclassified samples
            misclassified = misclassified + 1;
        end
    end
    misclassifications(iter_1) = misclassified;  %tract the number of misclassified samples
    if misclassified == 0
        break;     %stop if all samples are classified correctly
    end
end

disp('Final weights for Perceptron Algorithm 1:');  %display final weights for perceptron algorithm 1
disp(W1);

%plotting number of misclassifications over iterations (+3 iterations after
%converge)
max_iter_plot_1 = min(iter_1 +3, max_iter_1);  %ensure not to exceed array size
figure;

plot(1:max_iter_plot_1, misclassifications( 1:max_iter_plot_1), 'LineWidth',2);
xlabel('Iterations');
ylabel('Number of Misclassifications');
title('Perceptron Algorithm 1');
hold on;   %hold
xline(iter_1,'--r','LineWidth',2); %vertical line at convergence iterations
legend('Misclassifications','Convergence Point');
hold off;
figure;
hold on;
%Plot the data points for both classes
scatter(X(Y == 1, 1),X(Y ==  1,2),'r','filled');       %class 1
scatter(X(Y == -1, 1), X(Y == -1, 2), 'b', 'filled');  %class -1
%calculate and plot decision boundary only of W(2) is non-zero)
X_vals = linspace(X_MIN, X_MAX, 100);  %generate x values for boundary
if W1(2) ~= 0
    Y_vals = -(W1(1)*X_vals + W1(3))/W1(2); %decision boundary equation
    plot(X_vals, Y_vals, 'k-', 'LineWidth', 2);  %decision boundary
    title('Algorithm 1:Decision boundary 1');
else
disp('No valid decision boundary.Weights may need more training.');
end

%formatting plot
xlabel('X1');  %x axis label
ylabel('X2');  %7 axis label
legend('Class 1','Class -1','Decision Boundary');
xlim([X_MIN X_MAX]);   %set dynamic x-axis limits
ylim([Y_MIN Y_MAX]);   %set dynamic y-axis limits
hold off;

% PART B Perceptron on algorithm 2
W2 = rand(3,1);        %initialize weight random
alpha_2 = 0.01;        %Learning rate
max_iter_2 = 1000;      %max iterations
errors =  zeros(max_iter_2,1);    %store error 

for iter_2 = 1:max_iter_2
    total_error = 0;
    for k =1:size(X,1)
        %output and error
        r = Y(k);        %desired output
        output = W2'* X(k,:)';  %output that is predicted
        error = r-output;%error
        total_error = total_error + 0.5 * error^2;   %add squared error
        W2 = W2 + alpha_2 * error * X(k,:)';
    end
    errors(iter_2) = total_error;
    if total_error < 1e-6      %stop if error is small enough
        break;
    end
end
%display
disp('Final weights for Perceptron Algorithm 2:');
disp(W2);

max_iter_plot2 = min(iter2 + 3, max_iter2);  % Ensure we don't exceed the array size
figure;
plot(1:max_iter_plot_2, errors(1:max_iter_plot_2), 'LineWidth', 2);
xlabel('Iteration');
ylabel('Error');
title('Perceptron Algorithm 2 Error');
grid on;
hold on;

xline(iter_2,'--r','LineWidth',2);   %vertical line
legend('Error','Convergence Point');
hold off;

% Plot the decision boundary learned by Algorithm 2
figure;
scatter(X(Y == 1, 1), X(Y == 1, 2), 'r', 'filled'); %class 1
hold on;
scatter(X(Y == -1, 1), X(Y == -1, 2), 'b', 'filled'); %class -1
%plot decision boundary
x_vals = linspace(X_MIN, X_MAX, 100);   %Generate x values for the boundary
if W2(2) ~= 0
    Y_vals = -(W2(1) * X_vals + W2(3)) / W2(2);
    plot(X_vals, Y_vals, 'k-', 'LineWidth', 2);
    title('Perceptron Algorithm 2: Decision Boundary');
else
    disp('No valid decision boundary. Weights may need more training.');
end

%formatting plot
xlabel('X1');
ylabel('X2');
title('Perceptron Algorithm 2 Decision Boundary');
xlim([X_MIN X_MAX]);
ylim([Y_MIN Y_MAX]);
legend('Class 1', 'Class -1', 'Decision Boundary');
hold off;


%LECTURE EXAMPLES
%x = [3 3 1; 1 1 1];     %Lecture slides input data
%y = [1; -1];             %Lecture slides input data classes c1= 1, c2=-1


%algorithm 1 parameters
%w1 = [0; 0; 0];  %weights from the lecture slides
%alpha_1 = 1;    %Learning rate from the lecture slides

%algorithm 2 parameters
%w2 = [0; 0; 0];  %weights from the lecture slides
%alpha_2 = 0.1;    %Learning rate from the lecture slides