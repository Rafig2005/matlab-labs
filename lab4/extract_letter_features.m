function letter_features = extract_letter_features(file_name, num_rows)
%%  letter_features = extract_letter_features(file_name, num_rows)
% Features = extract_letter_features(image_file_name, Number_of_symbols_lines)
% example of function use:
% Features = extract_letter_features('test_data.png', 8);
%%
% Read image with written symbols
img = imread(file_name);
figure(12), imshow(img)
%% Perform segmentation of the symbols and write into cell variable 
% RGB image is converted to grayscale
gray_img = rgb2gray(img);
% a threshold value is calculated for binary image conversion
threshold = graythresh(gray_img);
% a grayscale image is converte to binary image
binary_img = im2bw(gray_img,threshold);
% show the resulting image
figure(1), imshow(binary_img)
% search for the contour of each object
edges_img = edge(uint8(binary_img));
% show the resulting image
figure(2),imshow(edges_img)
% fill the contours
se = strel('square',7); % structuring element for filling
dilated_img = imdilate(edges_img, se); 
% show the result
figure(3),imshow(dilated_img)
% fill the holes
filled_img= imfill(dilated_img,'holes');
% show the result
figure(4),imshow(filled_img)
% set labels to binary image objects
[labeled_objects num_objects] = bwlabel(filled_img);
% calculate features for each symbol
object_props = regionprops(labeled_objects);
% find/read the bounding box of the symbol
object_bounds = [object_props.BoundingBox];
% change the sequence of values, describing the bounding box
object_bounds = reshape(object_bounds,[4 num_objects]); % num_objects - number of objects
% reag the mass center coordinate
object_centers = [object_props.Centroid];
% group center coordinate values
object_centers = reshape(object_centers,[2 num_objects]);
object_centers = object_centers';
% set the label/number for each object in the image
object_centers(:,3) = 1:num_objects;
% arrange objects according to the column number
object_centers = sortrows(object_centers,2);
% sort accordign to the number of rows and number of symbols in the row
letters_per_row = num_objects/num_rows;
for k = 1:num_rows
    object_centers((k-1)*letters_per_row+1:k*letters_per_row,:) = ...
        sortrows(object_centers((k-1)*letters_per_row+1:k*letters_per_row,:),3);
end
% cut the symbol from initial image according to the bounding box estimated in binary image
for k = 1:num_objects
    objects{k} = imcrop(binary_img,object_bounds(:,object_centers(k,3)));
end
% show one of the symbol's image
figure(5),
for k = 1:num_objects
   subplot(num_rows,letters_per_row,k), imshow(objects{k})
end
% image segments are cutt off
for k = 1:num_objects % num_objects = 88, if there are 88 letters
    fragment = objects{k};
    % estimate the size of each segment
    [fragment_height, fragment_width] = size(fragment);
    
    % 1. Delete white columns
    % eliminate white spaces
    % calculate the sum of each column
    column_sums = sum(fragment,1);
    % delete the columns where the sum equals the height
    fragment(:,column_sums == fragment_height) = [];
    % recalculate the object size
    [fragment_height, fragment_width] = size(fragment);
    % 2. Delete white rows
    % calculate the sum of each row
    row_sums = sum(fragment,2);
    % delete the rows where the sum equals the width
    fragment(row_sums == fragment_width,:) = [];
    objects{k}=fragment;% write in place of the uncropped one
end
% show the segment
figure(6),
for k = 1:num_objects
   subplot(num_rows,letters_per_row,k), imshow(objects{k})
end
%%
%% Make all segments of the same size 70x50
for k=1:num_objects
    fragment=objects{k};
    fragment_70x50=imresize(fragment,[70,50]);
    % divide each image into 10x10 size segments
    for m=1:7
        for n=1:5
            % calculate an average intensity for each 10x10 segment
            block_column_sums=sum(fragment_70x50((m*10-9:m*10),(n*10-9:n*10)));
            block_ink((m-1)*5+n)=sum(block_column_sums);
        end
    end
    % the maximum possible value in a 10x10 segment is 100
    % perform normalization
    block_ink = ((100-block_ink)/100);
    % transform features into column-vector
    block_ink = block_ink(:);
    % save all fratures into single variable
    letter_features{k} = block_ink;
end