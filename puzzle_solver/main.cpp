#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "SegmentationOptimizer.hpp"

int main()
{
    // 1. Open and read the images
    int num_pieces = 18; // 5 and 18
    std::string puzzlePieceImgPath = "images/pieces2.tiff";
    std::string finalPuzzleImgPath = "images/composite.tiff";

    cv::Mat puzzlePieceImg = cv::imread(puzzlePieceImgPath);
    cv::Mat finalPuzzleImg = cv::imread(finalPuzzleImgPath);

    if (puzzlePieceImg.empty() || finalPuzzleImg.empty()) {
        std::cerr << "Could not load image: " <<  std::endl;
        return -1;
    }



    // 2. Convert to grayscale first
    cv::Mat puzzlePieceGray;
    cv::cvtColor(puzzlePieceImg, puzzlePieceGray, cv::COLOR_BGR2GRAY);




    // 3. Apply a gaussian blur filter to remove small specs in input image.
    int gaussian_blur_pixel_size = 7;
    cv::Mat blurredImage;
    cv::GaussianBlur(puzzlePieceGray, blurredImage, cv::Size(gaussian_blur_pixel_size, gaussian_blur_pixel_size), 0);


    // Canny Edge Detection
    cv::Mat edges;
    double lower_thresh = 50;
    double upper_thresh = 150; // A 1:3 ratio is standard practice
    cv::Canny(blurredImage, edges, lower_thresh, upper_thresh);

    
    // 5. Tune the optimal parameters to give you the best bounding boxes around the input pieces. 
    BboxGridSearchResult optimal_results = findOptimalBboxes(edges, num_pieces);

    std::cout << optimal_results.num_pieces_found;

    // copy the original color img.
    cv::Mat puzzlePieceImgCopy = puzzlePieceImg.clone();

    // FINAL: draw the bounding boxes.
    for (const auto& box : optimal_results.bboxes)
    {
        cv::rectangle(puzzlePieceImgCopy, box, cv::Scalar(0, 0, 0), 5);
    }
    cv::imshow("Bounding Boxes", puzzlePieceImgCopy);
    cv::waitKey(0);

    return 0;
}


// Future improvements.
// normalize the image resolution so it is always teh same. resize every single incoming image to a standardized working width (e.g., exactly 1024 pixels wide) while maintaining the aspect ratio.
// Background subtraction: take a picture of the floor before placing the pieces, take one after you place the pieces. Subtract the 2 images. You need to keep the camera in the exact same spot
// switch to edge detection --> bboxes instead of simple thresholding
 


// STORY:
// Attempt 1: simple threshold --> adaptive threshold, Heavy post processing
// Attempt 2: canny edge detector helped make cleaner contours. pixel dilation was an important step. (helps with image surface brightsness/shadows. gradient is a better option)


// Problems faced
// 1: Heavy shadows: simple threshold wouldn't work and neither did adaptive thresholding. 
//      Solution: move to edge detection.
// 2: Manual parameter setting for object detection. Setting might work for one image, but fail for another
//      Solution: grid search for optimal param values (e.g. dialation)
// 3. Too many small bounding boxes
//      Solution: overlapping removal logic, non-max suppression, outlier detection
// 4. Bounding boxes containing multiple objects
//      Solution: see how many fewer objects we missed in detection. ID the boxes that are larger, see if you could split. 


// Out of Scope Alternatives:
// Train a model to perform object detection on your puzzle pieces. Would be good for non-traditional puzzles. 