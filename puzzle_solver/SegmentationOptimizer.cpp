#include "SegmentationOptimizer.hpp"

BboxGridSearchResult findOptimalBboxes(const cv::Mat& edges, int gt_num_pieces)
{
    BboxGridSearchResult optimal_params;
    optimal_params.num_pieces_found = 0;
    optimal_params.dilation_size = 1;

    // Tunable filter constants
    constexpr double AREA_THRESHOLD = 10000.0;
    constexpr double ASPECT_RATIO_MAX = 3.0;
    constexpr double ASPECT_RATIO_MIN = 0.33;
    constexpr double EXTENT_MIN = 0.3;
    constexpr double EXTENT_MAX = 0.9;
    constexpr double NMS_OVERLAP_THRESHOLD = 0.3;
    constexpr double MEDIAN_SIZE_RATIO = 3.0;

    int best_count_error = std::numeric_limits<int>::max();
    double best_score = -std::numeric_limits<double>::max();

    // Perform Grid Search to find ideal dilation size for edge closure.
    for (int dilation_size = 1; dilation_size <= 60; ++dilation_size)
    {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(dilation_size, dilation_size));
        cv::Mat closed_edges;
        cv::dilate(edges, closed_edges, kernel);

        // Extract contours from the closed edge image.
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(closed_edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // ---------------------------------------------------------------
        // STAGE 1: Filter contours by geometric properties
        // ---------------------------------------------------------------
        auto filterByGeometry = [&](const std::vector<std::vector<cv::Point>>& contours) {
            std::vector<cv::Rect> boxes;
            for (const auto& contour : contours)
            {
                cv::Rect bbox = cv::boundingRect(contour);
                double area = cv::contourArea(contour);
                double aspect_ratio = static_cast<double>(bbox.width) / bbox.height;
                double extent = area / (bbox.width * bbox.height);

                if (area < AREA_THRESHOLD ||
                    aspect_ratio > ASPECT_RATIO_MAX ||
                    aspect_ratio < ASPECT_RATIO_MIN ||
                    extent < EXTENT_MIN ||
                    extent > EXTENT_MAX)
                {
                    continue;
                }
                boxes.push_back(bbox);
            }
            return boxes;
        };

        // ---------------------------------------------------------------
        // STAGE 2: Non-Maximum Suppression — remove overlapping boxes
        // ---------------------------------------------------------------
        auto nonMaxSuppression = [&](std::vector<cv::Rect> boxes) {
            if (boxes.empty()) return boxes;

            // Sort by area descending (largest boxes first).
            std::sort(boxes.begin(), boxes.end(), [](const cv::Rect& a, const cv::Rect& b) {
                return (a.width * a.height) > (b.width * b.height);
            });

            std::vector<cv::Rect> kept;
            for (const auto& box : boxes)
            {
                double box_area = box.width * box.height;
                bool keep = true;

                for (const auto& kept_box : kept)
                {
                    cv::Rect intersection = box & kept_box;
                    if (intersection.area() > 0)
                    {
                        double overlap = static_cast<double>(intersection.area()) / box_area;
                        if (overlap > NMS_OVERLAP_THRESHOLD)
                        {
                            keep = false;
                            break;
                        }
                    }
                }

                if (keep) kept.push_back(box);
            }
            return kept;
        };

        // ---------------------------------------------------------------
        // STAGE 3: Remove stragglers — boxes 3x smaller than median area
        // ---------------------------------------------------------------
        auto removeSmallStragglers = [&](const std::vector<cv::Rect>& boxes) {
            if (boxes.empty()) return boxes;

            // 1. Extract all areas and sort them descending (largest first)
            std::vector<double> areas;
            areas.reserve(boxes.size());
            for (const auto& box : boxes) {
                areas.push_back(box.width * box.height);
            }
            std::sort(areas.begin(), areas.end(), std::greater<double>());

            // 2. Take only the top K boxes (where K is our ground truth target)
            // If the algorithm found fewer boxes than expected, we just use what we have.
            int k = std::min(static_cast<int>(areas.size()), gt_num_pieces);
            
            // 3. Find the median area of JUST these top K boxes
            double anchor_area = 0.0;
            if (k > 0) {
                if (k % 2 != 0) {
                    anchor_area = areas[k / 2];
                } else {
                    anchor_area = (areas[(k - 1) / 2] + areas[k / 2]) / 2.0;
                }
            }

            // 4. Set the cutoff. Anything smaller than 1/3rd of the true median piece size is dust.
            double minimum_allowed_area = anchor_area / 3.0;

            // 5. Filter the final list
            std::vector<cv::Rect> filtered;
            for (const auto& box : boxes) {
                if ((box.width * box.height) >= minimum_allowed_area) {
                    filtered.push_back(box);
                }
            }
            return filtered;
        };

        // ---------------------------------------------------------------
        // Execute the full filtering pipeline
        // ---------------------------------------------------------------
        std::vector<cv::Rect> candidate_boxes = filterByGeometry(contours);
        std::vector<cv::Rect> final_boxes = nonMaxSuppression(std::move(candidate_boxes));
        std::vector<cv::Rect> puzzle_pieces = removeSmallStragglers(final_boxes);

        // ---------------------------------------------------------------
        // STAGE 4: Score this iteration — Balance Count with Geometry
        // ---------------------------------------------------------------
        int num_pieces = static_cast<int>(puzzle_pieces.size());
        if (num_pieces > 0)
        {
            // 1. Calculate the average extent of the final surviving boxes
            double total_extent = 0.0;
            for (const auto& box : puzzle_pieces) {
                // Safety net: Clamp the box so it doesn't exceed image bounds
                cv::Rect safe_box = box & cv::Rect(0, 0, closed_edges.cols, closed_edges.rows);
                
                // Count how much of the dilated shape fills this final bounding box
                double pixel_area = cv::countNonZero(closed_edges(safe_box));
                double extent = pixel_area / safe_box.area();
                total_extent += extent;
            }
            double average_extent = total_extent / num_pieces;

            // 2. The Custom Fitness Formula
            // We apply a massive penalty (-10.0) for every missing/extra piece.
            // We use the geometric quality (average_extent) as the ultimate tie-breaker.
            int count_error = std::abs(gt_num_pieces - num_pieces);
            double current_score = -(count_error * 10.0) + average_extent;

            // 3. STRICTLY greater than ensures we only overwrite if the geometry actually improved
            if (current_score > best_score)
            {
                std::cout << "Dilation: " << dilation_size 
                          << " | Count: " << num_pieces 
                          << " | Score: " << current_score << "\n";

                optimal_params.num_pieces_found = num_pieces;
                optimal_params.dilation_size = dilation_size;
                optimal_params.bboxes = std::move(puzzle_pieces);
                best_score = current_score;
            }
        }
    }

    return optimal_params;
}