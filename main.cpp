#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath> // For std::abs and std::acos

// Helper function to calculate the cosine of the angle between three points
double angle(const cv::Point& pt1, const cv::Point& pt2, const cv::Point& pt0) {
    double dx1 = pt1.x - pt0.x;
    double dy1 = pt1.y - pt0.y;
    double dx2 = pt2.x - pt0.x;
    double dy2 = pt2.y - pt0.y;
    return (dx1 * dx2 + dy1 * dy2) / sqrt((dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2) + 1e-10);
}

void drawAxis(cv::Mat& image, const cv::Point2f& center, cv::Point2f direction, float length, const cv::Scalar& color, int thickness = 2) {
    float dirNorm = std::sqrt(direction.x * direction.x + direction.y * direction.y);
    if (dirNorm < 1e-5f || length <= 0) {
        return;
    }

    direction.x /= dirNorm;
    direction.y /= dirNorm;
    cv::Point2f offset = direction * (length / 2.0f);
    cv::Point2f start = center - offset;
    cv::Point2f end = center + offset;
    cv::line(image, start, end, color, thickness, cv::LINE_AA);
}

void drawSymmetryAxes(const std::vector<cv::Point>& contour, cv::Mat& image, const std::string& shapeName, double contourArea) {
    cv::Moments moments = cv::moments(contour);
    if (std::abs(moments.m00) < 1e-5) {
        return;
    }

    cv::Point2f center(static_cast<float>(moments.m10 / moments.m00), static_cast<float>(moments.m01 / moments.m00));
    cv::Scalar axisColor(255, 255, 255); // White axes for visibility

    if (shapeName == "Circle") {
        float radius = static_cast<float>(std::sqrt(contourArea / CV_PI));
        drawAxis(image, center, cv::Point2f(0.0f, 1.0f), radius * 2.0f, axisColor);
        return;
    }

    if (shapeName == "Square" || shapeName == "Rectangle" || shapeName == "Hexagon" || shapeName == "Octagon") {
        cv::RotatedRect rect = cv::minAreaRect(contour);
        cv::Point2f vertices[4];
        rect.points(vertices);

        cv::Point2f axis1 = vertices[1] - vertices[0];
        cv::Point2f axis2 = vertices[2] - vertices[1];

        float length1 = std::max(rect.size.width, rect.size.height);
        float length2 = std::min(rect.size.width, rect.size.height);

        drawAxis(image, rect.center, axis1, length1, axisColor);
        drawAxis(image, rect.center, axis2, length2, axisColor);
        return;
    }
}

// Function to analyze and identify the shape based on the contour
void identifyShape(const std::vector<cv::Point>& contour, cv::Mat& image) {
    // --- New Logic: Check for circle FIRST ---
    double area = cv::contourArea(contour);
    double perimeter = cv::arcLength(contour, true);
    double circularity = 0;
    if (perimeter > 0) {
        circularity = 4 * CV_PI * area / (perimeter * perimeter);
    }

    std::string shapeName = "Unknown";
    cv::Scalar color(0, 255, 0); // Default color GREEN
    int vertices = 0; // Initialize vertices

    if (circularity > 0.85) {
        shapeName = "Circle";
        color = cv::Scalar(0, 165, 255); // Orange
        // For circles, we don't rely on vertex count for the label, but we can still get it for the console output.
        std::vector<cv::Point> approx;
        cv::approxPolyDP(contour, approx, 0.02 * cv::arcLength(contour, true), true);
        vertices = approx.size();
    } else {
        // --- Existing Polygon Logic ---
        // 1. Approximate the contour to a polygon
        double peri = cv::arcLength(contour, true);
        // Approximate the shape with fewer vertices. 0.02*peri is a more sensitive epsilon.
        std::vector<cv::Point> approx;
        cv::approxPolyDP(contour, approx, 0.02 * peri, true);

        // 2. Analyze the number of vertices (corners)
        vertices = approx.size();

        if (vertices == 3) {
            shapeName = "Triangle";
            color = cv::Scalar(0, 0, 255); // Red
        } else if (vertices == 4) {


            // Check if all angles are approximately 90 degrees.
            std::vector<double> cos_angles;
            for (int i = 0; i < 4; ++i) {
                cos_angles.push_back(angle(approx[i], approx[(i + 2) % 4], approx[(i + 1) % 4]));
            }

            bool has_right_angles = true;
            for (double cos_val : cos_angles) {
                if (std::abs(cos_val) > 0.1) { // Allow some tolerance
                    has_right_angles = false;
                    break;
                }
            }

            if (has_right_angles) {
                // --- NEW: Check side lengths to differentiate Square and Rectangle ---
                // Calculate the squared lengths of two adjacent sides
                double side1_sq = cv::norm(approx[0] - approx[1]) * cv::norm(approx[0] - approx[1]);
                double side2_sq = cv::norm(approx[1] - approx[2]) * cv::norm(approx[1] - approx[2]);

                // Calculate the ratio of the side lengths
                double aspect_ratio = std::sqrt(side1_sq) / std::sqrt(side2_sq);
                if (aspect_ratio < 1.0) aspect_ratio = 1.0 / aspect_ratio; // Ensure ratio is >= 1

                // If the sides are nearly equal (ratio close to 1), it's a square.
                if (aspect_ratio < 1.1) {
                    shapeName = "Square";
                    color = cv::Scalar(255, 255, 0); // Cyan
                } else {
                    shapeName = "Rectangle";
                    color = cv::Scalar(255, 0, 0); // Blue
                }
            } else {
                // If angles are not 90 degrees, it could be a rhombus or other quadrilateral.
                // For now, we'll label it generically.
                shapeName = "Quadrilateral";
                color = cv::Scalar(255, 0, 0); // Blue
            }
        } else if (vertices == 5) {
            shapeName = "Pentagon";
            color = cv::Scalar(0, 255, 255); // Yellow
        } else if (vertices == 6) {
            shapeName = "Hexagon";
            color = cv::Scalar(255, 0, 255); // Magenta
        } else if (vertices == 8) {
            shapeName = "Octagon";
            color = cv::Scalar(128, 0, 128); // Purple
        }
    }

    // 3. Draw the contour and label the shape
    cv::drawContours(image, std::vector<std::vector<cv::Point>>{contour}, 0, color, 2);

    // Get the center of the shape to place the text label
    cv::Moments M = cv::moments(contour);
    if (M.m00 != 0) {
        int cX = (int)(M.m10 / M.m00);
        int cY = (int)(M.m01 / M.m00);
        cv::putText(image, shapeName, cv::Point(cX - 50, cY), cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
        drawSymmetryAxes(contour, image, shapeName, area);
    }

    std::cout << "Identified: " << shapeName << " with " << vertices << " vertices." << std::endl;
    std::cout << "Running the newest version" << std::endl;
}


int main() {
    // --- Configuration ---
    // Now you can use a relative path because the working directory is set correctly
    std::string image_path = "shapes.png";
    // ---------------------

    // 1. Read the image
    cv::Mat image = cv::imread(image_path);
    // ... existing code
    if (image.empty()) {
        std::cerr << "Error: Could not open or find the image at " << image_path << std::endl;
        return -1;
    }

    // --- SOLUTION: Add a border to the image to prevent shapes from touching the edge ---
    int border_size = 10;
    cv::Mat borderedImage;
    // Change the border to white so it's treated as background after inverted thresholding
    cv::copyMakeBorder(image, borderedImage, border_size, border_size, border_size, border_size, cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
    // ------------------------------------------------------------------------------------

    // Create a copy to draw on (from the bordered image)
    cv::Mat outputImage = borderedImage.clone();

    // 2. Preprocessing: Convert to grayscale (use the bordered image)
    cv::Mat gray;
    cv::cvtColor(borderedImage, gray, cv::COLOR_BGR2GRAY);

    // 3. Preprocessing: Blur to smooth the image and reduce noise
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

    // 4. Preprocessing: Use Canny Edge Detection for more robust edge finding
    cv::Mat canny;
    cv::Canny(blurred, canny, 50, 150); // Thresholds can be tuned

    // 5. Preprocessing: Dilate the edges to close gaps and form solid outlines
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::dilate(canny, canny, kernel);


    // --- DEBUG: Display intermediate images ---
    cv::imshow("Blurred Image", blurred);
    cv::imshow("Canny Edges", canny);
    // -----------------------------------------

    // 6. Find Contours
    std::vector<std::vector<cv::Point>> contours;
    // --- HIERARCHY: To find nested contours ---
    std::vector<cv::Vec4i> hierarchy;
    // Change the mode to RETR_TREE to find all contours, including nested ones.
    cv::findContours(canny, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    std::cout << "Found " << contours.size() << " contours." << std::endl;

    // 7. Process and identify each contour
    for (const auto& contour : contours) {
        // Filter out small contours (noise)
        if (cv::contourArea(contour) > 1000) {
            identifyShape(contour, outputImage);
        }
    }

    // 8. Display the result
    cv::imshow("Original Image", image);
    cv::imshow("Shape Identification Result", outputImage);

    // Wait for a key press
    cv::waitKey(0);

    return 0;
}