# Arithmetic-and-Logic-Operation-for-Image-Manipulation
Fundamental of Image Processing Assignment 1

This assignment aims to develop a Python-based image manipulation application using OpenCV and NumPy. The application enables users to select multiple Regions of Interest (ROIs) and apply three operations: brightening, darkening and blackening. Users can also specify the intensity levels for brightening and darkening. Through this application, the practical implementation of arithmetic and logic operations in image processing is demonstrated.

We tested the application on the standard 512x512 color Lenna image. Using the mouse, we selected two separate ROIs: one across the hat and eye region, and another across the mouth area. For the brightening and darkening tests, the adjustment level was set to 70. The results can be seen below.

<img width="1250" height="286" alt="image" src="https://github.com/user-attachments/assets/c2bedb4c-d6ec-4e2e-8906-05606e60f3bc" />

The results show the following:

1. ROI Selection (2b): The two selected areas are outlined with green boxes, and the rest of the image is left unchanged.

2. Blacken Operation (2c): In the blackened image, the pixels inside the two ROIs become completely black (value 0) using ‘cv.bitwise_and()’ with an inverted mask. The background pixels keep their original color values.

3. Brighten Operation (2d): Using ‘cv.add()’, the brightness of the two ROIs is increased by 70. Because OpenCV uses saturated addition, values cap at 255 and do not wrap around to black.

4. Darken Operation (2e): Using ‘cv.subtract()’, the brightness of the two ROIs is reduced by 70, clamping at 0 to avoid negative values.

5. Saving Results: All processed images and intermediate masks are saved into the ‘output/’ folder using ‘cv.imwrite()’.
