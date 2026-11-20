"""
SECV 3213 FUNDAMENTAL OF IMAGE PROCESSING - ASSIGNMENT 1

Group Members:
 - Member 1: DASHITA A/P GAUTHAMAN
 - Member 2: KOR YEE HENG

"""

import os
import cv2 as cv
import numpy as np


# ==============================================================================
# MEMBER 1 — Image processing operations
# ==============================================================================

def brighten(image, level, mask=None):
    # Brighten an image using addition
    level = int(level)
    if not 0 <= level <= 255:
        raise ValueError("Level must be between 0 and 255")

    # Add scalar across image channels
    scalar = (level, level, level) if len(image.shape) == 3 else level
    brightened = cv.add(image, scalar)

    if mask is None:
        return brightened

    # Blend brightened ROI with original background using mask
    if len(image.shape) == 3:
        mask_3d = mask[:, :, None] == 255
        return np.where(mask_3d, brightened, image)
    return np.where(mask == 255, brightened, image)


def darken(image, level, mask=None):
    level = int(level)
    if not 0 <= level <= 255:
        raise ValueError("Level must be between 0 and 255")

    # Subtract scalar across image channels
    scalar = (level, level, level) if len(image.shape) == 3 else level
    darkened = cv.subtract(image, scalar)

    if mask is None:
        return darkened

    # Blend darkened ROI with original background using mask
    if len(image.shape) == 3:
        mask_3d = mask[:, :, None] == 255
        return np.where(mask_3d, darkened, image)
    return np.where(mask == 255, darkened, image)


def blacken(image, mask):
    if mask.shape != image.shape[:2]:
        raise ValueError("Mask size must match image size")

    return cv.bitwise_and(image, image, mask=mask)


# ==============================================================================
# MEMBER 2 — ROI selection and user interaction
# ==============================================================================

class MultipleROISelector:
    def __init__(self, image, window_name="Select ROIs"):
        self.display = image.copy()
        if len(self.display.shape) == 2:
            self.display = cv.cvtColor(self.display, cv.COLOR_GRAY2BGR)

        self.window_name = window_name
        self.rois = []
        self.drawing = False
        self.start_pt = None
        self.current_pt = None
        self.h, self.w = image.shape[:2]

    def _mouse_callback(self, event, x, y, flags, param):
        x = max(0, min(x, self.w - 1))
        y = max(0, min(y, self.h - 1))

        if event == cv.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
            self.current_pt = (x, y)

        elif event == cv.EVENT_MOUSEMOVE and self.drawing:
            self.current_pt = (x, y)

        elif event == cv.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.current_pt = (x, y)
            x1, y1 = self.start_pt
            x2, y2 = self.current_pt
            rx, ry = min(x1, x2), min(y1, y2)
            rw, rh = abs(x2 - x1), abs(y2 - y1)

            # Ignore tiny accidental clicks
            if rw > 5 and rh > 5:
                self.rois.append((rx, ry, rw, rh))
                print(f" [OK] Added ROI #{len(self.rois)}: (x={rx}, y={ry}, w={rw}, h={rh})")
            self.start_pt = None
            self.current_pt = None

    def select(self):
        cv.namedWindow(self.window_name, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.window_name, self._mouse_callback)

        print("\n" + "=" * 60)
        print(">>> INTERACTIVE MULTIPLE ROI SELECTION <<<")
        print(" - Drag mouse to draw a box. Release to save.")
        print(" - Drag again to add multiple ROIs.")
        print(" - Press [ENTER], [SPACE], or ['c'] when finished.")
        print(" - Press ['z'] to Undo, ['r'] to Reset all.")
        print("=" * 60 + "\n")

        while True:
            canvas = self.display.copy()

            # Draw confirmed ROIs (clean green boxes)
            for (rx, ry, rw, rh) in self.rois:
                cv.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)

            # Draw current dragging box (yellow box)
            if self.drawing and self.start_pt and self.current_pt:
                cv.rectangle(canvas, self.start_pt, self.current_pt, (0, 255, 255), 2)

            cv.imshow(self.window_name, canvas)
            key = cv.waitKey(25) & 0xFF

            if key in [13, 10, 32, ord('c'), ord('C')]:
                if len(self.rois) > 0:
                    print(f"[SUCCESS] Selected {len(self.rois)} ROI(s).")
                    break
                print("[NOTICE] Please drag at least ONE rectangle before confirming.")

            elif key in [ord('z'), ord('Z')] and self.rois:
                self.rois.pop()
                print(f"[UNDO] Remaining ROIs: {len(self.rois)}")

            elif key in [ord('r'), ord('R')]:
                self.rois.clear()
                print("[RESET] Cleared all ROIs.")

            elif key in [27, ord('q'), ord('Q')]:
                break

        cv.destroyWindow(self.window_name)
        return self.rois


def run_interactive_trackbar(image, rois):
    window_name = "Interactive ROI Tuner"
    cv.namedWindow(window_name, cv.WINDOW_AUTOSIZE)

    cv.createTrackbar("Mode (0:Blk, 1:Bri, 2:Drk)", window_name, 1, 2, lambda x: None)
    cv.createTrackbar("Level (1-255)", window_name, 70, 255, lambda x: None)

    height, width = image.shape[:2]
    white_mask = np.full((height, width), 255, dtype=np.uint8)
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    for (rx, ry, rw, rh) in rois:
        white_mask[ry:ry+rh, rx:rx+rw] = 0
        roi_mask[ry:ry+rh, rx:rx+rw] = 255

    print("\n[INFO] Interactive Tuner Running.")
    print(" - Mode: 0 = Blacken, 1 = Brighten, 2 = Darken")
    print(" - Level: Adjust intensity slider (1-255)")
    print(" - Press 's' to save current view | 'q' or ESC to exit.\n")

    saved_count = 0
    while True:
        mode_idx = cv.getTrackbarPos("Mode (0:Blk, 1:Bri, 2:Drk)", window_name)
        level_val = max(1, cv.getTrackbarPos("Level (1-255)", window_name))

        if mode_idx == 0:
            current_view = blacken(image, white_mask)
        elif mode_idx == 1:
            current_view = brighten(image, level_val, mask=roi_mask)
        else:
            current_view = darken(image, level_val, mask=roi_mask)

        cv.imshow(window_name, current_view)
        key = cv.waitKey(30) & 0xFF

        if key in [27, ord('q'), ord('Q')]:
            break
        elif key in [ord('s'), ord('S')]:
            saved_count += 1
            out_file = f"output/interactive_result_{saved_count}.png"
            cv.imwrite(out_file, current_view)
            print(f"[SAVED] Snapshot saved to: {out_file}")

    cv.destroyWindow(window_name)


# ==============================================================================
# MAIN PROGRAM PIPELINE
# ==============================================================================

def main():
    print("=" * 60)
    print("  SECV 3213 - Assignment 1: Arithmetic & Logic Operations")
    print("=" * 60)

    # 1. Load benchmark image directly
    img_path = "lenna.tif"
    if not os.path.exists(img_path):
        img_path = "images/lenna.tif"

    image = cv.imread(img_path)
    if image is None:
        print("Error: Could not load lenna.tif. Please ensure lenna.tif is in the folder.")
        return

    print(f"Loaded image: '{img_path}' ({image.shape[1]}x{image.shape[0]})")

    # 2. Member 2: Multiple ROI Selection
    selector = MultipleROISelector(image)
    rois = selector.select()

    if not rois:
        print("No ROIs selected. Program ended.")
        return

    # 3. Choose Operation
    print("\nSelect Operation to apply on selected ROIs:")
    print("  1. Blacken (cv.bitwise_and)")
    print("  2. Brighten (cv.add)")
    print("  3. Darken (cv.subtract)")
    print("  4. Interactive Trackbar Tuner")
    print("  5. Run All Operations")

    while True:
        choice = input("Enter choice (1, 2, 3, 4, or 5): ").strip()
        if choice in ["1", "2", "3", "4", "5"]:
            break
        print("Invalid choice. Please enter 1, 2, 3, 4, or 5.")

    # 4. Level Input (for Brighten / Darken)
    level = 70
    if choice in ["2", "3", "5"]:
        while True:
            lvl_input = input("Enter adjustment level (1 - 255): ").strip()
            if lvl_input.isdigit() and 1 <= int(lvl_input) <= 255:
                level = int(lvl_input)
                break
            print("Please enter a valid integer between 1 and 255.")

    os.makedirs("output", exist_ok=True)

    # Launch Interactive Tuner
    if choice == "4":
        run_interactive_trackbar(image, rois)
        return

    # 5. Build Masks for Member 1 functions
    height, width = image.shape[:2]
    white_mask = np.full((height, width), 255, dtype=np.uint8)
    roi_mask = np.zeros((height, width), dtype=np.uint8)

    for (rx, ry, rw, rh) in rois:
        white_mask[ry:ry+rh, rx:rx+rw] = 0
        roi_mask[ry:ry+rh, rx:rx+rw] = 255

    # Save original image with clean green bounding boxes
    annotated = image.copy()
    if len(annotated.shape) == 2:
        annotated = cv.cvtColor(annotated, cv.COLOR_GRAY2BGR)
    for (rx, ry, rw, rh) in rois:
        cv.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
    cv.imwrite("output/01_original_with_rois.png", annotated)

    # 6. Execute Operations & Save Outputs
    results = {}

    if choice in ["1", "5"]:
        res_blk = blacken(image, white_mask)
        results["Result - Blacken"] = res_blk
        cv.imwrite("output/blacken_result.png", res_blk)
        cv.imwrite("output/02_blacken_mask.png", white_mask)

    if choice in ["2", "5"]:
        res_bri = brighten(image, level, mask=roi_mask)
        results[f"Result - Brighten (+{level})"] = res_bri
        cv.imwrite("output/brighten_result.png", res_bri)
        cv.imwrite("output/04_roi_mask.png", roi_mask)

    if choice in ["3", "5"]:
        res_drk = darken(image, level, mask=roi_mask)
        results[f"Result - Darken (-{level})"] = res_drk
        cv.imwrite("output/darken_result.png", res_drk)

    print("\n[SUCCESS] Processing complete! Results saved in 'output/' directory.")

    # 7. Display Results
    cv.imshow("Original with ROIs", annotated)
    for title, res_img in results.items():
        cv.imshow(title, res_img)

    print("Press any key in an image window to close.")
    cv.waitKey(0)
    cv.destroyAllWindows()
    
if __name__ == "__main__":
    main()