import cv2
import numpy as np
import math

# ------------ USER SETTINGS ------------
INPUT_VIDEO = "door_input.mp4"
MIN_CONTOUR_AREA = 9000
LINE_POSITION_RATIO = 0.56
BAND_THICKNESS = 5
MAX_CENTER_AGE = 60
MIN_DISTANCE_BETWEEN_COUNTS = 200
# --------------------------------------


def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Error: Could not open input video: {INPUT_VIDEO}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    back_sub = cv2.createBackgroundSubtractorMOG2(
        history=400, varThreshold=25, detectShadows=False
    )

    line_y = int(frame_height * LINE_POSITION_RATIO)

    people_count = 0
    frame_number = 0

    counted_centers = []

    print("\n=== Processing Started ===\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1

        fg_mask = back_sub.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # -------- MEDIUM LOGGING --------
        print(f"[Frame {frame_number}] Contours found: {len(contours)}")
        # --------------------------------

        counted_centers = [
            (cx, cy, fnum)
            for (cx, cy, fnum) in counted_centers
            if frame_number - fnum <= MAX_CENTER_AGE
        ]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w // 2
            cy = y + h // 2

            # -------- MEDIUM LOGGING --------
            print(f"  - Movement detected at center ({cx}, {cy}), area={area}")
            # --------------------------------

            if abs(cy - line_y) <= BAND_THICKNESS:
                is_new_person = True
                for (pcx, pcy, pf) in counted_centers:
                    distance = math.hypot(cx - pcx, cy - pcy)
                    if distance < MIN_DISTANCE_BETWEEN_COUNTS:
                        is_new_person = False
                        break

                if is_new_person:
                    people_count += 1
                    counted_centers.append((cx, cy, frame_number))

                    # -------- MEDIUM LOGGING --------
                    print(f"    >>> Person COUNTED! Total now = {people_count}")
                    # --------------------------------

    cap.release()
    cv2.destroyAllWindows()

    print("\n=== Processing Finished ===")
    print(f"Final people count: {people_count}\n")


if __name__ == "__main__":
    main()
