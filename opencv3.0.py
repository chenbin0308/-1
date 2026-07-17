# -*- coding: utf-8 -*-
"""
Created on Thu Jul 16 15:25:13 2026

@author: chenb
"""

import cv2
import numpy as np


# =========================
# 参数区：主要改这里
# =========================

CAMERA_INDEX = 0          # 外接 USB 摄像头一般是 1；不行就试 2、3
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# 如果你知道黑色矩形框的真实宽度，比如 20.0 cm，就填 20.0
# 如果暂时只想测像素尺寸，就填 None
KNOWN_RECT_WIDTH_CM = None

MIN_AREA_RATIO = 0.002    # 最小面积阈值，占整幅图面积比例
MAX_ASPECT_RATIO = 4.0    # 最大长宽比
APPROX_EPSILON = 0.02     # 多边形拟合精度


def order_points(pts):
    pts = np.array(pts, dtype=np.float32)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]       # 左上
    rect[2] = pts[np.argmax(s)]       # 右下
    rect[1] = pts[np.argmin(diff)]    # 右上
    rect[3] = pts[np.argmax(diff)]    # 左下

    return rect


def angle_cos(p0, p1, p2):
    v1 = p0 - p1
    v2 = p2 - p1

    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 1.0

    return abs(np.dot(v1, v2) / denom)


def is_good_rectangle(approx, contour, image_area):
    if len(approx) != 4:
        return False

    if not cv2.isContourConvex(approx):
        return False

    area = cv2.contourArea(contour)
    if area < image_area * MIN_AREA_RATIO:
        return False

    pts = approx.reshape(4, 2).astype(np.float32)

    rect = cv2.minAreaRect(pts)
    (_, _), (rw, rh), _ = rect

    if rw <= 1 or rh <= 1:
        return False

    long_side = max(rw, rh)
    short_side = min(rw, rh)
    aspect = long_side / short_side

    if aspect < 1.0 or aspect > MAX_ASPECT_RATIO:
        return False

    ordered = order_points(pts)

    max_cos = 0
    for i in range(4):
        p0 = ordered[(i - 1) % 4]
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        max_cos = max(max_cos, angle_cos(p0, p1, p2))

    # 越接近 0 越像直角
    if max_cos > 0.35:
        return False

    return True


def find_black_rectangle(frame):
    h, w = frame.shape[:2]
    image_area = h * w

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 黑色矩形框变成白色，背景变黑
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8
    )

    kernel = np.ones((3, 3), np.uint8)

    # 去除小噪点
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # 连接断裂边框
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_rect = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * MIN_AREA_RATIO:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter < 100:
            continue

        approx = cv2.approxPolyDP(
            contour,
            APPROX_EPSILON * perimeter,
            True
        )

        if not is_good_rectangle(approx, contour, image_area):
            continue

        pts = approx.reshape(4, 2).astype(np.float32)
        ordered = order_points(pts)

        max_cos = 0
        for i in range(4):
            p0 = ordered[(i - 1) % 4]
            p1 = ordered[i]
            p2 = ordered[(i + 1) % 4]
            max_cos = max(max_cos, angle_cos(p0, p1, p2))

        # 面积越大、角度越接近直角，得分越高
        score = area * (1.0 - max_cos)

        if score > best_score:
            best_score = score
            best_rect = approx

    return best_rect, binary


def get_rect_size(ordered_pts):
    lt, rt, rb, lb = ordered_pts

    width_top = np.linalg.norm(rt - lt)
    width_bottom = np.linalg.norm(rb - lb)
    height_left = np.linalg.norm(lb - lt)
    height_right = np.linalg.norm(rb - rt)

    width_px = (width_top + width_bottom) / 2.0
    height_px = (height_left + height_right) / 2.0

    return width_px, height_px


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("USB camera open failed. Try CAMERA_INDEX = 2 or 3.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("camera frame read failed")
            break

        result = frame.copy()
        rect, binary = find_black_rectangle(frame)

        if rect is not None:
            pts = rect.reshape(4, 2)
            ordered = order_points(pts)

            ordered_int = ordered.astype(int)

            cv2.drawContours(result, [ordered_int], -1, (0, 255, 0), 3)

            for i, p in enumerate(ordered_int):
                cv2.circle(result, tuple(p), 5, (0, 0, 255), -1)
                cv2.putText(
                    result,
                    str(i),
                    tuple(p),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2
                )

            cx = int(np.mean(ordered[:, 0]))
            cy = int(np.mean(ordered[:, 1]))

            img_h, img_w = result.shape[:2]
            img_cx = img_w // 2
            img_cy = img_h // 2

            error_x = cx - img_cx
            error_y = cy - img_cy

            width_px, height_px = get_rect_size(ordered)

            cv2.circle(result, (cx, cy), 6, (0, 0, 255), -1)
            cv2.circle(result, (img_cx, img_cy), 6, (255, 0, 0), -1)

            text1 = f"center=({cx},{cy}) error=({error_x},{error_y})"
            text2 = f"size_px=({width_px:.1f}, {height_px:.1f})"

            cv2.putText(
                result,
                text1,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2
            )

            cv2.putText(
                result,
                text2,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2
            )

            if KNOWN_RECT_WIDTH_CM is not None:
                pixels_per_cm = width_px / KNOWN_RECT_WIDTH_CM
                width_cm = width_px / pixels_per_cm
                height_cm = height_px / pixels_per_cm

                text3 = f"size_cm=({width_cm:.2f}, {height_cm:.2f})"

                cv2.putText(
                    result,
                    text3,
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2
                )

        cv2.imshow("usb camera result", result)
        cv2.imshow("binary", binary)

        key = cv2.waitKey(1) & 0xFF

        # ESC 退出
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()