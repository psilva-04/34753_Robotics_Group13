import csv
import os

import cv2
import numpy as np

from robot_core import (
    RobotArm,
    fk_frames,
    load_pose_real,
    model_signature,
    pixel_to_base_3d,
    raw_to_model_rad,
    vertical_segment,
)


# Grid of 15 corners visible from Q_OBS
GRID_COLS = 5
GRID_ROWS = 3
SQUARE_MM = 30.0

# Corner numbering:
#   1   2   3   4   5
#   6   7   8   9  10
#  11  12  13  14  15
IDX_O = 0     # Corner 1
IDX_X = 3     # Corner 4: 90 mm from O
IDX_Y = 10    # Corner 11: 60 mm from O

THETA_DEG = 0.0
START_XYZ = np.array([165.0, 0.0, 50.0])
LIFT_AFTER_TOUCH_MM = 30.0

# Selected corners from board_obs.png (RMS = 0.79 px).
# Corner 13 uses the last position recorded in the terminal.
RECOVERED_CLICKS = [
    (116, 213), (311, 207), (507, 202), (699, 196), (891, 189),
    (108, 405), (307, 398), (509, 393), (703, 386), (902, 381),
    (98, 609),  (305, 599), (510, 594), (711, 587), (917, 582),
]


def yes(question):
    return input(f"{question} (y/n): ").strip().lower() == "y"


def close_window(name):
    # The window may already have been closed by the user.
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass


def window_is_open(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def check_image_size(frame, image_size):
    if frame is None:
        raise RuntimeError("The image could not be loaded.")
    actual = (frame.shape[1], frame.shape[0])
    if actual != image_size:
        raise RuntimeError(
            f"Image resolution is {actual}. Calibration uses {image_size}."
        )


def capture_frame(camera_index, image_size):
    width, height = image_size
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(10):
            cap.read()
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to capture the image.")
    finally:
        cap.release()

    check_image_size(frame, image_size)
    return frame


def refine_grid(frame, clicks):
    if len(clicks) != GRID_COLS * GRID_ROWS:
        raise ValueError("Exactly 15 corners are required.")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = np.array(clicks, dtype=np.float32).reshape(-1, 1, 2)
    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )

    grid = corners.reshape(GRID_ROWS, GRID_COLS, 2)
    if np.any(np.diff(grid[:, :, 0], axis=1) <= 0):
        raise ValueError("Each row must be ordered from left to right.")
    if np.any(np.diff(grid[:, :, 1], axis=0) <= 0):
        raise ValueError("Rows must be ordered from top to bottom.")
    return corners


def select_grid(frame):
    name = "15 corners - ENTER confirm, U undo, R restart, ESC exit"
    clicks = []
    height, width = frame.shape[:2]

    def redraw():
        view = frame.copy()
        for i, (x, y) in enumerate(clicks, 1):
            cv2.circle(view, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                view, str(i), (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2,
            )
        cv2.imshow(name, view)

    def on_click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or len(clicks) >= 15:
            return
        if not (12 <= x < width - 12 and 12 <= y < height - 12):
            print("Point too close to the image boundary.")
            return
        clicks.append((x, y))
        print(f"Corner {len(clicks):2d}: ({x}, {y})")
        redraw()

    print("Select 3 rows of 5 corners, from left to right in each row.")
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(name, on_click)
    redraw()

    try:
        while window_is_open(name):
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return None
            if key in (ord("u"), ord("U")) and clicks:
                clicks.pop()
                redraw()
            elif key in (ord("r"), ord("R")):
                clicks.clear()
                redraw()
            elif key in (10, 13):
                if len(clicks) == 15:
                    return refine_grid(frame, clicks)
                print(f"{len(clicks)} of 15 corners selected.")
        return None
    finally:
        close_window(name)


def estimate_board_pose(frame, corners, K, dist):
    objp = np.zeros((GRID_ROWS * GRID_COLS, 3), dtype=np.float32)
    objp[:, :2] = (
        np.mgrid[0:GRID_COLS, 0:GRID_ROWS].T.reshape(-1, 2) * SQUARE_MM
    )
    objp -= objp[IDX_O].copy()

    solved, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
    if not solved or not np.isfinite(tvec).all() or tvec[2, 0] <= 0:
        raise RuntimeError("solvePnP could not find a valid pose.")

    projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    errors = np.linalg.norm((projected - corners).reshape(-1, 2), axis=1)
    rms_px = float(np.sqrt(np.mean(errors**2)))
    worst = int(np.argmax(errors))

    print(f"\nReprojection RMS for the 15 corners: {rms_px:.2f} px")
    print(f"Maximum error: corner {worst + 1}, {errors[worst]:.2f} px")

    rotation, _ = cv2.Rodrigues(rvec)
    T_tab_cam = np.eye(4)
    T_tab_cam[:3, :3] = rotation
    T_tab_cam[:3, 3] = tvec.ravel()

    view = frame.copy()
    for i, point in enumerate(corners[:, 0], 1):
        u, v = np.rint(point).astype(int)
        cv2.circle(view, (u, v), 4, (0, 180, 255), -1)
        cv2.putText(
            view, str(i), (u + 6, v + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1,
        )

    cv2.drawFrameAxes(view, K, dist, rvec, tvec, SQUARE_MM, 2)

    for label, idx, color in (
        ("O", IDX_O, (0, 0, 255)),
        ("X", IDX_X, (0, 255, 0)),
        ("Y", IDX_Y, (255, 0, 0)),
    ):
        u, v = np.rint(corners[idx, 0]).astype(int)
        cv2.circle(view, (u, v), 9, color, 2)
        cv2.putText(
            view, label, (u + 10, v - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2,
        )

    cv2.imwrite("calib_corners_OXY.png", view)
    name = "O=1 red, X=4 green, Y=11 blue - SPACE to continue"
    cv2.imshow(name, view)
    print("Locate points 1, 4 and 11 on the table. Press SPACE in the window.")

    try:
        while window_is_open(name):
            key = cv2.waitKey(30) & 0xFF
            if key in (10, 13, 32, 27):
                break
    finally:
        close_window(name)

    return T_tab_cam, rms_px


def teleop_touch(bot, label, start_xyz):
    pos = np.array(start_xyz, dtype=float)
    step = 5.0

    print(f"\nGuide the tip to {label}.")
    print("w/s: +X/-X | a/d: +Y/-Y | q/e: +Z/-Z")
    print("1/2/3: step of 10 / 2 / 0.5 mm")
    print("Enter a command and press ENTER. Empty ENTER records contact.")

    bot.move_xyz(pos, theta_deg=THETA_DEG, speed=60)

    directions = {
        "w": np.array([1, 0, 0]),
        "s": np.array([-1, 0, 0]),
        "a": np.array([0, 1, 0]),
        "d": np.array([0, -1, 0]),
        "q": np.array([0, 0, 1]),
        "e": np.array([0, 0, -1]),
    }
    steps = {"1": 10.0, "2": 2.0, "3": 0.5}

    while True:
        cmd = input(
            f"{label} pos={pos.round(1)} [step={step} mm] > "
        ).strip().lower()

        if cmd == "":
            joints = bot.read_raw_deg()
            T_tip_0 = fk_frames(raw_to_model_rad(joints))[1]
            measured = T_tip_0[:3, 3].copy()
            print("Tip position from encoder FK:", measured.round(2))

            with open("p11_touches.csv", "a", newline="") as out:
                csv.writer(out).writerow([label, *pos, *joints, *measured])

            return measured

        if cmd in steps:
            step = steps[cmd]
            continue
        if cmd not in directions:
            print("Invalid command.")
            continue

        target = pos + step * directions[cmd]
        try:
            bot.move_xyz(target, theta_deg=THETA_DEG, speed=45)
        except ValueError as exc:
            print(exc)
            continue
        pos = target


def build_board_frame(pO, pX, pY):
    vx = pX - pO
    vy = pY - pO
    lx = np.linalg.norm(vx)
    ly = np.linalg.norm(vy)

    if not np.isfinite([lx, ly]).all() or min(lx, ly) < 1.0:
        raise ValueError("Invalid or coincident touches.")

    cosine = np.clip(np.dot(vx, vy) / (lx * ly), -1.0, 1.0)
    angle = float(np.rad2deg(np.arccos(cosine)))
    expected_x = 3 * SQUARE_MM
    expected_y = 2 * SQUARE_MM

    print("\nVerification of the three touches:")
    print(f"O to X: {lx:.2f} mm | expected: {expected_x:.2f} mm")
    print(f"O to Y: {ly:.2f} mm | expected: {expected_y:.2f} mm")
    print(f"X-O-Y angle: {angle:.2f}° | expected: 90.00°")

    if (
        abs(lx - expected_x) > 4.0
        or abs(ly - expected_y) > 4.0
        or abs(angle - 90.0) > 2.0
    ):
        raise ValueError(
            "Geometry outside the 4 mm / 2° tolerance. "
            "Check the physical touches at points 1, 4 and 11."
        )

    x_hat = vx / lx
    z_hat = np.cross(x_hat, vy)
    z_hat /= np.linalg.norm(z_hat)
    y_hat = np.cross(z_hat, x_hat)

    T_tab_0 = np.eye(4)
    T_tab_0[:3, :3] = np.column_stack([x_hat, y_hat, z_hat])
    T_tab_0[:3, 3] = pO
    return T_tab_0


def select_validation_marks(image):
    name = "validation - select the marks and press ENTER"
    marks = []
    view = image.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            marks.append((x, y))
            cv2.circle(view, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow(name, view)

    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(name, on_click)
    cv2.imshow(name, view)

    try:
        while window_is_open(name):
            key = cv2.waitKey(30) & 0xFF
            if key in (10, 13):
                return marks
            if key == 27:
                return []
        return []
    finally:
        close_window(name)


def validate_marks(bot, q_rest, q_obs, camera_index, image_size, K, dist,
                   T_cam_0, T_tab_0):
    while yes("Test independent validation marks?"):
        h_text = input("Height of the mark above the board plane [mm]: ")
        h_test = float((h_text or "0").replace(",", "."))

        bot.move_raw_deg(q_rest, speed=75)
        bot.move_raw_deg(q_obs, speed=75)

        frame = capture_frame(camera_index, image_size)
        undist = cv2.undistort(frame, K, dist)
        marks = select_validation_marks(undist)

        for i, (u, v) in enumerate(marks, 1):
            p = pixel_to_base_3d(
                u, v, K, T_cam_0, T_tab_0,
                height_above_table_mm=h_test,
            )

            print(f"Mark {i}: estimated target {p.round(2)} mm")

            path = vertical_segment(
                p + [0, 0, 25], p + [0, 0, 1], THETA_DEG
            )

            for waypoint in path:
                bot.move_xyz(waypoint, theta_deg=THETA_DEG, speed=45)

            while True:
                try:
                    err = float(input("Observed lateral error [mm]: ").replace(",", "."))
                    if np.isfinite(err) and err >= 0:
                        break
                except ValueError:
                    pass
                print("Enter a non-negative distance.")

            new_file = not os.path.exists("p11_validation.csv")

            with open("p11_validation.csv", "a", newline="") as out:
                writer = csv.writer(out)
                if new_file:
                    writer.writerow([
                        "mark", "height_mm", "u", "v", "x", "y", "z",
                        "lateral_error_mm",
                    ])
                writer.writerow([i, h_test, u, v, *p, err])

            for waypoint in path[-2::-1]:
                bot.move_xyz(waypoint, theta_deg=THETA_DEG, speed=45)


def main():
    signature = model_signature()

    with np.load("camera_calibration.npz") as calib:
        K = calib["matrix"]
        dist = calib["distortion"]
        camera_index = int(calib["camera_index"].item())
        image_size = tuple(int(n) for n in calib["image_size"].ravel())

    q_rest = load_pose_real("q_rest_real.npy", "rest_raw_degrees.npy")
    q_obs = load_pose_real("q_obs_real.npy", "observation_raw_degrees.npy")

    print("\n1 - Recover board_obs.png and the 15 corners from the 0.79 px trial")
    print("2 - Capture a new image and select 15 corners")

    mode = input("Choose 1 or 2: ").strip()
    if mode not in ("1", "2"):
        print("Cancelled.")
        return

    # Load the saved image before moving the robot.
    if mode == "1":
        frame = cv2.imread("board_obs.png")
        if frame is None:
            raise FileNotFoundError(
                "board_obs.png is missing from this directory. "
                "Place the original image here or use mode 2."
            )

        check_image_size(frame, image_size)
        corners = refine_grid(frame, RECOVERED_CLICKS)
        T_tab_cam, rms_px = estimate_board_pose(frame, corners, K, dist)

        if not yes(
            "Is this the original image, do the numbers match the corners, "
            "and are the board, robot base and camera mount unchanged?"
        ):
            print("Stopped. Use mode 2 for a different setup.")
            return

    if not yes("Path clear to REST and OBS?"):
        return

    bot = RobotArm()
    try:
        bot.move_raw_deg(q_rest, speed=75)
        q_obs_meas = bot.move_raw_deg(q_obs, speed=75)

        if mode == "2":
            frame = capture_frame(camera_index, image_size)

            # Preserve the original observation image.
            if not cv2.imwrite("board_obs_new.png", frame):
                raise RuntimeError("Could not save board_obs_new.png.")

            print("New image saved as board_obs_new.png.")

            while True:
                corners = select_grid(frame)
                if corners is None:
                    return

                T_tab_cam, rms_px = estimate_board_pose(frame, corners, K, dist)

                if yes("Are all 15 corners correctly marked and O, X and Y identified?"):
                    break
                if not yes("Select the corners again on the same image?"):
                    return

        if not yes("Board stationary and path clear from OBS to [165,0,50]?"):
            return

        pO = teleop_touch(bot, "O = point 1 (red)", START_XYZ)
        above_O = pO + [0, 0, LIFT_AFTER_TOUCH_MM]
        bot.move_xyz(above_O, theta_deg=THETA_DEG, speed=70)

        pX = teleop_touch(bot, "X = point 4 (green)", above_O)
        above_X = pX + [0, 0, LIFT_AFTER_TOUCH_MM]
        bot.move_xyz(above_X, theta_deg=THETA_DEG, speed=70)

        pY = teleop_touch(bot, "Y = point 11 (blue)", above_X)
        bot.move_xyz(
            pY + [0, 0, LIFT_AFTER_TOUCH_MM],
            theta_deg=THETA_DEG,
            speed=70,
        )

        T_tab_0 = build_board_frame(pO, pX, pY)
        T_cam_0 = T_tab_0 @ np.linalg.inv(T_tab_cam)

        np.savez(
            "p11_extrinsics.npz",
            T_cam_0=T_cam_0,
            T_tab_0=T_tab_0,
            Q_OBS=q_obs,
            Q_REST=q_rest,
            Q_OBS_MEASURED=q_obs_meas,
            THETA_DEG=THETA_DEG,
            model=signature,
            K=K,
            dist=dist,
            camera_index=camera_index,
            reprojection_rms_px=rms_px,
        )

        print("\nExtrinsic calibration saved in p11_extrinsics.npz.")

        validate_marks(
            bot, q_rest, q_obs, camera_index, image_size,
            K, dist, T_cam_0, T_tab_0,
        )

        if yes("Path clear to REST?"):
            bot.move_raw_deg(q_rest, speed=60)

    finally:
        try:
            cv2.destroyAllWindows()
        finally:
            bot.close(disable_torque=False)


if __name__ == "__main__":
    main()