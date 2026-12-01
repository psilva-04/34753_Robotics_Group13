import numpy as np

import robot_core
from robot_core import RobotArm, Q_UPRIGHT_RAW, load_pose_real


def main():
    if input("Arm supported and path clear to the upright pose? (y/n): ").lower() != "y":
        return

    bot = RobotArm()
    try:
        print("Moving to the measured upright pose.")
        bot.move_raw_deg(Q_UPRIGHT_RAW, speed=60)
        input(
            "Check that the links are vertical and the tip points horizontally towards +r. "
            "Press ENTER to test the joint signs..."
        )

        # +r points horizontally from the base towards the workspace.
        prompts = [
            "q1: counterclockwise when viewed from above",
            "q2: starting from vertical, the upper arm tilts towards -r",
            "q3: starting from vertical, the forearm tilts towards -r",
            "q4: with the tip initially pointing towards +r, the tip moves upwards",
        ]

        signs = []
        for idx, positive in enumerate(prompts):
            target = Q_UPRIGHT_RAW.copy()
            target[idx] += 15.0
            input(f"Press ENTER to move q{idx + 1} by +15 raw degrees.")
            bot.move_raw_deg(target, speed=45)
            print(f"Positive direction in the model: {positive}.")
            answer = input(
                "Does the movement agree (+) or oppose (-) the model? Any other key exits: "
            ).strip()
            bot.move_raw_deg(Q_UPRIGHT_RAW, speed=45)
            if answer not in ("+", "-"):
                return
            signs.append(1 if answer == "+" else -1)

        robot_core.SIGNS = np.asarray(signs)
        print("SIGNS =", signs)

        if input("Confirm and save these signs? (y/n): ").strip().lower() != "y":
            return

        np.save("p11_joint_signs.npy", robot_core.SIGNS)

        if input("Path clear to test the two targets in the air? (y/n): ").strip().lower() == "y":
            for pt in [[165, 0, 50], [165, 40, 50]]:
                print(f"\nMoving the tip to {pt} mm, with theta=0°.")
                q_cmd, q_meas = bot.move_xyz(pt, theta_deg=0.0, speed=60)
                print("Commanded raw angles:", np.round(q_cmd, 2))
                print("Measured raw angles:", np.round(q_meas, 2))
                print("Static error [°]:", np.round(q_meas - q_cmd, 2))
                input("Confirm the orientation and direction of movement. Press ENTER...")

        if input("Check the REST and OBS poses? (y/n): ").strip().lower() == "y":
            q_rest = load_pose_real("q_rest_real.npy", "rest_raw_degrees.npy")
            q_obs = load_pose_real("q_obs_real.npy", "observation_raw_degrees.npy")

            print("Q_REST:", np.round(q_rest, 2))
            bot.move_raw_deg(q_rest, speed=60)
            input("REST pose correct and path clear? Press ENTER to move to OBS...")

            print("Q_OBS:", np.round(q_obs, 2))
            bot.move_raw_deg(q_obs, speed=60)
            input("Confirm the OBS pose. Press ENTER...")

        if input("Path clear to rEST? (y/n): ").lower() == "y":
            q_rest = load_pose_real("q_rest_real.npy", "rest_raw_degrees.npy")
            bot.move_raw_deg(q_rest, speed=60)

    finally:
        bot.close(disable_torque=False)


if __name__ == "__main__":
    main()