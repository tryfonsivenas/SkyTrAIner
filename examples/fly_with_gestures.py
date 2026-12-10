"""Minimal script: the same steps the Mind+ blocks will perform.

Run first with DRY_RUN = True to check that the gestures are recognised,
then set it to False with the computer on the Tello's Wi-Fi.
"""

from tello_gesture import (CsvLogger, DryRunDrone, GestureController, GestureMap,
                           GestureModel, SafetyEnvelope, StabilityFilter, TelloDrone)

DRY_RUN = True

model = GestureModel("converted_tflite.zip")          # exported from Teachable Machine
print("Classes:", model.labels)

gestures = (GestureMap()
            .set("Fist", "forward", 30)
            .set("Palm", "back", 30)
            .set("Thumb up", "up", 30)
            .set("Thumb down", "down", 30)
            .set("Thumb right", "rotate_cw", 45)
            .set("Thumb left", "rotate_ccw", 45))

drone = DryRunDrone() if DRY_RUN else TelloDrone()
drone.connect()

with CsvLogger() as log:
    controller = GestureController(
        model, drone, gestures,
        stability=StabilityFilter(threshold=0.70, stable_frames=4, cooldown_s=1.0),
        safety=SafetyEnvelope(half_width_cm=200, max_height_cm=180),
        logger=log, mirror=True)
    # t = take off, l = land, q = land and quit, ESC = emergency motor stop
    print("Stopped:", controller.run())
drone.close()
