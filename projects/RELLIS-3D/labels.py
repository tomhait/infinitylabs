"""Map a raw RELLIS-3D id to a task class. Void is 255. Anything else is 254."""

import numpy as np

RAW_TO_TASK = {
    1: 0, 10: 0, 23: 0,          # open ground: dirt, asphalt, concrete
    3: 1,                        # low vegetation: grass
    4: 2, 19: 2,                 # dense vegetation: tree, bush
    5: 3, 9: 3, 12: 3, 15: 3, 18: 3, 27: 3, 34: 3,  # solid obstacles
    6: 4, 31: 4, 33: 4,          # water / mud
    7: 5,                        # sky
    8: 6, 17: 6,                 # people / vehicles
    0: 255,                      # void, ignored
}

RAW_NAMES = {
    0: "void", 1: "dirt", 3: "grass", 4: "tree", 5: "pole", 6: "water",
    7: "sky", 8: "vehicle", 9: "object", 10: "asphalt", 12: "building",
    15: "log", 17: "person", 18: "fence", 19: "bush", 23: "concrete",
    27: "barrier", 31: "puddle", 33: "mud", 34: "rubble",
}

LUT = np.full(256, np.uint8(254), dtype=np.uint8)
for raw_id, task_id in RAW_TO_TASK.items():
    LUT[raw_id] = np.uint8(task_id)
