"""Run inside the venv after installing. Fails loudly on the known drift traps."""
import sys

import numpy
assert numpy.__version__ == '1.26.4', f'numpy drifted to {numpy.__version__} -- mediapipe 0.10.x needs numpy<2'
import cv2, pandas, matplotlib, mediapipe as mp
from ai_edge_litert.interpreter import Interpreter

assert mp.__version__ == '0.10.18', f'mediapipe is {mp.__version__}'
for heavy in ('tensorflow', 'jax', 'jaxlib'):
    assert heavy not in sys.modules, f'{heavy} got imported -- something pulled it in'

# the real test: build both detectors the way the live app does
mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                         min_detection_confidence=0.4, min_tracking_confidence=0.5).close()
mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=0,
                               min_detection_confidence=0.4, min_tracking_confidence=0.5).close()
print('numpy', numpy.__version__, '| cv2', cv2.__version__, '| pandas', pandas.__version__,
      '| mediapipe', mp.__version__, '| python', sys.version.split()[0])
print('cv2 from:', cv2.__file__)
print('OK: environment matches the plan')
