# SPDX-License-Identifier: MIT
"""A continuous, 48-beat score inspired by the peacock-spider YMCA edit.

These are authored robot poses, not poses extracted from video. Both gestures
and the palm follow the same score, with held displays and deliberate accents.
"""

import numpy as np

PHRASES = (
    "Opening display",
    "Double semaphore",
    "Call and response",
    "Low sweep",
    "Fan sway",
    "Rising answer",
    "Maracas - high",
    "Maracas - low",
)
TOTAL_BEATS = 48
RAISED = np.array([[-0.65, -0.32, 0.10, 0.18], [-0.65, 0.32, 0.10, 0.18]])

# Beat, left/right lowering, fan opening, body lean, bow. Two beats per
# large gesture leave time to read its silhouette at the default 120 BPM.
SCORE = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 0, 0],
        [4, 0.72, 0.72, -0.05, 0, 0.5],
        [6, 0, 0, 0.10, 0, 0],
        [8, 0.72, 0.72, -0.05, 0, 0.6],
        [10, 0, 0, 0.10, 0, 0],
        [12, 0.08, 0.08, 0.05, 0, 0],
        [14, 0.82, 0, 0, -1, 0.25],
        [16, 0, 0.82, 0, 1, 0.25],
        [18, 0.82, 0, 0, -1, 0.25],
        [20, 0, 0.82, -0.04, 1, 0.4],
        [22, 0.64, 0.64, -0.10, 0, 0.9],
        [24, 0.08, 0.08, 0.17, 0, 0],
        [26, 0.14, 0.14, 0.20, -1, 0],
        [28, 0.14, 0.14, 0.20, 1, 0],
        [30, 0.08, 0.08, 0.14, -1, 0],
        [32, 0.68, 0, 0.04, -0.6, 0.45],
        [34, 0, 0.68, 0.04, 0.6, 0.45],
        [36, 0, 0, 0.12, 0, 0],
        [40, 0, 0, 0.12, 0, 0],
        [42, 0.45, 0.45, 0.12, 0, 0],
        [44, 0.45, 0.45, 0.12, 0, 0],
        [46, 0, 0, 0, 0, 0],
        [48, 0, 0, 0, 0, 0],
    ],
    dtype=float,
)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def _finger_wave(beat, lowering, fade):
    """Carry a bend toward each tip, followed by a small double-time flick.

    The middle and distal flexion joints lag the base by 0.18 and 0.36 cycles.
    Raised fingers wave more strongly; a slow packet envelope gives the faster
    tip flicks short accents rather than a continuous tremor. All timing scales
    with the score, and the global fade preserves the static loop seam.
    """
    activity = fade * (0.35 + 0.65 * (1 - smoothstep(lowering / 0.72)))
    phase = np.pi * (0.75 * beat - np.array([0, 0.35]))
    middle = phase - 2 * np.pi * 0.18
    distal = phase - 2 * np.pi * 0.36
    packet = ((1 + np.cos(phase / 2)) / 2) ** 2
    wave = np.zeros((2, 4))
    wave[:, 0] = 0.035 * np.sin(phase)
    wave[:, 2] = 0.28 * np.sin(middle)
    wave[:, 3] = 0.34 * np.sin(distal) + 0.07 * packet * np.sin(2 * distal)
    return activity[:, None] * wave


def _maracas(beat):
    """Shake only the middle/distal flexion joints at two held lift levels.

    The two gesturing fingers alternate. The distal flexion follows the
    middle flexion by a quarter cycle. Each burst eases fully to rest before
    the lift changes, with no base-joint ripple or palm pulse underneath.
    """
    wave = np.zeros((2, 4))
    for start, end in ((36, 40), (42, 44)):
        envelope = smoothstep((beat - start) / 0.5) * smoothstep((end - beat) / 0.5)
        phase = 1.5 * np.pi * (beat - start) + np.array([0, np.pi])
        wave[:, 2] += 0.20 * envelope * np.sin(phase)
        wave[:, 3] += 0.23 * envelope * np.sin(phase - np.pi / 2)
    return wave


def sample_program(t, duration):
    """Return two gesture poses, palm Euler angles/offset, phrase and beat.

    Main score transitions reach each accent with zero speed and acceleration;
    the articulated finger wave continues over those accents.
    Phrase labels never reset the motion; the score carries poses across them.
    The two-beat opening and closing holds let the support IK settle at the seam.
    """
    beat = (t / duration % 1) * TOTAL_BEATS
    index = min(np.searchsorted(SCORE[:, 0], beat, side="right") - 1, len(SCORE) - 2)
    first, second = SCORE[index : index + 2]
    u = (beat - first[0]) / (second[0] - first[0])
    left, right, spread, lean, bow = first[1:] + smoothstep(u) * (second[1:] - first[1:])
    lowering = np.array([left, right])
    gestures = RAISED.copy()
    gestures[:, 0] += lowering
    gestures[:, 1] += np.array([-1, 1]) * spread
    gestures[:, 2] += 0.12 * lowering
    gestures[:, 3] += 0.24 * lowering

    # A small, shared pulse under the large poses keeps the raised fan alive.
    # Body sway follows the active side rather than an unrelated roll oscillator.
    fade = smoothstep((beat - 2) / 2) * smoothstep((46 - beat) / 2)
    body_activity = 1 - smoothstep((beat - 34) / 2)
    gestures += _finger_wave(beat, lowering, fade * body_activity) + _maracas(beat)
    pulse = fade * (1 - np.cos(2 * np.pi * beat)) / 2
    sway = fade * np.sin(2 * np.pi * (beat - 2) / 8)
    angles = np.array([0.13 * lean + 0.045 * sway, 0.08 * bow + 0.035 * pulse, 0.14 * lean + 0.075 * sway])
    shift = np.array([0.003 * bow, -0.004 * lean, -0.009 * bow - 0.0025 * pulse])
    angles *= body_activity
    shift *= body_activity
    return gestures, angles, shift, min(int(beat // 6), len(PHRASES) - 1), beat
