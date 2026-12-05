# Vibration Trend

Detects sustained rises, persistent steps and recovering peaks in irregularly sampled vibration data. The classifier filters low idle measurements and uses local medians to reduce the effect of isolated readings.

Run with Python 3.13 and set MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR to the input and output directories.

An unchanged series has a null onset. For a detected change, the reported day is the midpoint between the active observations on either side of the detected onset.
