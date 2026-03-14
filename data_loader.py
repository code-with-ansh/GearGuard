import os
import numpy as np
import re

WINDOW_SIZE = 2000

def load_dataset(data_path):

    signals = []
    labels = []
    total_samples = 0

    for root, dirs, files in os.walk(data_path):

        for file in files:

            if not file.endswith(".txt"):
                continue

            file_path = os.path.join(root, file)

            try:

                values = []

                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:

                    for line in f:

                        nums = re.findall(r"[-+]?\d*\.\d+|\d+", line)

                        for n in nums:
                            values.append(float(n))

                values = np.array(values)

                if len(values) < WINDOW_SIZE:
                    continue

                for i in range(0, len(values) - WINDOW_SIZE, WINDOW_SIZE):

                    window = values[i:i+WINDOW_SIZE].reshape(-1,1)

                    signals.append(window)

                    if "healthy" in root.lower():
                        labels.append("Healthy")
                    else:
                        labels.append("Broken")

                    total_samples += 1

            except Exception as e:
                print("Error:", file_path, e)

    print("Total samples generated:", total_samples)

    return signals, labels