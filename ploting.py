import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_excel("processed_angle_info.xlsx")

plt.figure()
plt.plot(df['step_no'], df['angle'])
plt.show()