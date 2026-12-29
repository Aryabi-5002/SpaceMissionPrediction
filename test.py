import pandas as pd
import os
path="D:/Space_Anomaly/data/raw/P-1_test.parquet"

if os.path.exists(path):
    test_df = pd.read_parquet(path)
    print("Data loaded successfully!")
   # print(test_df.head())
else:
    print("File not found.")


import matplotlib.pyplot as plt


fig, axes = plt.subplots(6, 4, figsize=(20, 18))
axes = axes.flatten()

for i in range(23):
    cmd = f"cmd_{i + 1}"

    axes[i].plot(train_df["timestep"], train_df[cmd])
    axes[i].set_title(cmd)
    axes[i].grid(True)

# Hide the unused 24th subplot
axes[23].set_visible(False)

plt.tight_layout()
plt.show()



'''

print(train_df.isnull().sum)
print(train_df.duplicated().sum())
'''