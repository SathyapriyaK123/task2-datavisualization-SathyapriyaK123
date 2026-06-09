import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

print("All libraries imported!")

# ── LOAD DATA ──────────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("\nShape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nSpecies:", df['species'].unique())

# ── BAR CHART — Average feature per species ────────────────────
plt.figure(figsize=(10, 6))
df.groupby('species').mean().plot(kind='bar', colormap='Set2', edgecolor='black')
plt.title('Average Features per Species')
plt.xlabel('Species')
plt.ylabel('Average Value (cm)')
plt.xticks(rotation=0)
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig('bar_chart.png')
plt.show()
print("bar_chart.png saved!")

# ── HISTOGRAM — Distribution of each feature ──────────────────
df.drop(columns='species').hist(bins=20, figsize=(12, 8),
                                 color='steelblue', edgecolor='black')
plt.suptitle('Feature Distributions', fontsize=14)
plt.tight_layout()
plt.savefig('histogram.png')
plt.show()
print("histogram.png saved!")

# ── SCATTER PLOT — Sepal vs Petal ─────────────────────────────
plt.figure(figsize=(10, 6))
colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
for species, group in df.groupby('species'):
    plt.scatter(group['sepal length (cm)'],
                group['petal length (cm)'],
                label=species,
                color=colors[species],
                s=80, edgecolor='black')

plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.savefig('scatter_plot.png')
plt.show()
print("scatter_plot.png saved!")

# ── BONUS — Pairplot ───────────────────────────────────────────
sns.pairplot(df, hue='species', palette='Set1')
plt.suptitle('Pairplot of Iris Features', y=1.02)
plt.savefig('pairplot.png')
plt.show()
print("pairplot.png saved!")

# ── INSIGHTS ───────────────────────────────────────────────────
print("\n── Key Insights ──")
print(df.groupby('species').mean().round(2))
print("\n✅ Done! All 4 visualizations saved.")