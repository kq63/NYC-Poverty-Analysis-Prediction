import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import numpy as np

# 1. Data Loading and Preprocessing
data = pd.read_csv("D:/codeWork/CEE5930/Project/dataset/NYCgov_Poverty_Measure_Data_(2017)_20251118.csv", thousands=',', decimal='.')
# Filter to one record per poverty unit (head of household)
heads = data[data["Povunit_Rel"] == 1].copy()

# Create a housing status category based on tenure and housing subsidy
# TEN: tenure (1=Owned w/ mortgage, 2=Owned free, 3=Rented, 4=No cash rent)
# EST_Housing: NYCgov housing income adjustment (nonzero if receiving housing benefit)
def assign_housing_status(row):
    if row["TEN"] in [1, 2]:
        return "Owner"
    elif row["TEN"] == 4:
        return "NoCashRent"
    else:  # TEN == 3 (Renter)
        return "SubsidizedRent" if row["EST_Housing"] > 0 else "UnsubsidizedRent"
heads["HousingStatusCat"] = heads.apply(assign_housing_status, axis=1)

# 2. Data Cleaning for Regression Variables
# Handle missing values and prepare new categorical variables

# ENG: Ability to speak English
# Values: b/N/A (less than 5 years old/speaks only English), 1=Very well, 2=Well, 3=Not well, 4=Not at all
# In the data, missing values represent N/A category
if 'ENG' in heads.columns:
    # Convert ENG to numeric, handling any string values
    heads['ENG_clean'] = pd.to_numeric(heads['ENG'], errors='coerce')
    # For regression: 0 = N/A (children < 5 or English-only), 1-4 = English ability levels
    heads['ENG_reg'] = heads['ENG_clean'].fillna(0)  # 0 represents N/A category

# DIS: Disability status
# Values: 1=With a disability, 2=Without a disability
if 'DIS' in heads.columns:
    heads['DIS'] = pd.to_numeric(heads['DIS'], errors='coerce')

# CitizenStatus: Citizenship status (simplified)
# Values: 1=Citizen By Birth Individual ACS, 2=Naturalized Citizen, 3=Not a Citizen
if 'CitizenStatus' in heads.columns:
    heads['CitizenStatus'] = pd.to_numeric(heads['CitizenStatus'], errors='coerce')

# CIT: Citizenship status (detailed)
# Values: 1=Born in the US, 2=Born in Puerto Rico/Guam/US Virgin Islands/Northern Marianas,
#        3=Born abroad of American parent(s), 4=US citizen by naturalization, 5=Not a citizen of the US
if 'CIT' in heads.columns:
    heads['CIT'] = pd.to_numeric(heads['CIT'], errors='coerce')

# 2. Regression Model for Poverty Gap
# Define regression formula with categorical indicators (C(...)) and continuous variables
# Added new variables: CitizenStatus, CIT, DIS, ENG
formula = ("EST_PovGap ~ C(EducAttain) + C(FamType_PU) + C(FTPTWork) + C(HousingStatusCat) + "
          "EST_Childcare + EST_Commuting + C(Ethnicity) + "
          "C(CitizenStatus) + C(CIT) + C(DIS) + C(ENG_reg)")

# Drop rows with missing values in key variables for regression
regression_data = heads.dropna(subset=['EST_PovGap', 'EducAttain', 'FamType_PU', 'FTPTWork', 
                                       'HousingStatusCat', 'Ethnicity', 'CitizenStatus', 'CIT', 'DIS', 'ENG_reg'])

print(f"\nRegression sample size: {len(regression_data)} observations")
print(f"Original sample size: {len(heads)} observations")
print(f"Observations dropped due to missing values: {len(heads) - len(regression_data)}")

model = smf.ols(formula, data=regression_data).fit()
print("\n" + "=" * 80)
print("REGRESSION MODEL RESULTS")
print("=" * 80)
print(model.summary())  # Output regression results

# 3. K-Means Clustering on income and cost variables
features = ["NYCgov_Income", "EST_Housing", "EST_Childcare", "EST_Commuting"]
X = heads[features].fillna(0)
# Standardize features to have mean=0, std=1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3.1 Determine optimal K value using Elbow Method and Silhouette Score
print("=" * 60)
print("Calculating optimal K value...")
print("=" * 60)

# Range of k values to test
k_range = range(2, 11)  # Test k from 2 to 10
inertias = []
silhouette_scores = []

for k in k_range:
    kmeans_tmp = KMeans(n_clusters=k, random_state=0, n_init=10)
    labels = kmeans_tmp.fit_predict(X_scaled)
    
    # Calculate inertia (within-cluster sum of squares)
    inertias.append(kmeans_tmp.inertia_)
    
    # Calculate silhouette score (only for k >= 2)
    if k >= 2:
        sil_score = silhouette_score(X_scaled, labels)
        silhouette_scores.append(sil_score)
    else:
        silhouette_scores.append(0)

# Calculate the rate of change in inertia (for elbow detection)
inertia_changes = []
for i in range(1, len(inertias)):
    change = inertias[i-1] - inertias[i]
    inertia_changes.append(change)

# Find elbow point (where the rate of decrease slows down)
# Calculate second derivative (rate of change of rate of change)
if len(inertia_changes) > 1:
    second_derivative = []
    for i in range(1, len(inertia_changes)):
        second_derivative.append(inertia_changes[i-1] - inertia_changes[i])
    
    # Elbow is where second derivative is maximum (sharpest bend)
    if second_derivative:
        elbow_idx = np.argmax(second_derivative) + 2  # +2 because k starts at 2
        elbow_k = list(k_range)[elbow_idx]
    else:
        elbow_k = None
else:
    elbow_k = None

# Find k with maximum silhouette score
max_sil_idx = np.argmax(silhouette_scores)
optimal_k_silhouette = list(k_range)[max_sil_idx]
max_silhouette_score = silhouette_scores[max_sil_idx]

# Print results
print(f"\nElbow Method Analysis:")
print(f"  Suggested K value (based on Elbow Method): {elbow_k if elbow_k else 'Cannot determine'}")
print(f"\nSilhouette Score Analysis:")
print(f"  Optimal K value (based on Silhouette Score): {optimal_k_silhouette}")
print(f"  Maximum Silhouette Score: {max_silhouette_score:.4f}")
print(f"\nDetailed metrics for each K value:")
print(f"{'K':<6} {'Inertia':<20} {'Silhouette Score':<25}")
print("-" * 60)
for i, k in enumerate(k_range):
    print(f"{k:<6} {inertias[i]:<20.2f} {silhouette_scores[i]:<25.4f}")

# Visualize the results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Elbow Method
ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
ax1.set_ylabel('Inertia', fontsize=12)
ax1.set_title('Elbow Method', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
if elbow_k:
    ax1.axvline(x=elbow_k, color='r', linestyle='--', linewidth=2, label=f'Suggested K={elbow_k}')
    ax1.legend()
ax1.set_xticks(k_range)

# Plot 2: Silhouette Score
ax2.plot(k_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
ax2.set_ylabel('Silhouette Score', fontsize=12)
ax2.set_title('Silhouette Score Analysis', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axvline(x=optimal_k_silhouette, color='r', linestyle='--', linewidth=2, 
            label=f'Optimal K={optimal_k_silhouette}')
ax2.legend()
ax2.set_xticks(k_range)

plt.tight_layout()
plt.savefig('optimal_k_analysis.png', dpi=300, bbox_inches='tight')
print(f"\nVisualization saved as: optimal_k_analysis.png")

# Final decision: Use K=4 or the optimal K from analysis
# You can choose based on elbow method, silhouette score, or domain knowledge
print(f"\nFinal selected K value: 4")
print(f"  - Elbow Method suggestion: {elbow_k if elbow_k else 'N/A'}")
print(f"  - Silhouette Score optimal: {optimal_k_silhouette} (score: {max_silhouette_score:.4f})")
print(f"  - Silhouette Score for K=4: {silhouette_scores[2]:.4f}")  # k=4 is index 2 in k_range (2,3,4...)

# Fit KMeans with chosen optimal k
k_opt = 4
kmeans = KMeans(n_clusters=k_opt, random_state=0)
heads["Cluster"] = kmeans.fit_predict(X_scaled)

# 4. Analyze cluster centers and composition
centers = scaler.inverse_transform(kmeans.cluster_centers_)
print("Cluster centers (unscaled):\n", centers)
print("Cluster counts:\n", heads["Cluster"].value_counts())
# Compute average features and some demographics per cluster
cluster_profiles = heads.groupby("Cluster")[features + ["EducAttain", "FamType_PU", "FTPTWork", "Ethnicity"]].mean()
print("Cluster profiles:\n", cluster_profiles)

# 5. Visualize clustering results
print("\n" + "=" * 60)
print("Generating clustering visualizations...")
print("=" * 60)

# Set style for better-looking plots
plt.style.use('default')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# 5.1 PCA Visualization (2D projection)
pca = PCA(n_components=2, random_state=0)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.Set3(np.linspace(0, 1, k_opt))
for i in range(k_opt):
    mask = heads["Cluster"] == i
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
               c=[colors[i]], label=f'Cluster {i}', 
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Plot cluster centers in PCA space
    center_pca = pca.transform(kmeans.cluster_centers_[i].reshape(1, -1))
    ax.scatter(center_pca[0, 0], center_pca[0, 1], 
               c=[colors[i]], marker='X', s=300, 
               edgecolors='black', linewidth=2, label=f'Center {i}')

ax.set_xlabel(f'First Principal Component (Explained Variance: {pca.explained_variance_ratio_[0]:.2%})', 
              fontsize=11)
ax.set_ylabel(f'Second Principal Component (Explained Variance: {pca.explained_variance_ratio_[1]:.2%})', 
              fontsize=11)
ax.set_title('K-Means Clustering Visualization (PCA Projection)', fontsize=14, fontweight='bold')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('clustering_pca_visualization.png', dpi=300, bbox_inches='tight')
print("PCA visualization saved as: clustering_pca_visualization.png")
plt.close()

# 5.2 Pairwise Feature Scatter Plots
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

# Create all pairwise combinations of features
feature_pairs = [
    (0, 1), (0, 2), (0, 3),  # NYCgov_Income vs others
    (1, 2), (1, 3),           # EST_Housing vs others
    (2, 3)                    # EST_Childcare vs EST_Commuting
]

for idx, (i, j) in enumerate(feature_pairs):
    ax = axes[idx]
    for cluster_id in range(k_opt):
        mask = heads["Cluster"] == cluster_id
        ax.scatter(X.loc[mask, features[i]], X.loc[mask, features[j]], 
                  c=[colors[cluster_id]], label=f'Cluster {cluster_id}',
                  alpha=0.5, s=30, edgecolors='black', linewidth=0.3)
        
        # Plot cluster centers
        ax.scatter(centers[cluster_id, i], centers[cluster_id, j],
                  c=[colors[cluster_id]], marker='X', s=200,
                  edgecolors='black', linewidth=2)
    
    ax.set_xlabel(features[i], fontsize=10)
    ax.set_ylabel(features[j], fontsize=10)
    ax.set_title(f'{features[i]} vs {features[j]}', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if idx == 0:
        ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig('clustering_pairwise_features.png', dpi=300, bbox_inches='tight')
print("Pairwise feature plots saved as: clustering_pairwise_features.png")
plt.close()

# 5.3 Feature Distribution by Cluster (Box plots)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, feature in enumerate(features):
    ax = axes[idx]
    data_to_plot = [heads[heads["Cluster"] == i][feature].values for i in range(k_opt)]
    bp = ax.boxplot(data_to_plot, labels=[f'Cluster {i}' for i in range(k_opt)],
                    patch_artist=True, showmeans=True)
    
    # Color the boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel(feature, fontsize=11)
    ax.set_title(f'Distribution of {feature} by Cluster', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('clustering_feature_distributions.png', dpi=300, bbox_inches='tight')
print("Feature distribution plots saved as: clustering_feature_distributions.png")
plt.close()

# 5.4 Cluster Centers Comparison (Bar chart)
fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(features))
width = 0.2

for i in range(k_opt):
    offset = (i - k_opt/2 + 0.5) * width
    ax.bar(x + offset, centers[i], width, label=f'Cluster {i}', 
           color=colors[i], alpha=0.8, edgecolor='black', linewidth=1)

ax.set_xlabel('Features', fontsize=12)
ax.set_ylabel('Average Value (Unscaled)', fontsize=12)
ax.set_title('Cluster Centers Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(features, rotation=45, ha='right')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('clustering_centers_comparison.png', dpi=300, bbox_inches='tight')
print("Cluster centers comparison saved as: clustering_centers_comparison.png")
plt.close()

# 5.5 Cluster Size Distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart
cluster_counts = heads["Cluster"].value_counts().sort_index()
ax1.pie(cluster_counts.values, labels=[f'Cluster {i}' for i in cluster_counts.index],
        autopct='%1.1f%%', colors=colors, startangle=90, 
        textprops={'fontsize': 11})
ax1.set_title('Cluster Size Distribution (Pie Chart)', fontsize=13, fontweight='bold')

# Bar chart
bars = ax2.bar(range(k_opt), cluster_counts.values, color=colors, 
               alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_xlabel('Cluster', fontsize=12)
ax2.set_ylabel('Number of Observations', fontsize=12)
ax2.set_title('Cluster Size Distribution (Bar Chart)', fontsize=13, fontweight='bold')
ax2.set_xticks(range(k_opt))
ax2.set_xticklabels([f'Cluster {i}' for i in range(k_opt)])
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (bar, count) in enumerate(zip(bars, cluster_counts.values)):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{count:,}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('clustering_size_distribution.png', dpi=300, bbox_inches='tight')
print("Cluster size distribution saved as: clustering_size_distribution.png")
plt.close()

print("\nAll clustering visualizations completed!")
print("Generated files:")
print("  1. clustering_pca_visualization.png - 2D PCA projection")
print("  2. clustering_pairwise_features.png - Pairwise feature scatter plots")
print("  3. clustering_feature_distributions.png - Feature distributions by cluster")
print("  4. clustering_centers_comparison.png - Cluster centers comparison")
print("  5. clustering_size_distribution.png - Cluster size distribution")