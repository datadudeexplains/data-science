import streamlit as st
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from matplotlib import pyplot as plt

# --- App Configuration ---
st.set_page_config(
    page_title="Interactive K-Means Clustering with Elbow Method",
    layout="wide",
    initial_sidebar_state="expanded",
)

## --- 1. Generate Data with 5 Natural Clusters ---
def generate_data():
    """Generates 80 data points belonging to 5 distinct clusters with varying sizes."""
    np.random.seed(42) # for reproducibility

    # Define cluster centers and standard deviations (to ensure distinctness)
    centers = [
        (10, 10),  # Cluster 1
        (5, 25),   # Cluster 2
        (20, 35),  # Cluster 3
        (35, 15),  # Cluster 4
        (40, 40)   # Cluster 5
    ]

    # Define varying cluster sizes (total N=80)
    # The counts are intentionally unequal: 10 + 25 + 15 + 20 + 10 = 80
    counts = [10, 25, 15, 20, 10]

    data = []
    
    for center, count in zip(centers, counts):
        # Generate data around the center with a small standard deviation (e.g., 3)
        x = np.random.normal(center[0], 3, count)
        y = np.random.normal(center[1], 3, count)
        data.append(np.column_stack((x, y)))

    # Combine all clusters into a single DataFrame
    df = pd.DataFrame(np.vstack(data), columns=['Feature 1', 'Feature 2'])
    
    return df

# Initialize data
df = generate_data()
X = df[['Feature 1', 'Feature 2']].values

# --- Title and Description ---
st.title("🗺️ Interactive K-Means Clustering App with Elbow Method")
st.markdown("Use the controls to analyze the clustering. The **Elbow Plot** below visualizes the optimal number of clusters.")

st.sidebar.header("Controls")

## --- 2. Create a Slider to Choose k and Run K-Means ---
# Get the number of clusters from the user
k_value = st.sidebar.slider(
    "1. Select the value of k for Visualization",
    min_value=2,
    max_value=10,
    value=5, # Default value set to the natural number of clusters
    step=1
)

# Run K-Means Clustering for the selected k
try:
    kmeans = KMeans(n_clusters=k_value, init='k-means++', random_state=42, n_init='auto')
    df['Cluster'] = kmeans.fit_predict(X)
    cluster_centers = kmeans.cluster_centers_
    total_wcss = kmeans.inertia_
    
except ValueError as e:
    st.error(f"Error running K-Means: {e}")
    st.stop()


# ----------------------------------------------------------------------
## --- NEW SECTION: Calculate and Plot Total WCSS for the Elbow Method ---
# ----------------------------------------------------------------------

st.markdown("---")
st.header("📉 Elbow Method: Optimal k Determination")

@st.cache_data
def calculate_wcss(data, max_k=10):
    """Calculates the Total WCSS for a range of k values."""
    wcss = []
    # Start at k=1, run up to max_k
    for i in range(1, max_k + 1):
        # Must turn off n_init warning for single k value calculation
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10 if i>1 else 1)
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)
    return wcss

# Calculate WCSS values
wcss_values = calculate_wcss(X, max_k=10)
k_range = range(1, 11)

# Create the Elbow Plot
fig_elbow, ax_elbow = plt.subplots(figsize=(8, 5))
ax_elbow.plot(k_range, wcss_values, marker='o', linestyle='-', color='b')
ax_elbow.set_title('Elbow Method: Total WCSS vs. Number of Clusters (k)', fontsize=14)
ax_elbow.set_xlabel('Number of Clusters (k)')
ax_elbow.set_ylabel('Total WCSS (Inertia)')
ax_elbow.grid(True, linestyle='--', alpha=0.6)

# Highlight the selected k-value on the plot
if 1 <= k_value <= 10:
    ax_elbow.scatter(k_value, wcss_values[k_value-1], color='red', s=100, label=f'Current k={k_value}')
    ax_elbow.legend()

# Display the plot
st.pyplot(fig_elbow)
st.markdown("The 'elbow' where the line bends significantly indicates the optimal number of clusters. For this data, it should be near **k=5**.")

st.markdown("---")


# --- Display Results (Side-by-Side) ---

col1, col2 = st.columns(2)

with col1:
    ### Plot the Clusters with Contours
    st.header(f"Cluster Visualization ($k = {k_value}$)")
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # --- Generate Contours (Decision Boundaries) ---
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.1),
        np.arange(y_min, y_max, 0.1)
    )
    Z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot the filled contours
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.get_cmap('Spectral', k_value))
    ax.contour(xx, yy, Z, colors='k', linewidths=0.7)
    
    # Scatter plot for data points, colored by their assigned cluster
    for i in range(k_value):
        cluster_data = df[df['Cluster'] == i]
        ax.scatter(
            cluster_data['Feature 1'],
            cluster_data['Feature 2'],
            label=f'Cluster {i}',
            alpha=0.8,
            s=50
        )
    
    # Plot the cluster centers
    ax.scatter(
        cluster_centers[:, 0],
        cluster_centers[:, 1],
        marker='X',
        s=200,
        color='black',
        label='Centroids'
    )
    
    ax.set_title(f'K-Means Clustering with k={k_value} (Voronoi Contours)', fontsize=14)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    ax.grid(True, linestyle='--', alpha=0.6)
    
    st.pyplot(fig)
    
with col2:
    st.header("Cluster Statistics")
    st.markdown(f"**Total WCSS (Inertia) for k={k_value}:** **{total_wcss:,.2f}**")
    
    # --- 3. Calculate and Display Element Count and WCSS per Cluster ---
    cluster_stats = []
    
    for i in range(k_value):
        cluster_data = df[df['Cluster'] == i]
        
        # Calculate N (Number of elements)
        n_elements = len(cluster_data)
        
        # Calculate WCSS for the current cluster
        center = cluster_centers[i]
        distances = np.sum((cluster_data[['Feature 1', 'Feature 2']] - center) ** 2, axis=1)
        wcss_cluster = np.sum(distances)
        
        cluster_stats.append({
            'Cluster ID': i,
            'Elements (N)': n_elements,
            'WCSS (Cluster Inertia)': f"{wcss_cluster:,.2f}", 
        })

    # Create a DataFrame for cleaner display
    stats_df = pd.DataFrame(cluster_stats).set_index('Cluster ID')
    
    # Display the table
    st.dataframe(stats_df, use_container_width=True)
    
    # Additional section for data description
    st.markdown("---")
    st.subheader("Data Description (First 5 Rows)")
    st.write(f"Total Data Points: **{len(df)}**")
    st.dataframe(df.head(5), use_container_width=True)
