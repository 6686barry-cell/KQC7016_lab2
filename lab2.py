import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def perform_eda():
    # ---------------------------------------------------------
    # Phase 1: Data Discovery & Loading
    # ---------------------------------------------------------
    print("Loading dataset...")
    try:
        # Load the CSV file into a Pandas DataFrame
        df = pd.read_csv('WorldEnergy.csv')
        print("[SUCCESS] Dataset loaded successfully!\n")
    except FileNotFoundError:
        print("[ERROR] WorldEnergy.csv not found. Please check the file location.")
        return

    # ---------------------------------------------------------
    # Phase 2: Basic Data Exploration (Descriptive Analytics)
    # ---------------------------------------------------------
    print("--- Basic Dataset Information ---")
    # df.info() shows column names, non-null counts, and data types
    print(df.info())

    print("\n--- Missing Values Check ---")
    # Check the top 5 columns with missing values to understand data quality
    missing_values = df.isnull().sum().sort_values(ascending=False).head(5)
    print(missing_values)

    # ---------------------------------------------------------
    # Phase 3: Data Visualization (Plotting meaningful graphs)
    # ---------------------------------------------------------
    print("\nGenerating and saving visualizations...")
    sns.set_theme(style="whitegrid")  # Set the aesthetic style of the plots

    # Graph 1: Bar Chart - Top 10 Countries by Coal Production
    # This visualizes categorical comparison
    plt.figure(figsize=(12, 6))
    # Group by country, sum the coal production, sort, and get top 10
    top_coal = df.groupby('country')['coal_production'].sum().sort_values(ascending=False).head(10)
    # Remove 'World' or regional aggregates if necessary, but we'll plot raw top 10 here
    # 把 y 赋值给 hue，并设置 legend=False，这是目前最标准的写法
    sns.barplot(x=top_coal.values, y=top_coal.index, hue=top_coal.index, palette="viridis", legend=False)
    plt.title('Top 10 Regions by Total Coal Production', fontsize=14)
    plt.xlabel('Total Coal Production')
    plt.ylabel('Country / Region')
    plt.tight_layout()
    plt.savefig('graph1_coal_production.png')  # Save the graph for the lab report
    plt.close()

    # Graph 2: Line Plot - Global Energy Consumption Trend Over Time
    # This visualizes time-series data
    plt.figure(figsize=(10, 5))
    # Filter data for the entire world
    world_data = df[df['country'] == 'World']
    sns.lineplot(data=world_data, x='year', y='primary_energy_consumption', color='red', marker='o')
    plt.title('Global Primary Energy Consumption Trend', fontsize=14)
    plt.xlabel('Year')
    plt.ylabel('Primary Energy Consumption')
    plt.tight_layout()
    plt.savefig('graph2_energy_trend.png')
    plt.close()

    # Graph 3: Correlation Heatmap
    # This identifies relationships between numeric variables (Diagnostic Analytics)
    plt.figure(figsize=(10, 8))
    # Select only numeric columns for correlation (e.g., energy, GDP, population)
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    # Compute correlation matrix for the first 10 numeric columns to avoid clutter
    corr_matrix = numeric_df.iloc[:, :10].corr()
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', linewidths=0.5)
    plt.title('Correlation Heatmap of Key Energy Variables', fontsize=14)
    plt.tight_layout()
    plt.savefig('graph3_correlation.png')
    plt.close()

    print("[SUCCESS] EDA complete. 3 graphs have been saved to your project folder.")


if __name__ == "__main__":
    perform_eda()