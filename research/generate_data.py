import numpy as np
import pandas as pd

def generate_fitness_dataset(num_samples=500, random_seed=42):
    np.random.seed(random_seed)

    # 1. Generate core independent features
    age = np.random.randint(18, 60, size=num_samples)
    weight = np.random.uniform(50, 110, size=num_samples).round(1)  # KG
    height = np.random.uniform(150, 195, size=num_samples).round(1)  # CM

    # Training styles: 0 = Cardio, 1 = Hypertrophy, 2 = Strength
    training_style_encoded = np.random.choice([0, 1, 2], size=num_samples)

    # Active hours per week (correlated slightly with training style)
    active_hours = np.random.uniform(2, 14, size=num_samples).round(1)

    # 2. Generate Target 1: Maintenance Calories (Continuous variable for Regression)
    # Base Metabolic Rate approximation + activity multiplier + noise
    base_calories = 10 * weight + 6.25 * height - 5 * age
    activity_modifier = active_hours * 45
    style_modifier = np.where(
        training_style_encoded == 1,
        200,
        np.where(training_style_encoded == 2, 100, 0),
    )
    random_noise = np.random.normal(0, 75, size=num_samples)

    maintenance_calories = (
            base_calories + activity_modifier + style_modifier + random_noise
    )
    maintenance_calories = np.round(maintenance_calories).astype(int)

    # 3. Generate Target 2: Fitness Tier (Categorical variable for Classification)
    # Let's base this on a combination of training intensity (active hours)
    fitness_tier = []
    for hours in active_hours:
        if hours < 5:
            fitness_tier.append("Beginner")
        elif hours >= 5 and hours < 10:
            fitness_tier.append("Intermediate")
        else:
            fitness_tier.append("Advanced")

    # Map back training style to readable text for the raw dataset
    style_mapping = {0: "Cardio", 1: "Hypertrophy", 2: "Strength"}
    training_style = [style_mapping[idx] for idx in training_style_encoded]

    # 4. Construct DataFrame
    df = pd.DataFrame(
        {
            "Age": age,
            "Body_Weight_KG": weight,
            "Height_CM": height,
            "Active_Hours_Per_Week": active_hours,
            "Training_Style": training_style,
            "Maintenance_Calories": maintenance_calories,
            "Fitness_Tier": fitness_tier,
        }
    )

    return df


if __name__ == "__main__":
    # Generate the dataset
    fitness_df = generate_fitness_dataset(num_samples=500)

    # Save to CSV for our pipeline
    dataset_path = "fitness_dataset.csv"
    fitness_df.to_csv(dataset_path, index=False)

    print(f"✅ Success! Dataset created and saved to '{dataset_path}'")
    print("\n📊 First 5 rows of your training data:")
    print(fitness_df.head())

    print("\n🔍 Data Summary Information:")
    print(fitness_df.info())
