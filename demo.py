from pipeline.pipe import Pipeline
import pandas as pd

if __name__ == "__main__":
    # Sample DataFrame
    data = {
        "Name": ["Alice", "Bob", "Charlie", "David", "Eve"],
        "Age": [25, 30, 35, 40, 45],
        "City": ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"]
    }
    df = pd.DataFrame(data)

    # Initialize the pipeline with the DataFrame
    pipeline = Pipeline(dataframe=df)

    # Run the pipeline with a user query
    user_query = "What is the average age of people in the dataset?"
    response = pipeline.run(user_query)
    
    print("AI Agent Response:", response)