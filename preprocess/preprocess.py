import pandas as pd



class Preprocessor:
    def __init__(self, dataframe):
        self.df = dataframe.copy()

    def preprocess(self):

        self.df.fillna(method="ffill", inplace=True)

        # Convert timestamp to datetime
        if "timestamp" in self.df.columns:
            self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])

    def chunk_table_rows(self, table_name, chunk_size=2):
        """
        Split a table into row chunks and convert each chunk into text.

        Returns:
            chunks -> list of dictionaries
        """

        chunks = []

        # column headers
        headers = " | ".join(self.df.columns)
        for start in range(0, len(self.df), chunk_size):

            end = min(start + chunk_size, len(self.df))
            # select chunk rows
            chunk_df = self.df.iloc[start:end]

            # build text
            chunk_text = f"[Table] {table_name}\n"
            chunk_text += f"[Headers] {headers}\n"

            chunks = []

            for _, row in chunk_df.iterrows():
                chunk = " | ".join([f"{col}: {row[col]}" for col in chunk_df.columns])
                chunks.append(chunk)

            print(chunks)

            chunks.append(chunk_text)

        return chunks