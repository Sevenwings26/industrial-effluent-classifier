# python -m ipykernel install --user --name=venv_name

# import 
import pandas as pd
from schema import ChemicalSensorData

# read data
def load_data(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    return df

df = load_data(r'data\water_potability_cleaned.csv')
print(f"Shape: {df.shape}")
print(f"Info: {df.info()}")
print(f"Info: {df.head(5)}")

# map daa to schema
def map_to_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df[['ph', 'Conductivity', 'Solids', 'Turbidity']].copy()

    # Rename to match schema
    df.columns = ['ph_level', 'conductivity', 'tds', 'turbidity']

    # Validate using Pydantic
    validated_rows = []
    for _, row in df.iterrows():
        try:
            obj = ChemicalSensorData(**row.to_dict())
            validated_rows.append(obj.dict())
        except Exception as e:
            print("Validation error:", e)

    return pd.DataFrame(validated_rows)

