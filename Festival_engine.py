import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "Festival_calender.csv")

def load_festival_calendar(year):

    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    date_column = f"Date_{year}"

    if date_column not in df.columns:
        raise ValueError(f"No festival data available for year {year}")

    impact_mapping = {
        "lohri": 15,
        "makar sankranti": 15,
        "republic day": 10,
        "maha shivratri": 20,
        "holi": 20,
        "gudi padwa": 20,
        "eid al-fitr": 20,
        "Bakrid":20,
        "ram navami": 20,
        "Shravan somwar 1st": 25,
        "Shravan somwar 2nd": 25,
        "Shravan somwar 3rd": 25,
        "Shravan somwar 4th": 25,
        "nag panchami": 20,
        "janmashtami": 20,
        "ganesh chaturthi 1": 18,
        "ganesh chaturthi 2": 20,
        "ganesh chaturthi 3": 22,
        "ganesh chaturthi": 25,
        "ganesh chaturthi 4": 23,
        "ganesh chaturthi 5": 21,
        "ganesh chaturthi 6": 20,
        "ganesh chaturthi 7": 17,
        "navratri 1": 10,
        "navratri 2": 12,
        "navratri 3": 14,
        "navratri 4": 16,
        "navratri 5": 18,
        "navratri 6": 20,
        "navratri 7": 22,
        "navratri 8": 24,
        "navratri": 25,
        "dussehra": 20,
        "karva chauth": 20,
        "diwali 1": 20,
        "diwali 2": 20,
        "diwali 3": 20,
        "diwali": 25,
        "diwali 4": 20,
        "diwali 5": 20,
        "diwali 6": 20,
        "christmas eve":25,
        "christmas": 25
    }

    festival_dict = {}

    for _, row in df.iterrows():

        festival_name = str(row["Festival_Name"]).strip()
        festival_date = pd.to_datetime(
            row[date_column],
            format="%d-%m-%Y",
            errors="coerce"
        )

        if pd.isna(festival_date):
            continue

        date_str = str(festival_date.date())
        festival_name_lower = festival_name.lower()

        impact = 15

        for key, value in impact_mapping.items():
            if key in festival_name_lower:
                impact = value
                break

        festival_dict[date_str] = (festival_name, impact)

    return festival_dict