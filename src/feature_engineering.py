def feature_engineering(df):
    # Example 1: Study efficiency score
    df["study_efficiency"] = df["previous_grade"] / (df["study_time"] + 1)

    # Example 2: Attendance impact
    df["attendance_impact"] = df["previous_grade"] - df["absences"]

    return df