import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

DATASET_PATH = "audiology+original/audiology.standardized.data"
COLUMNS = [
    "age_gt_60", "air", "airBoneGap", "ar_c", "ar_u", "bone",
    "boneAbnormal", "bser", "history_buzzing", "history_dizziness",
    "history_fluctuating", "history_fullness", "history_heredity",
    "history_nausea", "history_noise", "history_recruitment",
    "history_ringing", "history_roaring", "history_vomiting",
    "late_wave_poor", "m_at_2k", "m_cond_lt_1k", "m_gt_1k",
    "m_m_gt_2k", "m_m_sn", "m_m_sn_gt_1k", "m_m_sn_gt_2k",
    "m_m_sn_gt_500", "m_p_sn_gt_2k", "m_s_gt_500", "m_s_sn",
    "m_s_sn_gt_1k", "m_s_sn_gt_2k", "m_s_sn_gt_3k", "m_s_sn_gt_4k",
    "m_sn_2_3k", "m_sn_gt_1k", "m_sn_gt_2k", "m_sn_gt_3k",
    "m_sn_gt_4k", "m_sn_gt_500", "m_sn_gt_6k", "m_sn_lt_1k",
    "m_sn_lt_2k", "m_sn_lt_3k", "middle_wave_poor", "mod_gt_4k",
    "mod_mixed", "mod_s_mixed", "mod_s_sn_gt_500", "mod_sn",
    "mod_sn_gt_1k", "mod_sn_gt_2k", "mod_sn_gt_3k", "mod_sn_gt_4k",
    "mod_sn_gt_500", "notch_4k", "notch_at_4k", "o_ar_c", "o_ar_u",
    "s_sn_gt_1k", "s_sn_gt_2k", "s_sn_gt_4k", "speech",
    "static_normal", "tymp", "viith_nerve_signs", "wave_V_delayed",
    "waveform_ItoV_prolonged",
    "identifier", "class",
]

SENSORINEURAL_GROUP = [
    "possible_brainstem_disorder",
    "retrocochlear_unknown",
    "cochlear_noise_and_heredity",
    "cochlear_age_plus_poss_menieres",
    "poss_central",
    "acoustic_neuroma",
    "bells_palsy"
]

CONDUCTIVE_GROUP = [
    "otitis_media",
    "conductive_discontinuity"
]

MIXED_GROUP = [
    "mixed_cochlear_age_otitis_media",
    "mixed_cochlear_unk_ser_om",
    "mixed_poss_noise_om",
    "mixed_cochlear_age_s_om",
    "mixed_cochlear_unk_discontinuity",
    "mixed_cochlear_age_fixation",
    "mixed_poss_central_om"
]

def loading_csv(dataset_path: str, names:list):
    df = pd.read_csv(dataset_path, names=names, skipinitialspace=True)
    df.replace("?", "missing")

    df['class'] = df['class'].replace(SENSORINEURAL_GROUP, 'sensorineural_group')
    df['class'] = df['class'].replace(CONDUCTIVE_GROUP, 'conductive_group')
    df['class'] = df['class'].replace(MIXED_GROUP, 'mixed_group')
    return df

def train_test_data_splitter(dataframe: pd.DataFrame):
    X = dataframe.drop(["class", "identifier"], axis=1) # dataframe.iloc[:, :-1]
    y = dataframe["class"] # dataframe.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test

def main():
    df = loading_csv(DATASET_PATH, names=COLUMNS)
    X_train, X_test, y_train, y_test = train_test_data_splitter(df)

    preprocessor = ColumnTransformer(
        transformers=[
            ('categorical', OneHotEncoder(handle_unknown='ignore'), COLUMNS[:-2])
        ]
    )

    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('random_forest', RandomForestClassifier())
    ])
    model_pipeline.fit(X_train, y_train)
    y_pred = model_pipeline.predict(X_test)
    print("Classification report:", classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
