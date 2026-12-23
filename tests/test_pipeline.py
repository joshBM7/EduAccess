from eduaccess.data import CAT, NUM, TARGET, build_dataset


def test_dataset_shape_and_target(workspace):
    df = build_dataset(workspace["data"])
    assert set(NUM + CAT + [TARGET]) <= set(df.columns)
    assert set(df[TARGET].unique()) == {0, 1}
    assert df[NUM[:3]].isna().sum().sum() == 0          # clics / tentatives sans NaN


def test_no_future_leakage(workspace):
    early = build_dataset(workspace["data"], early_days=30)["total_clicks"].sum()
    late = build_dataset(workspace["data"], early_days=250)["total_clicks"].sum()
    assert early < late


def test_model_beats_baseline(workspace):
    m = workspace["metrics"]
    assert m["cv_f1"][m["selected_model"]] > m["cv_f1"]["baseline"]
    assert m["test"]["roc_auc"] > 0.6
