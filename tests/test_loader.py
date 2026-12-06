import pandas as pd

from mwtrader.data.loader import load_csv, load_dir, quality_report

HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A,PSCH,PSCD,PSCA,B365>2.5,B365<2.5,PC>2.5,PC<2.5"


def _write(path, header, rows, bom=False):
    text = header + "\n" + "\n".join(rows) + "\n"
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("latin-1"))


def test_bom_and_short_dates(tmp_path):
    f = tmp_path / "E0_1213.csv"
    _write(f, HEADER, ["E0,18/08/12,Arsenal,Sunderland,0,0,1.25,5.5,13,1.27,5.6,12.5,1.8,2.0,1.85,2.05"], bom=True)
    df = load_csv(f, season="1213", league="E0")
    assert df["date"].iloc[0] == pd.Timestamp("2012-08-18")
    assert df["league"].iloc[0] == "E0"
    assert df["close_h"].iloc[0] == 1.27


def test_long_dates_and_fallback_columns(tmp_path):
    f = tmp_path / "SP1_2324.csv"
    _write(f, "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,AvgH,AvgD,AvgA,AvgCH,AvgCD,AvgCA",
           ["SP1,11/08/2023,18:30,Almeria,Vallecano,0,2,2.4,3.3,3.0,2.5,3.3,2.9"])
    df = load_csv(f, season="2324", league="SP1")
    assert df["date"].iloc[0] == pd.Timestamp("2023-08-11")
    assert df["dec_h"].iloc[0] == 2.4 and df["close_a"].iloc[0] == 2.9


def test_load_dir_skips_broken_file(tmp_path):
    _write(tmp_path / "E0_1213.csv", HEADER, ["E0,18/08/12,A,B,1,0,2,3,4,2,3,4,2,2,2,2"])
    (tmp_path / "E0_1314.csv").write_text("garbage\n1\n")
    df = load_dir(tmp_path)
    assert len(df) == 1
    assert not quality_report(df).empty
