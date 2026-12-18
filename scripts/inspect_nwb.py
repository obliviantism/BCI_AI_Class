from pathlib import Path

from pynwb import NWBHDF5IO

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "raw" / "sub-01_ses-3_behavior+ecephys.nwb"

with NWBHDF5IO(path, mode="r", load_namespaces=True) as io:
    nwb = io.read()

    ecog = nwb.acquisition["ElectricalSeries"]
    print("脑电形状（采样点 × 通道）：", ecog.data.shape)
    print("采样率（Hz）：", ecog.rate)
    print("脑电起始时间（秒）：", ecog.starting_time)

    reaches = nwb.intervals["reaches"].to_dataframe()
    print("腕部运动事件数：", len(reaches))
    print(reaches[["start_time", "stop_time"]].head())