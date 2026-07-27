# Abdomen Core Dataset Download

Default target:

```powershell
D:\CT\abdomen_core
```

Expected datasets:

```text
MSD/Task03_Liver
MSD/Task07_Pancreas
KiTS23/kits23/dataset
```

Run from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\mmc_ct\scripts\download_abdomen_core_to_d_ct.ps1
```

Check the result:

```powershell
powershell -ExecutionPolicy Bypass -File .\mmc_ct\scripts\check_abdomen_core_layout.ps1
```

Useful partial runs:

```powershell
# Download only MSD Liver/Pancreas.
powershell -ExecutionPolicy Bypass -File .\mmc_ct\scripts\download_abdomen_core_to_d_ct.ps1 -SkipKiTS23

# Download only KiTS23.
powershell -ExecutionPolicy Bypass -File .\mmc_ct\scripts\download_abdomen_core_to_d_ct.ps1 -SkipMSD

# Keep MSD tar archives after extraction.
powershell -ExecutionPolicy Bypass -File .\mmc_ct\scripts\download_abdomen_core_to_d_ct.ps1 -KeepArchives
```

Disk budget:

```text
MSD Liver + MSD Pancreas: roughly 30 GB extracted.
KiTS23: roughly 95 GB.
Recommended free space: at least 170 GB, preferably 200 GB.
```

Notes:

- The MSD downloads use resumable `curl.exe -C -`.
- KiTS23 uses the official `neheller/kits23` downloader. It requires `git`, `python`, and network access to HuggingFace.
- If KiTS23 download fails because of HuggingFace/network access, rerun the script. The downloader should reuse existing files where possible.
