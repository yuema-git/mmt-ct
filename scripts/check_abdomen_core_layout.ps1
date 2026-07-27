param(
    [string]$Root = "D:\CT\abdomen_core"
)

$ErrorActionPreference = "Stop"

$paths = @(
    (Join-Path $Root "MSD\Task03_Liver"),
    (Join-Path $Root "MSD\Task07_Pancreas"),
    (Join-Path $Root "KiTS23\kits23\dataset")
)

foreach ($p in $paths) {
    if (Test-Path -LiteralPath $p) {
        $niiCount = (Get-ChildItem -LiteralPath $p -Recurse -Filter "*.nii.gz" | Measure-Object).Count
        $size = (Get-ChildItem -LiteralPath $p -Recurse -File | Measure-Object Length -Sum).Sum
        $gb = [Math]::Round($size / 1GB, 2)
        Write-Host "[ok] $p"
        Write-Host "     nii.gz files: $niiCount"
        Write-Host "     size GB: $gb"
    } else {
        Write-Host "[missing] $p"
    }
}
