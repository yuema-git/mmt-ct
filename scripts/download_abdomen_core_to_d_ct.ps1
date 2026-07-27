param(
    [string]$Root = "D:\CT\abdomen_core",
    [switch]$SkipMSD,
    [switch]$SkipKiTS23,
    [switch]$NoExtract,
    [switch]$KeepArchives
)

$ErrorActionPreference = "Stop"

function New-Dir($Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Download-File($Url, $OutputPath) {
    New-Dir (Split-Path -Parent $OutputPath)
    if (Test-Path -LiteralPath $OutputPath) {
        Write-Host "[download] Resuming $OutputPath"
    } else {
        Write-Host "[download] $Url"
    }
    & curl.exe -L -C - --retry 5 --retry-delay 10 -o $OutputPath $Url
    if ($LASTEXITCODE -ne 0) {
        throw "curl failed for $Url"
    }
}

function Expand-Tar($TarPath, $Destination) {
    if ($NoExtract) {
        Write-Host "[extract] skipped: $TarPath"
        return
    }
    New-Dir $Destination
    Write-Host "[extract] $TarPath -> $Destination"
    & tar.exe -xf $TarPath -C $Destination
    if ($LASTEXITCODE -ne 0) {
        throw "tar failed for $TarPath"
    }
}

Write-Host "[root] $Root"
New-Dir $Root

$MsdRoot = Join-Path $Root "MSD"
$KitsRoot = Join-Path $Root "KiTS23"
New-Dir $MsdRoot
New-Dir $KitsRoot

if (-not $SkipMSD) {
    $LiverTar = Join-Path $MsdRoot "Task03_Liver.tar"
    $PancreasTar = Join-Path $MsdRoot "Task07_Pancreas.tar"

    Download-File `
        "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar" `
        $LiverTar
    Download-File `
        "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task07_Pancreas.tar" `
        $PancreasTar

    Expand-Tar $LiverTar $MsdRoot
    Expand-Tar $PancreasTar $MsdRoot

    if (-not $KeepArchives -and -not $NoExtract) {
        Write-Host "[cleanup] removing MSD tar files"
        Remove-Item -LiteralPath $LiverTar, $PancreasTar -Force
    }
}

if (-not $SkipKiTS23) {
    $RepoPath = Join-Path $KitsRoot "kits23"
    if (-not (Test-Path -LiteralPath $RepoPath)) {
        Write-Host "[git] cloning KiTS23 downloader"
        & git clone https://github.com/neheller/kits23.git $RepoPath
        if ($LASTEXITCODE -ne 0) {
            throw "git clone failed for KiTS23"
        }
    } else {
        Write-Host "[git] KiTS23 repo already exists: $RepoPath"
    }

    Write-Host "[python] installing KiTS23 downloader package"
    & python -m pip install -e $RepoPath
    if ($LASTEXITCODE -ne 0) {
        throw "pip install -e kits23 failed"
    }

    Write-Host "[kits23] downloading dataset into repo dataset/ directory"
    Push-Location $RepoPath
    try {
        & kits23_download_data
        if ($LASTEXITCODE -ne 0) {
            throw "kits23_download_data failed"
        }
    } finally {
        Pop-Location
    }
}

Write-Host ""
Write-Host "[done] expected layout:"
Write-Host "  $MsdRoot\Task03_Liver"
Write-Host "  $MsdRoot\Task07_Pancreas"
Write-Host "  $KitsRoot\kits23\dataset"
Write-Host ""
Write-Host "[check]"
Write-Host "  Get-ChildItem -Recurse -Filter *.nii.gz $Root | Measure-Object"
Write-Host "  Get-ChildItem $Root -Directory"
