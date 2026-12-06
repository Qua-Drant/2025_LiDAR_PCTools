param(
    [string]$Version = "v1.0.0",
    [string]$OutputDir = "",
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path (Split-Path -Parent $RepoRoot) "releases"
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$OutputDir = (Resolve-Path $OutputDir).Path

function Find-MSBuild {
    $cmd = Get-Command msbuild -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $found = & $vswhere -latest -requires Microsoft.Component.MSBuild -find "MSBuild\**\Bin\MSBuild.exe" | Select-Object -First 1
        if ($found -and (Test-Path $found)) { return $found }
    }
    foreach ($candidate in @(
        "C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\MSBuild\Current\Bin\MSBuild.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe"
    )) {
        if (Test-Path $candidate) { return $candidate }
    }
    throw "MSBuild.exe not found."
}

function Test-DebugCrtImport {
    param([string]$FilePath)
    $bytes = [System.IO.File]::ReadAllBytes($FilePath)
    $ascii = [System.Text.Encoding]::ASCII.GetString($bytes).ToLowerInvariant()
    foreach ($dbgDll in @("vcruntime140d.dll", "msvcp140d.dll", "ucrtbased.dll")) {
        if ($ascii.Contains($dbgDll)) {
            return $dbgDll
        }
    }
    return $null
}

$TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("pctools_pkg_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
$BuildDir = Join-Path $TempRoot "build-rel"
$StageRoot = Join-Path $TempRoot "stage"
$PkgName = "2025_LiDAR_PCTools-$Version-win-x64"
$PkgDir = Join-Path $StageRoot $PkgName
New-Item -ItemType Directory -Force -Path $BuildDir, $PkgDir | Out-Null

try {
    $msbuild = Find-MSBuild
    Write-Host "[1/5] Building Release|x64 via: $msbuild"
    $buildLog = Join-Path $TempRoot "msbuild_Release.log"
    Push-Location $RepoRoot
    try {
        & $msbuild "src/src.sln" -m -nologo -v:m -p:Configuration=Release -p:Platform=x64 "-p:OutDir=$BuildDir\" > $buildLog 2>&1
        $msbExit = $LASTEXITCODE
    } finally {
        Remove-Item -Recurse -Force (Join-Path $RepoRoot "src\*\x64") -ErrorAction SilentlyContinue
        Pop-Location
    }
    if ($msbExit -ne 0) {
        Get-Content $buildLog | Select-Object -Last 40 | Write-Host
        throw "MSBuild Release|x64 failed with exit code $msbExit"
    }
    $c4828 = (Select-String -Path $buildLog -Pattern "C4828").Count
    if ($c4828 -ne 0) {
        throw "Expected 0 C4828 warnings, got $c4828"
    }

    $expectedModules = @(
        "GroundMorphFilter.exe",
        "IOandVisualization.exe",
        "NoiseFilter.exe",
        "NormalCalculation.exe",
        "PCRegistration.exe",
        "Segmentation.exe",
        "SingleTreeSegmentation.exe",
        "TreeDetectionEvaluation.exe"
    )
    foreach ($exeName in $expectedModules) {
        $srcExe = Join-Path $BuildDir $exeName
        if (-not (Test-Path $srcExe)) {
            throw "Missing built executable: $exeName"
        }
        $badImport = Test-DebugCrtImport $srcExe
        if ($null -ne $badImport) {
            throw "$exeName unexpectedly imports Debug CRT ($badImport)"
        }
        Copy-Item -Path $srcExe -Destination (Join-Path $PkgDir $exeName)
    }

    Write-Host "[2/5] Filtering Release DLLs and verifying zero Debug CRT imports..."
    $binDir = Join-Path $RepoRoot "bin"
    $allDlls = Get-ChildItem -Path $binDir -Filter "*.dll" -File
    if ($allDlls.Count -ne 280) {
        throw "Expected 280 DLLs in bin/, found $($allDlls.Count)"
    }

    $relDllCount = 0
    foreach ($dll in $allDlls) {
        $n = $dll.Name
        $isDebugName = ($n -match '_d\.dll$') -or
                       ($n -match '-gd-') -or
                       ($n -match '-debug\.dll$') -or
                       ($n -ieq 'opencv_world3413d.dll') -or
                       ($n -match '^pcl_.*d\.dll$')
        if ($isDebugName) { continue }

        $badImport = Test-DebugCrtImport $dll.FullName
        if ($null -ne $badImport) {
            throw "Selected DLL $n unexpectedly imports Debug CRT ($badImport)"
        }
        Copy-Item -Path $dll.FullName -Destination (Join-Path $PkgDir $n)
        $relDllCount++
    }
    if ($relDllCount -ne 140) {
        throw "Expected 140 Release DLLs, selected $relDllCount"
    }

    foreach ($doc in @("LICENSE", "THIRD_PARTY_NOTICES.md", "Readme.md")) {
        $docPath = Join-Path $RepoRoot $doc
        if (-not (Test-Path $docPath)) {
            throw "Missing required document: $doc"
        }
        Copy-Item -Path $docPath -Destination (Join-Path $PkgDir $doc)
    }

    Write-Host "[3/5] Creating zip archive and SHA256..."
    $ZipPath = Join-Path $OutputDir "$PkgName.zip"
    $ShaPath = "$ZipPath.sha256"
    if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
    if (Test-Path $ShaPath) { Remove-Item -Force $ShaPath }

    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $StageRoot,
        $ZipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false
    )

    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($ZipPath)
    try {
        $hashBytes = $sha256.ComputeHash($stream)
    } finally {
        $stream.Dispose()
        $sha256.Dispose()
    }
    $hashHex = ([System.BitConverter]::ToString($hashBytes) -replace "-", "").ToLowerInvariant()
    [System.IO.File]::WriteAllText($ShaPath, "$hashHex  $PkgName.zip`n", (New-Object System.Text.UTF8Encoding($false)))

    $zipSizeMB = [Math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
    Write-Host "Created: $ZipPath ($zipSizeMB MB)"
    Write-Host "SHA256 : $hashHex"

    if (-not $SkipVerify) {
        Write-Host "[4/5] Extracting archive to an isolated blank directory outside repo..."
        $VerifyDir = Join-Path $TempRoot "verify-blank"
        [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $VerifyDir)
        $ExtractedApp = Join-Path $VerifyDir $PkgName

        $extExes = Get-ChildItem -Path $ExtractedApp -Filter "*.exe" -File
        $extDlls = Get-ChildItem -Path $ExtractedApp -Filter "*.dll" -File
        $extDbg  = Get-ChildItem -Path $ExtractedApp -File | Where-Object { $_.Name -match '(-gd\.exe|_d\.dll|-gd-|-debug\.dll)$' }
        if ($extExes.Count -ne 8 -or $extDlls.Count -ne 140 -or $extDbg.Count -ne 0) {
            throw "Extracted archive inventory mismatch: exes=$($extExes.Count), dlls=$($extDlls.Count), dbg=$($extDbg.Count)"
        }

        Write-Host "[5/5] Running standalone 8-module smoke & quantitative tests on extracted zip..."
        & pwsh -NoProfile -File (Join-Path $RepoRoot "tests\smoke.ps1") -BinDir $ExtractedApp -Standalone
        if ($LASTEXITCODE -ne 0) {
            throw "Standalone smoke verification on extracted zip failed with exit code $LASTEXITCODE"
        }
    }

    Write-Host "Release package verified successfully."
} finally {
    Remove-Item -Recurse -Force $TempRoot -ErrorAction SilentlyContinue
}
