param(
    [string]$BinDir = "",
    [string]$ExeSuffix = "",
    [int]$TimeoutSec = 60,
    [string]$WorkDir = "",
    [switch]$Standalone
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DllDir = Join-Path $RepoRoot "bin"
if ([string]::IsNullOrWhiteSpace($BinDir)) {
    $BinDir = $DllDir
} else {
    $BinDir = (Resolve-Path $BinDir).Path
}
if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pctools_smoke_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
}

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$DataDir = Join-Path $WorkDir "data"
$OutDir = Join-Path $WorkDir "out"
$SpaceDir = Join-Path $WorkDir "dir with space"
New-Item -ItemType Directory -Force -Path $DataDir, $OutDir, $SpaceDir | Out-Null

if ($Standalone) {
    $env:PATH = "$BinDir;$env:PATH"
} else {
    $env:PATH = "$BinDir;$DllDir;$env:PATH"
}

$MakeScript = Join-Path $RepoRoot "tools\make_synthetic.py"
& python $MakeScript $DataDir
if ($LASTEXITCODE -ne 0) {
    throw "make_synthetic.py failed with exit code $LASTEXITCODE"
}

$script:Failures = New-Object System.Collections.Generic.List[string]
$script:Passed = 0

function Record-Check {
    param([string]$Name, [bool]$Ok, [string]$Detail = "")
    if ($Ok) {
        $script:Passed++
        Write-Host "[PASS] $Name $Detail"
    } else {
        $msg = "[FAIL] $Name $Detail"
        $script:Failures.Add($msg)
        Write-Host $msg
    }
}

function Invoke-Exe {
    param(
        [string]$Module,
        [string[]]$Arguments = @(),
        [string]$StdinText = $null,
        [int]$Timeout = $TimeoutSec
    )
    $exePath = Join-Path $BinDir ($Module + $ExeSuffix + ".exe")
    if (-not (Test-Path $exePath)) {
        return [pscustomobject]@{
            ExitCode = -999
            TimedOut = $false
            Stdout   = ""
            Stderr   = "Executable not found: $exePath"
        }
    }

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exePath
    $psi.WorkingDirectory = $OutDir
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    if ($PSVersionTable.PSVersion.Major -ge 7 -and $null -ne $psi.ArgumentList) {
        foreach ($a in $Arguments) {
            [void]$psi.ArgumentList.Add($a)
        }
    } else {
        $escaped = foreach ($a in $Arguments) {
            if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
        }
        $psi.Arguments = ($escaped -join " ")
    }

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()

    if ($null -ne $StdinText) {
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        $bytes = $utf8NoBom.GetBytes($StdinText)
        $proc.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
    }
    $proc.StandardInput.Close()

    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()

    $finished = $proc.WaitForExit($Timeout * 1000)
    if (-not $finished) {
        try { $proc.Kill() } catch {}
        $proc.WaitForExit(2000) | Out-Null
        return [pscustomobject]@{
            ExitCode = -998
            TimedOut = $true
            Stdout   = ""
            Stderr   = "Timed out after ${Timeout}s"
        }
    }
    $proc.WaitForExit()
    return [pscustomobject]@{
        ExitCode = $proc.ExitCode
        TimedOut = $false
        Stdout   = $outTask.GetAwaiter().GetResult()
        Stderr   = $errTask.GetAwaiter().GetResult()
    }
}

Write-Host "=== 1. IOandVisualization (CLI las2pcd / pcd2txt + interactive fallback) ==="
$lasIn = Join-Path $DataDir "forest.las"
$pcdFromLas = Join-Path $OutDir "from_las.pcd"
$txtFromLas = Join-Path $OutDir "from_las.txt"
$r1 = Invoke-Exe "IOandVisualization" @("las2pcd", $lasIn, $pcdFromLas)
Record-Check "IOandVisualization CLI las2pcd" ((-not $r1.TimedOut) -and $r1.ExitCode -eq 0 -and (Test-Path $pcdFromLas)) "rc=$($r1.ExitCode)"

$r2 = Invoke-Exe "IOandVisualization" @("pcd2txt", $pcdFromLas, $txtFromLas, "intensity")
$txtCount = if (Test-Path $txtFromLas) { (Get-Content $txtFromLas).Count } else { 0 }
Record-Check "IOandVisualization CLI pcd2txt" ((-not $r2.TimedOut) -and $r2.ExitCode -eq 0 -and $txtCount -eq 12400) "rc=$($r2.ExitCode), lines=$txtCount"

$pcdPipe = Join-Path $SpaceDir "pipe las.pcd"
$txtPipe = Join-Path $SpaceDir "pipe las.txt"
$ioStdin = ($lasIn, $pcdPipe, $txtPipe, "2", "n" -join "`n") + "`n"
$rIoPipe = Invoke-Exe "IOandVisualization" @() -StdinText $ioStdin
$pipeCount = if (Test-Path $txtPipe) { (Get-Content $txtPipe).Count } else { 0 }
Record-Check "IOandVisualization interactive pipe (with spaces)" ((-not $rIoPipe.TimedOut) -and $rIoPipe.ExitCode -eq 0 -and $pipeCount -eq 12400) "rc=$($rIoPipe.ExitCode), lines=$pipeCount"

Write-Host "=== 2. GroundMorphFilter (CLI + stepped platform extremum) ==="
$forestPcd = Join-Path $DataDir "forest.pcd"
$groundPcd = Join-Path $OutDir "ground.pcd"
$nongroundPcd = Join-Path $OutDir "nonground.pcd"
$rGmf = Invoke-Exe "GroundMorphFilter" @($forestPcd, $groundPcd, $nongroundPcd)
Record-Check "GroundMorphFilter CLI exit 0" ((-not $rGmf.TimedOut) -and $rGmf.ExitCode -eq 0 -and (Test-Path $groundPcd) -and (Test-Path $nongroundPcd)) "rc=$($rGmf.ExitCode)"

$platPcd = Join-Path $DataDir "platform_ground.pcd"
$platGroundPcd = Join-Path $OutDir "plat_ground.pcd"
$platNongroundPcd = Join-Path $OutDir "plat_nonground.pcd"
$rGmfPlat = Invoke-Exe "GroundMorphFilter" @($platPcd, $platGroundPcd, $platNongroundPcd)
Record-Check "GroundMorphFilter CLI stepped platform" ((-not $rGmfPlat.TimedOut) -and $rGmfPlat.ExitCode -eq 0 -and (Test-Path $platGroundPcd) -and (Test-Path $platNongroundPcd)) "rc=$($rGmfPlat.ExitCode)"

Write-Host "=== 3. NoiseFilter (CLI float mult + radius search + interactive fallback) ==="
$noisyPcd = Join-Path $DataDir "forest_noisy.pcd"
$denoisedKnn = Join-Path $OutDir "denoised_knn.pcd"
$denoisedRad = Join-Path $OutDir "denoised_rad.pcd"
$denoisedPipe = Join-Path $SpaceDir "denoised pipe.pcd"
$rNfKnn = Invoke-Exe "NoiseFilter" @($noisyPcd, $denoisedKnn, "10", "1.5")
Record-Check "NoiseFilter CLI KNN (mult=1.5)" ((-not $rNfKnn.TimedOut) -and $rNfKnn.ExitCode -eq 0 -and (Test-Path $denoisedKnn)) "rc=$($rNfKnn.ExitCode)"

$rNfRad = Invoke-Exe "NoiseFilter" @($noisyPcd, $denoisedRad, "10", "1.5", "--index", "octree", "--search", "radius", "--radius", "1.0")
Record-Check "NoiseFilter CLI Octree+Radius" ((-not $rNfRad.TimedOut) -and $rNfRad.ExitCode -eq 0 -and (Test-Path $denoisedRad)) "rc=$($rNfRad.ExitCode)"

$nfStdin = ($noisyPcd, "10", "1.5", "1", "1", $denoisedPipe, "n" -join "`n") + "`n"
$rNfPipe = Invoke-Exe "NoiseFilter" @() -StdinText $nfStdin
Record-Check "NoiseFilter interactive pipe" ((-not $rNfPipe.TimedOut) -and $rNfPipe.ExitCode -eq 0 -and (Test-Path $denoisedPipe)) "rc=$($rNfPipe.ExitCode)"

Write-Host "=== 4. NormalCalculation (CLI PCA & LS on origin-passing tilted plane) ==="
$tiltedPcd = Join-Path $DataDir "tilted_plane.pcd"
$normPcaTxt = Join-Path $OutDir "normals_pca.txt"
$normLsPcd = Join-Path $OutDir "normals_ls.pcd"
$rNcPca = Invoke-Exe "NormalCalculation" @($tiltedPcd, "15", $normPcaTxt, "--method", "pca")
Record-Check "NormalCalculation CLI PCA" ((-not $rNcPca.TimedOut) -and $rNcPca.ExitCode -eq 0 -and (Test-Path $normPcaTxt)) "rc=$($rNcPca.ExitCode)"

$rNcLs = Invoke-Exe "NormalCalculation" @($tiltedPcd, "15", $normLsPcd, "--method", "ls")
Record-Check "NormalCalculation CLI LS" ((-not $rNcLs.TimedOut) -and $rNcLs.ExitCode -eq 0 -and (Test-Path $normLsPcd)) "rc=$($rNcLs.ExitCode)"

Write-Host "=== 5. Segmentation (CLI RANSAC & RegionGrowing) ==="
$planesPcd = Join-Path $DataDir "planes.pcd"
$segRpPcd = Join-Path $OutDir "seg_rp.pcd"
$segRgPcd = Join-Path $OutDir "seg_rg.pcd"
$rSegRp = Invoke-Exe "Segmentation" @($planesPcd, "rp", $segRpPcd)
Record-Check "Segmentation CLI RANSAC (rp)" ((-not $rSegRp.TimedOut) -and $rSegRp.ExitCode -eq 0 -and (Test-Path $segRpPcd)) "rc=$($rSegRp.ExitCode)"

$rSegRg = Invoke-Exe "Segmentation" @($planesPcd, "rg", $segRgPcd)
Record-Check "Segmentation CLI RegionGrowing (rg)" ((-not $rSegRg.TimedOut) -and $rSegRg.ExitCode -eq 0 -and (Test-Path $segRgPcd)) "rc=$($rSegRg.ExitCode)"

Write-Host "=== 6. PCRegistration (CLI ICP 5 deg) ==="
$regSrc = Join-Path $DataDir "reg_src.pcd"
$regRef = Join-Path $DataDir "reg_ref.pcd"
$regOut = Join-Path $OutDir "reg_aligned.pcd"
$rReg = Invoke-Exe "PCRegistration" @($regSrc, $regRef, "F", $regOut)
Record-Check "PCRegistration CLI ICP (F)" ((-not $rReg.TimedOut) -and $rReg.ExitCode -eq 0 -and (Test-Path $regOut)) "rc=$($rReg.ExitCode)"

Write-Host "=== 7. SingleTreeSegmentation (CLI + interactive fallback) ==="
$stsIn = Join-Path $DataDir "forest_xyzil.txt"
$stsOut = Join-Path $OutDir "sts_cli"
New-Item -ItemType Directory -Force -Path $stsOut | Out-Null
$rSts = Invoke-Exe "SingleTreeSegmentation" @($stsIn, $stsOut)
Record-Check "SingleTreeSegmentation CLI" ((-not $rSts.TimedOut) -and $rSts.ExitCode -eq 0 -and (Test-Path (Join-Path $stsOut "tree_parameters.txt"))) "rc=$($rSts.ExitCode)"

$stsPipeOut = Join-Path $SpaceDir "sts_pipe"
New-Item -ItemType Directory -Force -Path $stsPipeOut | Out-Null
$rStsPipe = Invoke-Exe "SingleTreeSegmentation" @() -StdinText "$stsIn`n$stsPipeOut`n"
Record-Check "SingleTreeSegmentation interactive pipe" ((-not $rStsPipe.TimedOut) -and $rStsPipe.ExitCode -eq 0 -and (Test-Path (Join-Path $stsPipeOut "tree_parameters.txt"))) "rc=$($rStsPipe.ExitCode)"

Write-Host "=== 8. TreeDetectionEvaluation (CLI point + object indices[j] 100%) ==="
$gtTxt = Join-Path $DataDir "gt.txt"
$res100Txt = Join-Path $DataDir "res_100.txt"
$evalOut1 = Join-Path $OutDir "eval_100"
New-Item -ItemType Directory -Force -Path $evalOut1 | Out-Null
$rEval1 = Invoke-Exe "TreeDetectionEvaluation" @($res100Txt, $gtTxt, $evalOut1)
$eval1Ok = (-not $rEval1.TimedOut) -and ($rEval1.ExitCode -eq 0) -and ($rEval1.Stdout -notmatch "%%") -and ($rEval1.Stdout -match "precision\s*=\s*100%") -and ($rEval1.Stdout -match "F-score\s*=\s*100%")
Record-Check "TreeDetectionEvaluation CLI 100% (no %%)" $eval1Ok "rc=$($rEval1.ExitCode)"

$gtObj = Join-Path $DataDir "gt_obj.txt"
$resObj = Join-Path $DataDir "res_obj.txt"
$evalOut2 = Join-Path $OutDir "eval_obj"
New-Item -ItemType Directory -Force -Path $evalOut2 | Out-Null
$rEval2 = Invoke-Exe "TreeDetectionEvaluation" @($resObj, $gtObj, $evalOut2, "--mode", "object")
$eval2Ok = (-not $rEval2.TimedOut) -and ($rEval2.ExitCode -eq 0) -and ($rEval2.Stdout -match "No\.\s*of\s*TP\s*=\s*4") -and ($rEval2.Stdout -match "No\.\s*of\s*FP\s*=\s*0") -and ($rEval2.Stdout -match "No\.\s*of\s*FN\s*=\s*0") -and ($rEval2.Stdout -match "F-score\s*=\s*100%")
Record-Check "TreeDetectionEvaluation CLI object indices[j] 100%" $eval2Ok "rc=$($rEval2.ExitCode)"

Write-Host "=== 9. Quantitative assertions (Python stdlib verifier) ==="
$VerifyPy = Join-Path $WorkDir "verify_metrics.py"
$pyCode = @'
import json, math, os, struct, sys

data_dir, out_dir = sys.argv[1], sys.argv[2]
checks = []

def check(name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

def read_pcd_ascii(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        raw = f.read()
    idx = raw.find(b"DATA ascii")
    if idx < 0:
        return None
    nl = raw.find(b"\n", idx)
    body = raw[nl + 1:].decode("utf-8", errors="replace").strip().splitlines()
    rows = []
    for line in body:
        parts = line.split()
        if parts:
            rows.append([float(v) for v in parts])
    return rows

def jpeg_dimensions(path):
    if not os.path.isfile(path):
        return (0, 0)
    b = open(path, "rb").read()
    i = 2
    while i < len(b) - 9:
        if b[i] != 0xFF:
            i += 1
            continue
        marker = b[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return (w, h)
        if marker in (0xD8, 0xD9):
            i += 2
        else:
            seg_len = struct.unpack(">H", b[i + 2:i + 4])[0]
            i += 2 + seg_len
    return (0, 0)

# (a) GroundMorphFilter point conservation & ground range
g_rows = read_pcd_ascii(os.path.join(out_dir, "ground.pcd"))
ng_rows = read_pcd_ascii(os.path.join(out_dir, "nonground.pcd"))
if g_rows is not None and ng_rows is not None:
    tot = len(g_rows) + len(ng_rows)
    max_gz = max(r[2] for r in g_rows) if g_rows else 999.0
    check("Quant: GroundMorphFilter partition", tot == 12400 and 3800 <= len(g_rows) <= 4700 and max_gz < 0.85,
          f"ground={len(g_rows)}, nonground={len(ng_rows)}, max_gz={max_gz:.3f}")
else:
    check("Quant: GroundMorphFilter partition", False, "missing output PCD")

# (a2) GroundMorphFilter unoccluded stepped-platform separation (locks v = v_tmp extremum bug)
pg_rows = read_pcd_ascii(os.path.join(out_dir, "plat_ground.pcd"))
png_rows = read_pcd_ascii(os.path.join(out_dir, "plat_nonground.pcd"))
if pg_rows is not None and png_rows is not None and len(pg_rows) > 0:
    max_pgz = max(r[2] for r in pg_rows)
    check("Quant: GroundMorphFilter stepped platform (v=v_tmp)",
          len(pg_rows) == 1392 and len(png_rows) == 289 and max_pgz < 0.05,
          f"ground={len(pg_rows)}, nonground={len(png_rows)}, max_gz={max_pgz:.3f}")
else:
    check("Quant: GroundMorphFilter stepped platform (v=v_tmp)", False, "missing plat output PCD")

# (b) NoiseFilter removes all 60 high-altitude outliers (z >= 18)
nf_rows = read_pcd_ascii(os.path.join(out_dir, "denoised_knn.pcd"))
if nf_rows is not None and len(nf_rows) > 0:
    max_z = max(r[2] for r in nf_rows)
    check("Quant: NoiseFilter outlier removal", 12250 <= len(nf_rows) <= 12400 and max_z < 13.0,
          f"remaining={len(nf_rows)}, max_z={max_z:.3f}")
else:
    check("Quant: NoiseFilter outlier removal", False, "missing denoised_knn.pcd")

# (c) NormalCalculation cosine similarity > 0.99 for both PCA and LS
nx_t, ny_t = 0.6, 0.2
nz_t = math.sqrt(1.0 - nx_t * nx_t - ny_t * ny_t)
pca_path = os.path.join(out_dir, "normals_pca.txt")
if os.path.isfile(pca_path):
    dots = []
    has_nan = False
    for line in open(pca_path, "r", encoding="utf-8"):
        vals = [float(v) for v in line.split()]
        if len(vals) >= 6:
            if any(math.isnan(v) or math.isinf(v) for v in vals[:6]):
                has_nan = True
            dots.append(abs(vals[3] * nx_t + vals[4] * ny_t + vals[5] * nz_t))
    mean_dot = sum(dots) / len(dots) if dots else 0.0
    check("Quant: NormalCalculation PCA |n.n_true| > 0.99", (not has_nan) and len(dots) == 600 and mean_dot > 0.99,
          f"mean_cos={mean_dot:.5f}, count={len(dots)}")
else:
    check("Quant: NormalCalculation PCA |n.n_true| > 0.99", False, "missing normals_pca.txt")

ls_rows = read_pcd_ascii(os.path.join(out_dir, "normals_ls.pcd"))
if ls_rows is not None and len(ls_rows) == 600:
    has_nan = any(math.isnan(v) or math.isinf(v) for r in ls_rows for v in r[:6])
    dots = [abs(r[3] * nx_t + r[4] * ny_t + r[5] * nz_t) for r in ls_rows]
    mean_dot = sum(dots) / len(dots)
    check("Quant: NormalCalculation LS |n.n_true| > 0.99", (not has_nan) and mean_dot > 0.99,
          f"mean_cos={mean_dot:.5f}")
else:
    check("Quant: NormalCalculation LS |n.n_true| > 0.99", False, "missing normals_ls.pcd")

# (d) Segmentation RANSAC double-plane == 2 clusters
rp_rows = read_pcd_ascii(os.path.join(out_dir, "seg_rp.pcd"))
if rp_rows is not None and len(rp_rows) == 1615:
    counts = {}
    for r in rp_rows:
        lb = int(round(r[3]))
        counts[lb] = counts.get(lb, 0) + 1
    nonzero = {k: v for k, v in counts.items() if k > 0}
    ok = len(nonzero) == 2 and all(v >= 750 for v in nonzero.values()) and counts.get(0, 0) >= 10
    check("Quant: Segmentation RANSAC 2 planes == 2 clusters", ok, f"clusters={counts}")
else:
    check("Quant: Segmentation RANSAC 2 planes == 2 clusters", False, "missing or wrong count in seg_rp.pcd")

# (e) PCRegistration ICP 5 deg error < 0.05 m
ref_rows = read_pcd_ascii(os.path.join(data_dir, "reg_ref.pcd"))
al_rows = read_pcd_ascii(os.path.join(out_dir, "reg_aligned.pcd"))
if ref_rows is not None and al_rows is not None and len(ref_rows) == len(al_rows) and len(al_rows) > 0:
    # reg_src was generated directly from reg_ref point-by-point, so point-to-point distance upper-bounds NN distance!
    errs = [math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) for a, b in zip(al_rows, ref_rows)]
    mean_err = sum(errs) / len(errs)
    check("Quant: PCRegistration ICP 5deg mean error < 0.05m", mean_err < 0.05, f"mean_err={mean_err:.5f}m")
else:
    check("Quant: PCRegistration ICP 5deg mean error < 0.05m", False, "missing reg_aligned.pcd")

# (f) SingleTreeSegmentation 4 trees accuracy & >= 400px preview
tp_path = os.path.join(out_dir, "sts_cli", "tree_parameters.txt")
jpg_path = os.path.join(out_dir, "sts_cli", "trees_divpro_test.jpg")
gt_trees = [(5.0, 5.0, 9.0), (14.0, 6.0, 11.0), (6.0, 14.0, 8.0), (15.0, 15.0, 12.0)]
if os.path.isfile(tp_path):
    lines = [ln.strip() for ln in open(tp_path, "r", encoding="utf-8") if ln.strip()][1:]
    parsed = [[float(v) for v in ln.split()] for ln in lines]
    matched = 0
    for gx, gy, gh in gt_trees:
        for row in parsed:
            _, px, py, dbh, h = row
            if math.hypot(px - gx, py - gy) < 0.15 and 0.25 <= dbh <= 0.35 and abs(h - gh) < 0.30:
                matched += 1
                break
    w, h_px = jpeg_dimensions(jpg_path)
    check("Quant: SingleTreeSegmentation 4 trees & preview >= 400px",
          len(parsed) == 4 and matched == 4 and w >= 400 and h_px >= 400,
          f"detected={len(parsed)}, matched={matched}, jpg={w}x{h_px}")
else:
    check("Quant: SingleTreeSegmentation 4 trees & preview >= 400px", False, "missing tree_parameters.txt")

print(json.dumps(checks, ensure_ascii=False))
'@
[System.IO.File]::WriteAllText($VerifyPy, $pyCode, (New-Object System.Text.UTF8Encoding($false)))
$quantJson = & python $VerifyPy $DataDir $OutDir
if ($LASTEXITCODE -ne 0) {
    throw "verify_metrics.py failed with exit code $LASTEXITCODE"
}
$quantResults = @($quantJson | ConvertFrom-Json)
if ($quantResults.Count -ne 8) {
    throw "Expected 8 quantitative assertions from verify_metrics.py, got $($quantResults.Count)"
}
foreach ($q in $quantResults) {
    Record-Check $q.name ([bool]$q.ok) $q.detail
}

Write-Host "=== 10. Error handling non-zero exit codes ==="
$missingPcd = Join-Path $OutDir "does_not_exist_12345.pcd"
$errCases = @(
    @{ Mod = "IOandVisualization"; Args = @("las2pcd", $missingPcd, (Join-Path $OutDir "bad.pcd")) },
    @{ Mod = "GroundMorphFilter"; Args = @($missingPcd, (Join-Path $OutDir "g.pcd"), (Join-Path $OutDir "ng.pcd")) },
    @{ Mod = "NoiseFilter"; Args = @($missingPcd, (Join-Path $OutDir "nf.pcd"), "10", "1.5") },
    @{ Mod = "NormalCalculation"; Args = @($missingPcd, "10", (Join-Path $OutDir "nc.txt")) },
    @{ Mod = "Segmentation"; Args = @($planesPcd, "invalid_mode", (Join-Path $OutDir "bad_seg.pcd")) },
    @{ Mod = "PCRegistration"; Args = @($regSrc, $regRef, "INVALID", (Join-Path $OutDir "bad_reg.pcd")) },
    @{ Mod = "SingleTreeSegmentation"; Args = @($missingPcd, $OutDir) },
    @{ Mod = "TreeDetectionEvaluation"; Args = @($missingPcd, $gtTxt, $OutDir) }
)
foreach ($c in $errCases) {
    $re = Invoke-Exe $c.Mod $c.Args -Timeout 10
    Record-Check "Failure exit!=0: $($c.Mod)" ((-not $re.TimedOut) -and $re.ExitCode -ne 0) "rc=$($re.ExitCode)"
}

Write-Host ""
Write-Host "Summary: $($script:Passed) passed, $($script:Failures.Count) failed."
if ($script:Failures.Count -gt 0) {
    exit 1
}
exit 0
