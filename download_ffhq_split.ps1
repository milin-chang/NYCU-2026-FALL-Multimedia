param(
    [int]$Train = 1000,
    [int]$Val = 125,
    [int]$Test = 125,
    [int]$Seed = 42,
    [int]$Parallel = 12,
    [switch]$Redownload
)

$ErrorActionPreference = 'Stop'
$total = [long]$Train + $Val + $Test
if ($Train -lt 1 -or $Val -lt 1 -or $Test -lt 1 -or $total -gt 60000) {
    throw 'Split counts must be positive and total at most 60000.'
}
if ($Parallel -lt 1) { throw 'Parallel must be positive.' }

$dataset = Join-Path $PSScriptRoot 'dataset'
$idsPath = Join-Path $dataset ("ffhq_train_seed{0}_{1}_ids.txt" -f $Seed, $total)
$manifestPath = Join-Path $dataset ("ffhq_hf_split_seed{0}_{1}_{2}_{3}.json" -f $Seed, $Train, $Val, $Test)

# Select and save the image IDs, then download and validate the images.
$cacheImages = Join-Path $dataset 'ffhq_1024'
$images = $cacheImages
if ($Redownload) {
    # Keep the current cache intact until a complete fresh download succeeds.
    $images = Join-Path $dataset ("_ffhq_redownload_seed{0}_{1}" -f $Seed, $total)
}
New-Item -ItemType Directory -Path $images -Force | Out-Null

if (Test-Path -LiteralPath $idsPath) {
    $ids = @(Get-Content -LiteralPath $idsPath | ForEach-Object { [int]$_ })
    if ($ids.Count -ne $total -or @($ids | Sort-Object -Unique).Count -ne $total -or @($ids | Where-Object { $_ -lt 0 -or $_ -ge 60000 }).Count) {
        throw "Invalid existing manifest: $idsPath"
    }
} else {
    # Fisher-Yates sampling without replacement from the official FFHQ train IDs.
    [int[]]$pool = 0..59999
    $rng = [System.Random]::new($Seed)
    for ($i = $pool.Length - 1; $i -gt 0; $i--) {
        $j = $rng.Next($i + 1)
        $tmp = $pool[$i]; $pool[$i] = $pool[$j]; $pool[$j] = $tmp
    }
    $ids = @($pool[0..($total - 1)] | Sort-Object)
    [System.IO.File]::WriteAllLines($idsPath, [string[]]@($ids | ForEach-Object { '{0:D5}' -f $_ }))
}

function Test-FFHQ-Png([string]$path) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
    $stream = [System.IO.File]::OpenRead($path)
    try {
        if ($stream.Length -lt 100000) { return $false }
        $header = New-Object byte[] 24
        if ($stream.Read($header, 0, 24) -ne 24) { return $false }
        $signature = [byte[]](137,80,78,71,13,10,26,10)
        for ($i = 0; $i -lt 8; $i++) { if ($header[$i] -ne $signature[$i]) { return $false } }
        if ($header[12] -ne 73 -or $header[13] -ne 72 -or $header[14] -ne 68 -or $header[15] -ne 82) { return $false }
        $width = [System.Net.IPAddress]::NetworkToHostOrder([BitConverter]::ToInt32([byte[]]$header[16..19], 0))
        $height = [System.Net.IPAddress]::NetworkToHostOrder([BitConverter]::ToInt32([byte[]]$header[20..23], 0))
        if ($width -ne 1024 -or $height -ne 1024) { return $false }
        $stream.Seek(-12, [System.IO.SeekOrigin]::End) | Out-Null
        $footer = New-Object byte[] 12
        if ($stream.Read($footer, 0, 12) -ne 12) { return $false }
        $ending = [byte[]](0,0,0,0,73,69,78,68,174,66,96,130)
        for ($i = 0; $i -lt 12; $i++) { if ($footer[$i] -ne $ending[$i]) { return $false } }
        return $true
    } finally { $stream.Dispose() }
}

$config = Join-Path $dataset '_ffhq_curl.cfg'
for ($round = 1; $round -le 4; $round++) {
    $missing = [System.Collections.Generic.List[int]]::new()
    foreach ($id in $ids) {
        $name = '{0:D5}.png' -f $id
        $path = Join-Path $images $name
        if (-not (Test-FFHQ-Png $path)) {
            if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
            $missing.Add($id)
        }
    }
    Write-Host ("Round {0}: {1}/{2} valid images" -f $round, ($total - $missing.Count), $total)
    if ($missing.Count -eq 0) { break }

    $lines = [System.Collections.Generic.List[string]]::new()
    foreach ($id in $missing) {
        $name = '{0:D5}.png' -f $id
        $part = [int][math]::Floor($id / 10000) + 1
        $url = "https://huggingface.co/datasets/marcosv/ffhq-dataset/resolve/main/Part$part/$name`?download=true"
        $path = (Join-Path $images $name).Replace('\', '/')
        $lines.Add("url = `"$url`"")
        $lines.Add("output = `"$path`"")
        $lines.Add('location')
        $lines.Add('fail')
        $lines.Add('retry = 3')
        $lines.Add('retry-delay = 2')
        $lines.Add('connect-timeout = 20')
        $lines.Add('max-time = 180')
        $lines.Add('next')
    }
    $lines.RemoveAt($lines.Count - 1)
    [System.IO.File]::WriteAllLines($config, $lines)
    & curl.exe --parallel --parallel-max $Parallel --silent --show-error --config $config
    Write-Host ("curl exit code: {0}" -f $LASTEXITCODE)
}

$valid = 0
$bytes = [long]0
foreach ($id in $ids) {
    $path = Join-Path $images ('{0:D5}.png' -f $id)
    if (Test-FFHQ-Png $path) {
        $valid++
        $bytes += (Get-Item -LiteralPath $path).Length
    }
}
Write-Host ("Final: {0}/{1} valid PNGs, {2:N2} GiB" -f $valid, $total, ($bytes / 1GB))
if ($valid -ne $total) { throw 'Some images are missing or invalid. Re-run this script to resume.' }
if (Test-Path -LiteralPath $config) { Remove-Item -LiteralPath $config -Force }

if ($Redownload) {
    New-Item -ItemType Directory -Path $cacheImages -Force | Out-Null
    foreach ($id in $ids) {
        $name = '{0:D5}.png' -f $id
        $fresh = Join-Path $images $name
        $cached = Join-Path $cacheImages $name
        if (-not (Test-Path -LiteralPath $cached -PathType Leaf) -or
            (Get-FileHash -LiteralPath $fresh).Hash -ne (Get-FileHash -LiteralPath $cached).Hash) {
            Move-Item -LiteralPath $fresh -Destination $cached -Force
        } else {
            Remove-Item -LiteralPath $fresh -Force
        }
    }
    if (@(Get-ChildItem -LiteralPath $images -Force).Count -eq 0) {
        Remove-Item -LiteralPath $images
    }
    $images = $cacheImages
}

# Shuffle the selected IDs again to assign them to disjoint splits.
[string[]]$names = @(Get-Content -LiteralPath $idsPath | Sort-Object | ForEach-Object { "$_.png" })
$rng = [System.Random]::new($Seed)
for ($i = $names.Length - 1; $i -gt 0; $i--) {
    $j = $rng.Next($i + 1)
    $tmp = $names[$i]; $names[$i] = $names[$j]; $names[$j] = $tmp
}

$manifest = [ordered]@{
    schema_version = 1
    source = 'marcosv/ffhq-dataset'
    seed = $Seed
    selection = '.NET System.Random Fisher-Yates over IDs 0..59999; reshuffle selected sorted IDs with the same seed for splitting'
    source_ids_sha256 = (Get-FileHash -LiteralPath $idsPath -Algorithm SHA256).Hash.ToLowerInvariant()
    counts = [ordered]@{ train = $Train; val = $Val; test = $Test }
    splits = [ordered]@{
        train = @($names[0..($Train - 1)] | Sort-Object)
        val = @($names[$Train..($Train + $Val - 1)] | Sort-Object)
        test = @($names[($Train + $Val)..($total - 1)] | Sort-Object)
    }
}

$json = ($manifest | ConvertTo-Json -Depth 5) + "`n"
if (Test-Path -LiteralPath $manifestPath) {
    $existing = Get-Content -LiteralPath $manifestPath -Raw
    if ($existing -cne $json) { throw "Different manifest already exists: $manifestPath" }
} else {
    $temporary = "$manifestPath.part"
    [System.IO.File]::WriteAllText($temporary, $json, [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporary -Destination $manifestPath
}

# Materialize the split into actual image directories, retaining the download cache.
$splitRoot = $images
foreach ($split in @('train', 'val', 'test')) {
    $splitDir = Join-Path $splitRoot $split
    New-Item -ItemType Directory -Path $splitDir -Force | Out-Null
    $expected = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($name in $manifest.splits[$split]) { [void]$expected.Add($name) }

    # Remove obsolete copies from a previous split only when the original is intact.
    foreach ($file in (Get-ChildItem -LiteralPath $splitDir -File -Filter '*.png')) {
        if ($expected.Contains($file.Name)) { continue }
        $original = Join-Path $images $file.Name
        if ($file.Name -notmatch '^\d{5}\.png$' -or -not (Test-Path -LiteralPath $original -PathType Leaf) -or
            (Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath $original).Hash) {
            throw "Unexpected image in split directory: $($file.FullName)"
        }
        Remove-Item -LiteralPath $file.FullName -Force
    }

    foreach ($name in $manifest.splits[$split]) {
        $source = Join-Path $images $name
        $destination = Join-Path $splitDir $name
        if (-not (Test-Path -LiteralPath $destination -PathType Leaf) -or
            (Get-FileHash -LiteralPath $source).Hash -ne (Get-FileHash -LiteralPath $destination).Hash) {
            Copy-Item -LiteralPath $source -Destination $destination -Force
        }
    }
    Write-Host ("Split {0}: {1} images in {2}" -f $split, $expected.Count, $splitDir)
}

Write-Host "Manifest: $manifestPath"
Write-Host "train=$Train val=$Val test=$Test seed=$Seed"
Write-Host "Images: $(Join-Path $dataset 'ffhq_1024')"
Write-Host "Split images: $splitRoot"
